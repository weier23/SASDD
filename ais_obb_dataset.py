"""XML OBB dataset that reuses Ultralytics augmentation and carries AIS geometry."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.augment import Format
from ultralytics.data.dataset import YOLODataset

from ais_geometry import (
    EllipseGeometry,
    ellipse_from_wgs84,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _wgs84_meters_per_pixel(
    latitude_deg: float,
    degrees_per_pixel: float,
) -> tuple[float, float]:
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    phi = math.radians(latitude_deg)
    denominator = math.sqrt(1.0 - e2 * math.sin(phi) ** 2)
    prime_vertical = a / denominator
    meridian = a * (1.0 - e2) / denominator**3
    radians_per_pixel = math.radians(degrees_per_pixel)
    return (
        prime_vertical * math.cos(phi) * radians_per_pixel,
        meridian * radians_per_pixel,
    )


def _geo_to_source_pixel(
    latitude: float,
    longitude: float,
    geo: dict,
    source_size: int = 256,
) -> tuple[float, float]:
    degrees_per_pixel = (
        float(geo["lon_right"]) - float(geo["lon_left"])
    ) / source_size
    return (
        (longitude - float(geo["lon_left"])) / degrees_per_pixel,
        (float(geo["lat_top"]) - latitude) / degrees_per_pixel,
    )


def _ais_ellipse(
    row: dict[str, str],
    geo: dict[str, str],
    source_size: int = 256,
) -> EllipseGeometry:
    latitude = float(row["lat"])
    longitude = float(row["lon"])
    center_x, center_y = _geo_to_source_pixel(
        latitude,
        longitude,
        geo,
        source_size,
    )
    dpp = (
        float(geo["lon_right"]) - float(geo["lon_left"])
    ) / source_size
    meters_x, meters_y = _wgs84_meters_per_pixel(latitude, dpp)
    return ellipse_from_wgs84(
        center_x=center_x,
        center_y=center_y,
        cog_true_north_deg=float(row["cog"]),
        length_m=float(row["ais_length_m"]),
        width_m=float(row["ais_width_m"]),
        meters_per_pixel_x=meters_x,
        meters_per_pixel_y=meters_y,
    )


def _ellipse_keypoints(
    ellipse: EllipseGeometry,
    source_size: int,
) -> np.ndarray:
    major, minor = ellipse.axes
    center = np.array([ellipse.cx, ellipse.cy], dtype=np.float32)
    major_point = center + major * ellipse.major_half_axis_px
    minor_point = center + minor * ellipse.minor_half_axis_px
    return np.stack(
        [
            np.array([center[0], center[1], 1.0]),
            np.array([major_point[0], major_point[1], 1.0]),
            np.array([minor_point[0], minor_point[1], 1.0]),
        ],
        axis=0,
    ) / np.array(
        [float(source_size), float(source_size), 1.0],
        dtype=np.float32,
    )


def _maps_from_keypoints(
    keypoints: np.ndarray,
    *,
    input_size: int,
    feature_size: int,
    coverage_samples: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate G and d from transformed AIS center/axis keypoints."""
    if coverage_samples < 1:
        raise ValueError("coverage_samples must be positive")
    grid = np.arange(feature_size, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(grid, grid)
    input_x = (grid_x + 0.5) * input_size / feature_size - 0.5
    input_y = (grid_y + 0.5) * input_size / feature_size - 0.5
    hull_maps: list[np.ndarray] = []
    distance_maps: list[np.ndarray] = []
    step = 1.0 / coverage_samples
    offsets = (np.arange(coverage_samples) + 0.5) * step - 0.5

    keypoints = np.asarray(keypoints, dtype=np.float64)
    if keypoints.ndim != 3 or keypoints.shape[1] < 3:
        return (
            np.zeros((0, feature_size, feature_size), dtype=np.float32),
            np.zeros((0, feature_size, feature_size), dtype=np.float32),
        )
    for points in keypoints:
        center = points[0, :2]
        major = points[1, :2] - center
        minor = points[2, :2] - center
        if np.linalg.norm(major) < 1e-6 or np.linalg.norm(minor) < 1e-6:
            continue
        basis = np.stack([major, minor], axis=1)
        try:
            inverse_basis = np.linalg.inv(basis)
        except np.linalg.LinAlgError:
            continue

        inside = np.zeros((feature_size, feature_size), dtype=np.float32)
        for offset_y in offsets:
            for offset_x in offsets:
                sample_x = (
                    grid_x + offset_x + 0.5
                ) * input_size / feature_size - 0.5
                sample_y = (
                    grid_y + offset_y + 0.5
                ) * input_size / feature_size - 0.5
                r = np.stack(
                    [sample_x - center[0], sample_y - center[1]],
                    axis=-1,
                )
                normalized = r @ inverse_basis.T
                inside += (
                    (normalized[..., 0] ** 2 + normalized[..., 1] ** 2) <= 1.0
                ).astype(np.float32)
        hull = inside / float(coverage_samples**2)
        center_s1_x = (center[0] + 0.5) * feature_size / input_size - 0.5
        center_s1_y = (center[1] + 0.5) * feature_size / input_size - 0.5
        distance = np.hypot(
            grid_x - center_s1_x,
            grid_y - center_s1_y,
        ).astype(np.float32)
        hull_maps.append(hull.astype(np.float32))
        distance_maps.append(distance)

    if not hull_maps:
        return (
            np.zeros((0, feature_size, feature_size), dtype=np.float32),
            np.zeros((0, feature_size, feature_size), dtype=np.float32),
        )
    return np.stack(hull_maps), np.stack(distance_maps)


class AISPriorFormat(Format):
    """Ultralytics Format extension that emits per-target AIS S1 maps."""

    def __init__(self, *args, feature_size: int = 160, **kwargs):
        super().__init__(*args, **kwargs)
        self.feature_size = int(feature_size)

    def apply_instances(self, labels, params=None):
        instances = params.get("instances") if params else None
        height = int(params.get("h", 0)) if params else 0
        width = int(params.get("w", 0)) if params else 0
        current_feature_size = (
            max(height, width) // 4 if max(height, width) else self.feature_size
        )
        if (
            instances is not None
            and instances.keypoints is not None
            and len(instances.keypoints)
        ):
            hull, distance = _maps_from_keypoints(
                instances.keypoints,
                input_size=max(height, width),
                feature_size=current_feature_size,
            )
        else:
            hull = np.zeros(
                (0, current_feature_size, current_feature_size),
                dtype=np.float32,
            )
            distance = hull.copy()
        labels["ais_hull"] = torch.from_numpy(hull)
        labels["ais_distance"] = torch.from_numpy(distance)
        labels["ais_pad_mask"] = torch.ones(
            (len(hull),),
            dtype=torch.bool,
        )
        return super().apply_instances(labels, params)


class AISYOLODataset(YOLODataset):
    """Standard YOLO OBB dataset with AIS keypoints attached to each GT target."""

    def __init__(self, *args, data: dict, **kwargs):
        kwargs.pop("task", None)
        self.dataset_root = Path(data["path"])
        self._geo_by_image = {
            row["new_id"].zfill(6): row
            for row in _read_csv(
                self.dataset_root / data.get("image_geo", "image_geo.csv")
            )
        }
        ais_rows = _read_csv(
            self.dataset_root / data.get("ais_csv", "ais.csv")
        )
        self._ais_by_image: dict[str, list[dict[str, str]]] = {}
        for row in ais_rows:
            self._ais_by_image.setdefault(
                row["chip_name"].zfill(6),
                [],
            ).append(row)
        for rows in self._ais_by_image.values():
            rows.sort(key=lambda row: int(row["target_id"]))
        super().__init__(*args, data=data, task="obb", **kwargs)

    def update_labels_info(self, label):
        image_id = Path(label["im_file"]).stem.zfill(6)
        ais_rows = self._ais_by_image.get(image_id, [])
        target_count = len(label["bboxes"])
        if target_count != len(ais_rows):
            raise RuntimeError(
                f"GT/AIS count mismatch: {image_id}: "
                f"{target_count} != {len(ais_rows)}"
            )
        keypoints = []
        for ais_row in ais_rows:
            ellipse = _ais_ellipse(
                ais_row,
                self._geo_by_image[image_id],
            )
            keypoints.append(_ellipse_keypoints(ellipse, 256))
        label["keypoints"] = (
            np.stack(keypoints).astype(np.float32)
            if keypoints
            else None
        )
        return super().update_labels_info(label)

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        old_format = transforms[-1]
        transforms[-1] = AISPriorFormat(
            bbox_format=old_format.bbox_format,
            normalize=old_format.normalize,
            return_mask=old_format.return_mask,
            return_keypoint=old_format.return_keypoint,
            return_obb=old_format.return_obb,
            mask_ratio=old_format.mask_ratio,
            mask_overlap=old_format.mask_overlap,
            batch_idx=old_format.batch_idx,
            bgr=old_format.bgr,
            feature_size=max(int(self.imgsz), 64) // 4,
        )
        return transforms

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        custom = {}
        clean_batch = []
        for item in batch:
            item = dict(item)
            custom.setdefault("ais_hull", []).append(item.pop("ais_hull"))
            custom.setdefault("ais_distance", []).append(
                item.pop("ais_distance")
            )
            custom.setdefault("ais_pad_mask", []).append(
                item.pop("ais_pad_mask")
            )
            clean_batch.append(item)
        result = YOLODataset.collate_fn(clean_batch)
        max_targets = max(
            max(item.shape[0] for item in custom["ais_hull"]),
            1,
        )
        feature_size = custom["ais_hull"][0].shape[-1]
        hull = torch.zeros(
            (len(batch), max_targets, feature_size, feature_size),
            dtype=torch.float32,
        )
        distance = torch.zeros_like(hull)
        pad_mask = torch.zeros((len(batch), max_targets), dtype=torch.bool)
        for image_index, (item_hull, item_distance, item_mask) in enumerate(
            zip(
                custom["ais_hull"],
                custom["ais_distance"],
                custom["ais_pad_mask"],
            )
        ):
            count = item_hull.shape[0]
            if count:
                hull[image_index, :count] = item_hull
                distance[image_index, :count] = item_distance
                pad_mask[image_index, :count] = item_mask
        result["ais_hull"] = hull
        result["ais_distance"] = distance
        result["ais_pad_mask"] = pad_mask
        return result
