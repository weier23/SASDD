"""AIS-to-image geometry used by the v9 data and model pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


IDENTITY_3X3 = np.eye(3, dtype=np.float64)


def resize_affine(source_size: int, target_size: int) -> np.ndarray:
    """Half-pixel affine for OpenCV/PyTorch image resizing."""
    if source_size <= 0 or target_size <= 0:
        raise ValueError("Image sizes must be positive")
    scale = target_size / source_size
    offset = 0.5 * scale - 0.5
    return np.array(
        [[scale, 0.0, offset], [0.0, scale, offset], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def translation_affine(dx: float, dy: float) -> np.ndarray:
    return np.array(
        [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def flip_affine(
    width: int,
    height: int,
    horizontal: bool = False,
    vertical: bool = False,
) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float64)
    if horizontal:
        matrix[0, 0] = -1.0
        matrix[0, 2] = width - 1.0
    if vertical:
        matrix[1, 1] = -1.0
        matrix[1, 2] = height - 1.0
    return matrix


def compose(*matrices: np.ndarray) -> np.ndarray:
    """Compose transforms in application order."""
    result = IDENTITY_3X3.copy()
    for matrix in matrices:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(f"Expected 3x3 transform, got {matrix.shape}")
        result = matrix @ result
    return result


def project_points(matrix: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    points_xy = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.concatenate(
        [points_xy, np.ones((len(points_xy), 1), dtype=np.float64)],
        axis=1,
    )
    projected = homogeneous @ np.asarray(matrix, dtype=np.float64).T
    w = projected[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Projection produced a zero homogeneous coordinate")
    return projected[:, :2] / w


def invert_project_points(matrix: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    return project_points(np.linalg.inv(matrix), points_xy)


def s1_to_input_coordinate(index: np.ndarray, stride: int = 4) -> np.ndarray:
    """Map continuous S1 coordinates to the 640 network-input lattice."""
    return stride * (np.asarray(index, dtype=np.float64) + 0.5) - 0.5


@dataclass(frozen=True)
class EllipseGeometry:
    """AIS hull ellipse in source-image pixel coordinates."""

    cx: float
    cy: float
    major_half_axis_px: float
    minor_half_axis_px: float
    cog_true_north_deg: float

    def __post_init__(self) -> None:
        if self.major_half_axis_px <= 0 or self.minor_half_axis_px <= 0:
            raise ValueError("Ellipse half axes must be positive")

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        angle = math.radians(self.cog_true_north_deg % 360.0)
        major = np.array([math.sin(angle), -math.cos(angle)], dtype=np.float64)
        minor = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
        return major, minor

    def normalized_radius_squared(
        self,
        source_x: np.ndarray,
        source_y: np.ndarray,
    ) -> np.ndarray:
        major, minor = self.axes
        dx = source_x - self.cx
        dy = source_y - self.cy
        u = (dx * major[0] + dy * major[1]) / self.major_half_axis_px
        v = (dx * minor[0] + dy * minor[1]) / self.minor_half_axis_px
        return u * u + v * v


def ellipse_from_wgs84(
    *,
    center_x: float,
    center_y: float,
    cog_true_north_deg: float,
    length_m: float,
    width_m: float,
    meters_per_pixel_x: float,
    meters_per_pixel_y: float,
) -> EllipseGeometry:
    if min(length_m, width_m, meters_per_pixel_x, meters_per_pixel_y) <= 0:
        raise ValueError("Ship dimensions and ground scales must be positive")
    angle = math.radians(cog_true_north_deg % 360.0)
    sin_cog = math.sin(angle)
    cos_cog = math.cos(angle)
    major_m_per_px = math.hypot(
        meters_per_pixel_x * sin_cog,
        meters_per_pixel_y * cos_cog,
    )
    minor_m_per_px = math.hypot(
        meters_per_pixel_x * cos_cog,
        meters_per_pixel_y * sin_cog,
    )
    return EllipseGeometry(
        cx=center_x,
        cy=center_y,
        major_half_axis_px=(length_m / 2.0) / major_m_per_px,
        minor_half_axis_px=(width_m / 2.0) / minor_m_per_px,
        cog_true_north_deg=cog_true_north_deg % 360.0,
    )


def generate_ais_maps_at_s1(
    ellipse: EllipseGeometry,
    source_to_input: np.ndarray,
    *,
    source_size: int = 256,
    feature_size: int = 160,
    feature_stride: int = 4,
    coverage_samples: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate hull coverage G and S1-pixel distance d.

    G uses subcell sampling to approximate the fraction of each S1 cell
    covered by the hard AIS ellipse. d is measured in S1 pixels from the
    transformed AIS centre.
    """
    if coverage_samples < 1:
        raise ValueError("coverage_samples must be positive")
    axis = np.arange(feature_size, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(axis, axis)
    center_input = project_points(
        source_to_input,
        np.array([[ellipse.cx, ellipse.cy]], dtype=np.float64),
    )[0]
    center_s1_x = (center_input[0] + 0.5) / feature_stride - 0.5
    center_s1_y = (center_input[1] + 0.5) / feature_stride - 0.5
    distance = np.hypot(
        grid_x - center_s1_x,
        grid_y - center_s1_y,
    ).astype(np.float32)

    step = 1.0 / coverage_samples
    offsets = (np.arange(coverage_samples, dtype=np.float64) + 0.5) * step - 0.5
    inside_fraction = np.zeros((feature_size, feature_size), dtype=np.float32)
    for offset_y in offsets:
        for offset_x in offsets:
            sx = grid_x + offset_x
            sy = grid_y + offset_y
            input_points = np.stack(
                [
                    s1_to_input_coordinate(sx, feature_stride).ravel(),
                    s1_to_input_coordinate(sy, feature_stride).ravel(),
                ],
                axis=1,
            )
            source_points = invert_project_points(source_to_input, input_points)
            source_x = source_points[:, 0].reshape(feature_size, feature_size)
            source_y = source_points[:, 1].reshape(feature_size, feature_size)
            in_source = (
                (source_x >= 0.0)
                & (source_x <= source_size - 1.0)
                & (source_y >= 0.0)
                & (source_y <= source_size - 1.0)
            )
            q_squared = ellipse.normalized_radius_squared(source_x, source_y)
            inside_fraction += ((q_squared <= 1.0) & in_source).astype(np.float32)
    hull = inside_fraction / float(coverage_samples * coverage_samples)
    return hull.astype(np.float32), distance


def generate_combined_prior(
    hull: np.ndarray,
    distance: np.ndarray,
    *,
    distance_scale: float = 8.0,
    halo_beta: float = 0.35,
) -> np.ndarray:
    """Numerical reference for the torch AIS prior module."""
    if distance_scale <= 0 or not 0 < halo_beta <= 1:
        raise ValueError("Invalid distance scale or halo strength")
    halo = np.exp(-(distance**2) / (2.0 * distance_scale**2))
    return (
        hull + halo_beta * (1.0 - hull) * halo
    ).astype(np.float32)

