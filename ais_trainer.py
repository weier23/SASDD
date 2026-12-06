"""Custom Ultralytics OBB trainer/validator for the v9 AIS model."""

from __future__ import annotations

import csv
from copy import copy
from pathlib import Path

import torch
from ultralytics.data.build import build_dataloader
from ultralytics.models.yolo.obb import OBBTrainer, OBBValidator
from ultralytics.utils import DEFAULT_CFG, RANK

from ais_model import AISFusionModel
from ais_obb_dataset import AISYOLODataset


class AISFusionValidator(OBBValidator):
    """Attach the current AIS batch before every validation forward."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._val_model = None

    def __call__(self, trainer=None, model=None):
        if trainer:
            self._val_model = trainer.ema.ema or trainer.model
        elif model and hasattr(model, "parameters"):
            self._val_model = model
        return super().__call__(trainer, model)

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        model = self._val_model
        if model is not None:
            if hasattr(model, "module"):
                model = model.module
            if hasattr(model, "set_ais_input"):
                model.set_ais_input(
                    batch.get("ais_hull"),
                    batch.get("ais_distance"),
                    batch.get("ais_pad_mask"),
                )
        return batch


class AISFusionTrainer(OBBTrainer):
    """OBB trainer backed by the XML/AIS dataset instead of YOLO text labels."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path, mode="train", batch=None):
        augment = mode == "train"
        unsupported = {
            "degrees": float(self.args.degrees),
            "shear": float(self.args.shear),
            "perspective": float(self.args.perspective),
            "mixup": float(self.args.mixup),
            "cutmix": float(self.args.cutmix),
            "copy_paste": float(self.args.copy_paste),
        }
        invalid = {
            name: value for name, value in unsupported.items() if value != 0.0
        }
        if invalid:
            raise NotImplementedError(
                "v9 currently supports Mosaic, uniform scale, translation "
                f"and flips; unsupported augmentation settings: {invalid}"
            )
        stride = 32
        dataset = AISYOLODataset(
            img_path=img_path,
            imgsz=int(self.args.imgsz),
            batch_size=batch or self.args.batch,
            augment=augment,
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=stride,
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task="obb",
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )
        limit_value = self.data.get(f"{mode}_limit")
        if limit_value:
            limit = int(limit_value)
            dataset.im_files = dataset.im_files[:limit]
            dataset.labels = dataset.labels[:limit]
        return dataset

    def get_dataloader(
        self,
        dataset_path,
        batch_size=16,
        rank=0,
        mode="train",
    ):
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        return build_dataloader(
            dataset,
            batch=min(batch_size, len(dataset)),
            workers=self.args.workers if mode == "train" else self.args.workers * 2,
            shuffle=mode == "train",
            rank=rank,
            drop_last=False,
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = AISFusionModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data.get("channels", 3),
            verbose=verbose and RANK == -1,
        )
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = (
            "box_loss",
            "cls_loss",
            "dfl_loss",
            "angle_loss",
        )
        return AISFusionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )

    def read_results_csv(self):
        """Read results.csv without depending on the optional Polars runtime."""
        if not self.csv.exists():
            return {}
        with self.csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = {
                (name or "").strip(): []
                for name in (reader.fieldnames or [])
            }
            for row in reader:
                for name, values in columns.items():
                    value = row.get(name)
                    try:
                        values.append(float(value))
                    except (TypeError, ValueError):
                        values.append(value)
        return columns
