"""v9 OBB model with AIS modulation before the first MOSConvV7."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import OBBModel

from attn_loss import AttnSupOBBLoss


def _inverse_softplus(value: float) -> float:
    if value <= 1e-8:
        return -20.0
    return math.log(math.expm1(value))


class AISPriorModulation(nn.Module):
    """Build one AIS prior map and modulate its matching S1 feature map."""

    def __init__(
        self,
        initial_distance_scale: float = 8.0,
        initial_beta: float = 0.35,
        initial_gamma: float = 0.10,
    ):
        super().__init__()
        if initial_distance_scale <= 0:
            raise ValueError("initial_distance_scale must be positive")
        if not 0 < initial_beta < 1:
            raise ValueError("initial_beta must be in (0, 1)")
        if initial_gamma < 0:
            raise ValueError("initial_gamma must be non-negative")
        self.log_distance_scale = nn.Parameter(
            torch.tensor(math.log(initial_distance_scale), dtype=torch.float32)
        )
        beta_logit = math.log(initial_beta / (1.0 - initial_beta))
        self.beta_logit = nn.Parameter(
            torch.tensor(beta_logit, dtype=torch.float32)
        )
        self.gamma_raw = nn.Parameter(
            torch.tensor(_inverse_softplus(initial_gamma), dtype=torch.float32)
        )

    @property
    def distance_scale(self) -> torch.Tensor:
        return self.log_distance_scale.exp().clamp(0.5, 128.0)

    @property
    def beta(self) -> torch.Tensor:
        return self.beta_logit.sigmoid()

    @property
    def gamma(self) -> torch.Tensor:
        return F.softplus(self.gamma_raw)

    def forward(
        self,
        hull: torch.Tensor,
        distance: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return P with shape Bx1xHxW.

        hull:     B,N,H,W
        distance: B,N,H,W in S1 pixels
        pad_mask: B,N
        """
        if hull.ndim != 4 or distance.shape != hull.shape:
            raise ValueError(
                f"Invalid AIS map shapes: {hull.shape}, {distance.shape}"
            )
        if pad_mask.shape != hull.shape[:2]:
            raise ValueError(
                f"Invalid pad mask shape: {pad_mask.shape}, expected "
                f"{hull.shape[:2]}"
            )
        dtype = self.log_distance_scale.dtype
        hull = hull.to(dtype=dtype).clamp(0.0, 1.0)
        distance = distance.to(dtype=dtype).clamp_min(0.0)
        valid = pad_mask.to(device=hull.device, dtype=torch.bool)
        scale = self.distance_scale.to(device=hull.device, dtype=dtype)
        beta = self.beta.to(device=hull.device, dtype=dtype)

        prior = torch.zeros(
            (hull.shape[0], 1, hull.shape[2], hull.shape[3]),
            device=hull.device,
            dtype=dtype,
        )
        for target_index in range(hull.shape[1]):
            halo = torch.exp(
                -(distance[:, target_index] ** 2) / (2.0 * scale**2)
            )
            target_prior = (
                hull[:, target_index]
                + beta
                * (1.0 - hull[:, target_index])
                * halo
            )
            target_prior = target_prior * valid[:, target_index, None, None]
            prior = torch.maximum(prior, target_prior[:, None])
        return prior.clamp(0.0, 1.0)

    def modulate_features(
        self,
        features: torch.Tensor,
        hull: torch.Tensor,
        distance: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f"features must be BxCxHxW, got {features.shape}")
        prior = self(hull, distance, pad_mask)
        if prior.shape[-2:] != features.shape[-2:]:
            raise RuntimeError(
                f"AIS prior grid {tuple(prior.shape[-2:])} does not match "
                f"feature grid {tuple(features.shape[-2:])}"
            )
        gamma = self.gamma.to(device=features.device, dtype=features.dtype)
        return features * (1.0 + gamma * prior)


class AISFusionModel(OBBModel):
    """OBB model that applies AIS modulation before the first MOSConvV7."""

    def __init__(self, cfg, nc, ch=3, verbose=True):
        super().__init__(cfg, nc=nc, ch=ch, verbose=verbose)
        self.ais_prior = AISPriorModulation()
        self._pending_ais = None

    def init_criterion(self):
        return AttnSupOBBLoss(self, attn_weight=10.0, margin=0.03)

    def set_ais_input(
        self,
        hull: torch.Tensor | None,
        distance: torch.Tensor | None,
        pad_mask: torch.Tensor | None,
    ) -> None:
        if hull is None or distance is None or pad_mask is None:
            self._pending_ais = None
            return
        self._pending_ais = (hull, distance, pad_mask)

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        self.set_ais_input(
            batch.get("ais_hull"),
            batch.get("ais_distance"),
            batch.get("ais_pad_mask"),
        )
        if preds is None:
            preds = self.forward(batch["img"])
        else:
            self._pending_ais = None
        return self.criterion(preds, batch)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        y, dt, embeddings = [], [], []
        embed = frozenset(embed) if embed is not None else {-1}
        max_idx = max(embed)

        for module in self.model:
            if module.f != -1:
                x = (
                    y[module.f]
                    if isinstance(module.f, int)
                    else [
                        x if source == -1 else y[source]
                        for source in module.f
                    ]
                )

            pending_ais = getattr(self, "_pending_ais", None)
            if module.i == 2 and pending_ais is not None:
                hull, distance, pad_mask = pending_ais
                x = self.ais_prior.modulate_features(
                    x,
                    hull,
                    distance,
                    pad_mask,
                )
                self._pending_ais = None

            if profile:
                self._profile_one_layer(module, x, dt)
            x = module(x)
            y.append(x if module.i in self.save else None)

            if visualize:
                from ultralytics.utils.plotting import feature_visualization

                feature_visualization(
                    x,
                    module.type,
                    module.i,
                    save_dir=visualize,
                )
            if module.i in embed:
                embeddings.append(
                    F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
                )
                if module.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x
