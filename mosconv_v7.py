"""MOSConv v7: learnable direction weights + sparse diagonal kernels."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MOSConvV7(nn.Module):
    """Multi-Orientation Strip Convolution with learnable direction selection."""

    def __init__(self, channels):
        super().__init__()
        mid = channels // 2

        self.compress = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(),
        )

        # 0 deg: horizontal strip 1x5
        self.b0 = nn.Sequential(
            nn.Conv2d(mid, mid, (1, 5), padding=(0, 2), groups=mid, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU())

        # 45 deg: sparse diagonal
        self.b45_weight = nn.Parameter(torch.randn(mid, 1, 5, 5) * 0.02)
        self.b45_bn = nn.Sequential(nn.BatchNorm2d(mid), nn.SiLU())

        # 90 deg: vertical strip 5x1
        self.b90 = nn.Sequential(
            nn.Conv2d(mid, mid, (5, 1), padding=(2, 0), groups=mid, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU())

        # 135 deg: sparse anti-diagonal
        self.b135_weight = nn.Parameter(torch.randn(mid, 1, 5, 5) * 0.02)
        self.b135_bn = nn.Sequential(nn.BatchNorm2d(mid), nn.SiLU())

        # standard 3x3 branch
        self.b_std = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid), nn.SiLU())

        # learnable direction weights
        self.dir_w = nn.Parameter(torch.ones(5))

        # post-fusion
        self.post = nn.Sequential(
            nn.BatchNorm2d(mid),
            nn.SiLU(),
            nn.Conv2d(mid, channels, 1),
        )

    def _build_mask_45(self):
        mask = torch.zeros(5, 5, device=self.b45_weight.device)
        for i in range(5):
            mask[i, i] = 1.0
        return mask.view(1, 1, 5, 5)

    def _build_mask_135(self):
        mask = torch.zeros(5, 5, device=self.b135_weight.device)
        for i in range(5):
            mask[i, 4 - i] = 1.0
        return mask.view(1, 1, 5, 5)

    def forward(self, x):
        residual = x
        out = self.compress(x)

        f0 = self.b0(out)
        f90 = self.b90(out)
        f_std = self.b_std(out)

        w45 = self.b45_weight * self._build_mask_45()
        f45 = self.b45_bn(F.conv2d(out, w45, padding=2, groups=out.shape[1]))

        w135 = self.b135_weight * self._build_mask_135()
        f135 = self.b135_bn(F.conv2d(out, w135, padding=2, groups=out.shape[1]))

        w = F.softmax(self.dir_w, dim=0)
        fused = (w[0] * f0 + w[1] * f45 + w[2] * f90 + w[3] * f135 + w[4] * f_std)

        return self.post(fused) + residual
