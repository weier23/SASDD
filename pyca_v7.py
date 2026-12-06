"""PyCA v7: Top-2 mean segment pooling."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PyCAV7(nn.Module):
    """Pyramid Coordinate Attention with Top-2 segment mean."""

    def __init__(self, channels, reduction=32):
        super().__init__()
        c_r = max(16, channels // reduction)
        self.conv1 = nn.Conv2d(channels, c_r, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_r)
        self.conv_h = nn.Conv2d(c_r, channels, 1)
        self.conv_w = nn.Conv2d(c_r, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        S = 4

        # H direction
        h = x.mean(dim=-1, keepdim=True)
        segs = torch.stack([s.mean(dim=-1) for s in x.chunk(S, dim=-1)], dim=-1)
        top2, _ = torch.topk(segs, k=2, dim=-1)
        h_seg = top2.mean(dim=-1, keepdim=True)
        h = h + h_seg

        # W direction
        w = x.mean(dim=-2, keepdim=True)
        segs = torch.stack([s.mean(dim=-2) for s in x.chunk(S, dim=-2)], dim=-2)
        top2, _ = torch.topk(segs, k=2, dim=-2)
        w_seg = top2.mean(dim=-2, keepdim=True)
        w = w + w_seg

        # CA pipeline
        h = h.squeeze(-1).unsqueeze(-2)
        cat = torch.cat([h, w], dim=-1)
        cat = F.relu(self.bn1(self.conv1(cat)))
        h_out, w_out = torch.split(cat, [H, W], dim=-1)

        a_h = torch.sigmoid(self.conv_h(h_out.transpose(-1, -2)))
        a_w = torch.sigmoid(self.conv_w(w_out))

        return x * a_h * a_w
