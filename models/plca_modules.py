"""Decoder primitives for PLCA-CD."""
import torch
from torch import nn
from torch.nn import functional as F


def cba(in_channels, out_channels, kernel=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2,
                  groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


def relu_block(in_channels, out_channels, kernel=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class PLCAFusion(nn.Module):
    """Fuse a coarse feature and a lateral difference at the lateral resolution."""

    def __init__(self):
        super().__init__()
        self.high = cba(64, 64)
        self.low = cba(64, 64)
        self.fuse = cba(128, 64)
        self.local = cba(64, 64, 3, groups=64)
        self.coarse = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(64, 16, 1), nn.SiLU(),
            nn.Conv2d(16, 64, 1), nn.Sigmoid(),
        )
        self.gate = nn.Sequential(cba(128, 64), nn.Conv2d(64, 64, 1), nn.Sigmoid())
        self.res_scale = nn.Parameter(torch.ones(1, 64, 1, 1))
        self.norm = nn.BatchNorm2d(64)

    def forward(self, high, low):
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([self.high(high), self.low(low)], dim=1))
        local = self.local(fused) if self.local is not None else torch.zeros_like(fused)
        gate = self.gate(torch.cat([fused, local], dim=1)) if self.gate is not None else 0.5
        coarse = self.coarse(fused) if self.coarse is not None else 1.0
        return self.norm(fused * gate * coarse + local * (1 - gate) + self.res_scale * fused)


def standard_head():
    return nn.Sequential(
        nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        relu_block(64, 32, 3), nn.Conv2d(32, 2, 1),
    )


class ProgUp(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            cba(64, 32, 3),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            cba(32, 32, 3), nn.Conv2d(32, 2, 1),
        )
