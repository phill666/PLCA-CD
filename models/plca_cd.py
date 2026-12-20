"""Shared PVTv2-B0 encoder with a PLCA or standard feature pyramid."""
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .plca_modules import PLCAFusion, ProgUp, relu_block, standard_head


def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(module.weight, 0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)


class PLCACD(nn.Module):
    def __init__(self, *, baseline_m0=False, no_local=False, no_coarse=False,
                 no_spatial_gate=False, no_progup=False, no_ds=False,
                 pretrained=True, pretrained_path=None):
        super().__init__()
        if baseline_m0 and any((no_local, no_coarse, no_spatial_gate, no_progup)):
            raise ValueError("Component ablations require the PLCA decoder")
        options = {}
        if pretrained_path is not None:
            if not pretrained:
                raise ValueError("An offline checkpoint requires pretrained=True")
            path = Path(pretrained_path).resolve(strict=True)
            options["pretrained_cfg_overlay"] = {"file": str(path)}
        self.backbone = timm.create_model("pvt_v2_b0", pretrained=pretrained, **options)
        del self.backbone.head, self.backbone.head_drop
        self.baseline_m0 = baseline_m0
        self.use_ds = not (baseline_m0 or no_ds)
        self.diffs = nn.ModuleList(relu_block(c, 64) for c in (32, 64, 160, 256))
        self.fusions = nn.ModuleList(
            relu_block(64, 64, 3) if baseline_m0 else PLCAFusion() for _ in range(3)
        )
        self.head = standard_head() if baseline_m0 else ProgUp()
        if self.use_ds:
            self.aux2 = nn.Conv2d(64, 2, 1)
            self.aux3 = nn.Conv2d(64, 2, 1)
        for name, module in self.named_children():
            if name != "backbone":
                module.apply(initialize)

        # Remove branches after initialization to preserve the seeded ablation controls.
        for fusion in self.fusions:
            if no_local:
                fusion.local = None
            if no_coarse:
                fusion.coarse = None
            if no_spatial_gate:
                fusion.gate = None
        if no_progup:
            self.head = standard_head()
            self.head.apply(initialize)
        if pretrained_path is not None:
            state = load_file(str(path))
            for key, tensor in self.backbone.state_dict().items():
                if not torch.equal(tensor, state[key]):
                    raise ValueError(f"Backbone weight mismatch: {key}")

    def forward(self, a, b):
        a = self.backbone.patch_embed(a)
        b = self.backbone.patch_embed(b)
        differences = []
        for stage, project in zip(self.backbone.stages, self.diffs):
            a, b = stage(a), stage(b)
            differences.append(project((a - b).abs()))

        feature = differences[-1]
        pyramid = []
        for fusion, lateral in zip(self.fusions, reversed(differences[:-1])):
            if self.baseline_m0:
                up = F.interpolate(feature, size=lateral.shape[-2:], mode="bilinear",
                                   align_corners=False)
                feature = fusion(up + lateral)
            else:
                feature = fusion(feature, lateral)
            pyramid.append(feature)

        logits = self.head(feature)
        if self.training and self.use_ds:
            resize = dict(size=logits.shape[-2:], mode="bilinear", align_corners=False)
            return (logits, F.interpolate(self.aux2(pyramid[1]), **resize),
                    F.interpolate(self.aux3(pyramid[0]), **resize))
        return logits
