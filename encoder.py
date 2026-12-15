"""Shared multi-scale feature encoder and high-resolution spatial stem."""

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torchvision import models


class ConvBNAct(nn.Sequential):
    """Standard Convolution + BatchNorm + Activation block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class HighResStem(nn.Module):
    """Lightweight H/2 spatial stem to preserve sub-2% small polyps."""

    def __init__(self, in_channels: int = 3, out_channels: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


def _build_backbone_stages(
    backbone_name: str, pretrained: bool
) -> Tuple[nn.ModuleList, List[int]]:
    """
    Construct stage-sliced torchvision backbone and return its stage channel widths.

    All supported backbones yield 4 hierarchical stages at strides [4, 8, 16, 32].
    """
    name = backbone_name.lower()
    if name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.convnext_tiny(weights=weights)
        feats = net.features
        stages = nn.ModuleList([
            nn.Sequential(feats[0], feats[1]),  # stride 4, 96
            nn.Sequential(feats[2], feats[3]),  # stride 8, 192
            nn.Sequential(feats[4], feats[5]),  # stride 16, 384
            nn.Sequential(feats[6], feats[7]),  # stride 32, 768
        ])
        return stages, [96, 192, 384, 768]

    if name == "efficientnet_b2":
        weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b2(weights=weights)
        feats = net.features
        stages = nn.ModuleList([
            nn.Sequential(feats[0], feats[1], feats[2]),  # stride 4, 24
            feats[3],                                      # stride 8, 48
            nn.Sequential(feats[4], feats[5]),             # stride 16, 120
            nn.Sequential(feats[6], feats[7]),             # stride 32, 352
        ])
        return stages, [24, 48, 120, 352]

    if name == "resnet34":
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet34(weights=weights)
        stages = nn.ModuleList([
            nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),  # stride 4, 64
            net.layer2,                                                             # stride 8, 128
            net.layer3,                                                             # stride 16, 256
            net.layer4,                                                             # stride 32, 512
        ])
        return stages, [64, 128, 256, 512]

    raise ValueError(
        f"Unsupported backbone '{backbone_name}'. "
        "Choose from: 'convnext_tiny', 'efficientnet_b2', 'resnet34'."
    )


class MultiScaleEncoder(nn.Module):
    """
    Shared encoder producing high-res stem S0 (H/2) and projected multi-scale
    features [E1, E2, E3, E4] at strides [4, 8, 16, 32].
    """

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        stem_channels: int = 32,
        out_channels: Sequence[int] = (64, 128, 192, 256),
    ) -> None:
        super().__init__()
        if len(out_channels) != 4:
            raise ValueError("out_channels must have exactly 4 entries for strides [4, 8, 16, 32].")

        self.hr_stem = HighResStem(in_channels=3, out_channels=stem_channels)
        self.stages, stage_dims = _build_backbone_stages(backbone_name, pretrained)
        self.projections = nn.ModuleList([
            ConvBNAct(in_c, out_c, kernel_size=1, stride=1, padding=0)
            for in_c, out_c in zip(stage_dims, out_channels)
        ])

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        s0 = self.hr_stem(x)
        projected: List[torch.Tensor] = []
        feat = x
        for stage, proj in zip(self.stages, self.projections):
            feat = stage(feat)
            projected.append(proj(feat))
        return {"s0": s0, "features": projected}
