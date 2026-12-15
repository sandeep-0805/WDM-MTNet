"""Top-down segmentation decoder, high-resolution fusion head, and edge auxiliary head."""

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import ConvBNAct
from novel_modules import DepthwiseSeparableConv


class DecoderStage(nn.Module):
    """Top-down skip-fusion decoder block with optional deep-supervision logit head."""

    def __init__(self, high_channels: int, skip_channels: int) -> None:
        super().__init__()
        self.reduce = ConvBNAct(high_channels + skip_channels, skip_channels, kernel_size=1, padding=0)
        self.refine = nn.Sequential(
            DepthwiseSeparableConv(skip_channels, kernel_size=3),
            DepthwiseSeparableConv(skip_channels, kernel_size=3),
        )
        self.aux_head = nn.Conv2d(skip_channels, 1, kernel_size=1)

    def forward(
        self, high_feat: torch.Tensor, skip_feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        up_high = F.interpolate(
            high_feat, size=skip_feat.shape[2:], mode="bilinear", align_corners=False
        )
        fused = self.reduce(torch.cat([up_high, skip_feat], dim=1))
        out = fused + self.refine(fused)
        aux_logit = self.aux_head(out)
        return out, aux_logit


class SegmentationDecoder(nn.Module):
    """
    Hierarchical 3-stage top-down decoder (strides 32 -> 16 -> 8 -> 4).

    Outputs decoded features at stride 4 (F_dec) alongside coarse and auxiliary
    segmentation logits for deep supervision.
    """

    def __init__(self, channels: Sequence[int] = (64, 128, 192, 256)) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stage3 = DecoderStage(high_channels=c4, skip_channels=c3)
        self.stage2 = DecoderStage(high_channels=c3, skip_channels=c2)
        self.stage1 = DecoderStage(high_channels=c2, skip_channels=c1)

    def forward(
        self, bottleneck: torch.Tensor, skips: List[torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        # skips = [E1_hat (H/4), E2_hat (H/8), E3_hat (H/16)]
        e1, e2, e3 = skips
        d3, z3 = self.stage3(bottleneck, e3)
        d2, z2 = self.stage2(d3, e2)
        f_dec, z_coarse = self.stage1(d2, e1)
        return {
            "f_dec": f_dec,
            "z_coarse": z_coarse,
            "z2": z2,
            "z3": z3,
        }


class FinalSegHead(nn.Module):
    """Fuses prototype-refined stride-4 features with H/2 spatial stem to predict full-res mask."""

    def __init__(self, dec_channels: int, stem_channels: int) -> None:
        super().__init__()
        self.fuse = ConvBNAct(dec_channels + stem_channels, dec_channels, kernel_size=1, padding=0)
        self.refine = DepthwiseSeparableConv(dec_channels, kernel_size=3)
        self.pred = nn.Conv2d(dec_channels, 1, kernel_size=1)

    def forward(
        self, f_dec_ref: torch.Tensor, s0: torch.Tensor, target_hw: Tuple[int, int]
    ) -> torch.Tensor:
        up = F.interpolate(f_dec_ref, size=s0.shape[2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([up, s0], dim=1))
        out = fused + self.refine(fused)
        logits = self.pred(out)
        return F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)


class EdgeAuxHead(nn.Module):
    """Supervises high-frequency Haar sub-bands at stage 1 against polyp contour ground truth."""

    def __init__(self, hf_channels: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            ConvBNAct(hf_channels, max(16, hf_channels // 3), kernel_size=3, padding=1),
            nn.Conv2d(max(16, hf_channels // 3), 1, kernel_size=1),
        )

    def forward(self, hf_feat: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        logits = self.head(hf_feat)
        return F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
