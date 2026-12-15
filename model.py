"""Complete WDM-MTNet multi-task architecture and builder utilities."""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from classification_head import MaskDisentangledClassifier, PrototypeSpatialRefiner
from config import ModelConfig
from encoder import MultiScaleEncoder
from novel_modules import ASGCB, HFDR
from segmentation_decoder import EdgeAuxHead, FinalSegHead, SegmentationDecoder


class WDM_MTNet(nn.Module):
    """
    Wavelet-Decoupled Multi-Task Network (WDM-MTNet) for joint colorectal polyp
    segmentation and histopathological neoplasm classification.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c1, c2, c3, c4 = cfg.decoder_channels

        self.encoder = MultiScaleEncoder(
            backbone_name=cfg.backbone,
            pretrained=cfg.pretrained_backbone,
            stem_channels=cfg.stem_channels,
            out_channels=cfg.decoder_channels,
        )

        # Skip refinement (HFDR) on stages 1..3
        if cfg.use_hfdr:
            self.hfdr_modules = nn.ModuleList([HFDR(c1), HFDR(c2), HFDR(c3)])
        else:
            self.hfdr_modules = None

        # Global context bottleneck (ASGCB) on stage 4
        self.bottleneck = ASGCB(c4) if cfg.use_asgcb else nn.Identity()

        self.decoder = SegmentationDecoder(channels=cfg.decoder_channels)

        self.cls_head = MaskDisentangledClassifier(
            dec_channels=c1,
            skip_channels=c1,
            num_classes=cfg.num_classes,
            embed_dim=cfg.cls_embed_dim,
            dropout=cfg.cls_dropout,
            use_seg_to_cls=cfg.use_seg_to_cls,
        )

        self.cls_to_seg_refiner = (
            PrototypeSpatialRefiner(dec_channels=c1, embed_dim=cfg.cls_embed_dim)
            if cfg.use_cls_to_seg
            else None
        )

        self.final_seg_head = FinalSegHead(dec_channels=c1, stem_channels=cfg.stem_channels)
        self.edge_head = EdgeAuxHead(hf_channels=3 * c1) if cfg.use_hfdr else None

    def forward(
        self,
        x: torch.Tensor,
        m_cls: Optional[torch.Tensor] = None,
        gt_mask: Optional[torch.Tensor] = None,
        gt_mix_alpha: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
          x: Input RGB tensor (B, 3, H, W).
          m_cls: Optional float mask (B,) in {0, 1} indicating classification label presence.
          gt_mask: Optional ground-truth mask (B, 1, H, W) used only when gt_mix_alpha > 0
                   during early training warmup.
          gt_mix_alpha: Scheduled mixing weight in [0, 1] for stabilizing early MDBE pooling.
        """
        target_hw = (x.shape[2], x.shape[3])
        enc_out = self.encoder(x)
        s0: torch.Tensor = enc_out["s0"]  # type: ignore[assignment]
        e1, e2, e3, e4 = enc_out["features"]  # type: ignore[misc]

        hf1: Optional[torch.Tensor] = None
        if self.hfdr_modules is not None:
            e1_ref, hf1 = self.hfdr_modules[0](e1)
            e2_ref, _ = self.hfdr_modules[1](e2)
            e3_ref, _ = self.hfdr_modules[2](e3)
            skips: List[torch.Tensor] = [e1_ref, e2_ref, e3_ref]
        else:
            skips = [e1, e2, e3]

        b4 = self.bottleneck(e4)
        dec_out = self.decoder(b4, skips)
        f_dec = dec_out["f_dec"]
        z_coarse = dec_out["z_coarse"]

        m_fg = torch.sigmoid(z_coarse)
        if self.training and gt_mask is not None and gt_mix_alpha > 0.0:
            gt_ds = F.interpolate(gt_mask, size=m_fg.shape[2:], mode="nearest")
            m_fg = (1.0 - gt_mix_alpha) * m_fg + gt_mix_alpha * gt_ds

        cls_out = self.cls_head(f_dec=f_dec, e1_refined=skips[0], m_fg=m_fg)

        if self.cls_to_seg_refiner is not None:
            ref_out = self.cls_to_seg_refiner(
                f_dec=f_dec,
                e_proto=cls_out["e_proto"],
                e_diag=cls_out["e_diag"],
                m_cls=m_cls,
            )
            f_dec_ref = ref_out["f_dec_ref"]
            s_proto = ref_out["s_proto"]
        else:
            f_dec_ref = f_dec
            s_proto = torch.zeros_like(z_coarse)

        z_seg = self.final_seg_head(f_dec_ref=f_dec_ref, s0=s0, target_hw=target_hw)
        z_coarse_up = F.interpolate(z_coarse, size=target_hw, mode="bilinear", align_corners=False)
        z2_up = F.interpolate(dec_out["z2"], size=target_hw, mode="bilinear", align_corners=False)
        z3_up = F.interpolate(dec_out["z3"], size=target_hw, mode="bilinear", align_corners=False)

        outputs: Dict[str, torch.Tensor] = {
            "seg_logits": z_seg,
            "coarse_logits": z_coarse_up,
            "aux_z2_logits": z2_up,
            "aux_z3_logits": z3_up,
            "cls_logits": cls_out["cls_logits"],
            "m_int": cls_out["m_int"],
            "m_bnd": cls_out["m_bnd"],
            "s_proto": s_proto,
        }
        if self.edge_head is not None and hf1 is not None:
            outputs["edge_logits"] = self.edge_head(hf1, target_hw=target_hw)

        return outputs


def build_model(cfg: ModelConfig) -> WDM_MTNet:
    """Instantiate WDM-MTNet or WDM-MTNet-Lite from configuration."""
    return WDM_MTNet(cfg)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
