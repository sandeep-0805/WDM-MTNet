"""Mask-Disentangled Bidirectional Exchange (MDBE) classification and prototype refinement."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from novel_modules import DepthwiseSeparableConv


class MaskDisentangledClassifier(nn.Module):
    """
    MDBE Step A (Segmentation -> Classification).

    Derives soft interior (M_int) and boundary-rim (M_bnd) masks via differentiable
    morphological pooling on the coarse polyp mask, pools disentangled foreground
    lesion descriptors alongside global context, and predicts neoplasm logits plus
    a class-prototype embedding for reverse decoder refinement.
    """

    def __init__(
        self,
        dec_channels: int = 64,
        skip_channels: int = 64,
        num_classes: int = 2,
        embed_dim: int = 64,
        dropout: float = 0.3,
        use_seg_to_cls: bool = True,
    ) -> None:
        super().__init__()
        self.use_seg_to_cls = use_seg_to_cls
        self.num_classes = num_classes
        in_feat_dim = dec_channels + skip_channels
        pooled_dim = in_feat_dim * 3 if use_seg_to_cls else in_feat_dim

        self.mlp = nn.Sequential(
            nn.Linear(pooled_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.SiLU(inplace=True),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.prototypes = nn.Parameter(torch.randn(num_classes, embed_dim) * 0.02)
        self.diag_proj = nn.Linear(embed_dim, embed_dim)

    @staticmethod
    def _masked_pool(feat: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        weights = mask + eps
        denom = weights.sum(dim=(2, 3), keepdim=False)  # (B, 1)
        num = (feat * weights).sum(dim=(2, 3), keepdim=False)  # (B, C)
        return num / denom

    def forward(
        self,
        f_dec: torch.Tensor,
        e1_refined: torch.Tensor,
        m_fg: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        f_cls = torch.cat([f_dec, e1_refined], dim=1)
        z_ctx = f_cls.mean(dim=(2, 3))

        if self.use_seg_to_cls:
            m_dilate = F.max_pool2d(m_fg, kernel_size=3, stride=1, padding=1)
            m_erode = -F.max_pool2d(-m_fg, kernel_size=3, stride=1, padding=1)
            m_int = m_erode
            m_bnd = torch.clamp(m_dilate - m_erode, min=0.0, max=1.0)
            z_int = self._masked_pool(f_cls, m_int)
            z_bnd = self._masked_pool(f_cls, m_bnd)
            pooled = torch.cat([z_int, z_bnd, z_ctx], dim=1)
        else:
            m_int = m_fg
            m_bnd = torch.zeros_like(m_fg)
            pooled = z_ctx

        e_diag = self.mlp(pooled)
        cls_logits = self.classifier(e_diag)
        probs = F.softmax(cls_logits, dim=1)
        e_proto = torch.matmul(probs, self.prototypes) + self.diag_proj(e_diag)

        return {
            "cls_logits": cls_logits,
            "e_diag": e_diag,
            "e_proto": e_proto,
            "m_int": m_int,
            "m_bnd": m_bnd,
        }


class PrototypeSpatialRefiner(nn.Module):
    """
    MDBE Step B (Classification -> Segmentation).

    Computes pixel-to-prototype cosine similarity and FiLM channel modulation to
    suppress polyp-like colonic folds while respecting missing-label gating (m_cls=0).
    """

    def __init__(self, dec_channels: int = 64, embed_dim: int = 64) -> None:
        super().__init__()
        self.feat_proj = nn.Conv2d(dec_channels, embed_dim, kernel_size=1, bias=False)
        self.film = nn.Linear(embed_dim, dec_channels * 2)
        self.gate_head = nn.Linear(embed_dim, 1)
        self.sim_fuse = nn.Sequential(
            nn.Conv2d(dec_channels + 1, dec_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(dec_channels),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(dec_channels, kernel_size=3),
        )

    def forward(
        self,
        f_dec: torch.Tensor,
        e_proto: torch.Tensor,
        e_diag: torch.Tensor,
        m_cls: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Pixel-to-prototype cosine similarity map S_proto in [-1, 1]
        proj_feat = F.normalize(self.feat_proj(f_dec), p=2, dim=1, eps=1e-6)
        norm_proto = F.normalize(e_proto, p=2, dim=1, eps=1e-6).unsqueeze(-1).unsqueeze(-1)
        s_proto = (proj_feat * norm_proto).sum(dim=1, keepdim=True)

        # Channel FiLM modulation
        gamma, beta = self.film(e_proto).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        film_out = gamma * f_dec + beta

        spatial_out = self.sim_fuse(torch.cat([f_dec, s_proto], dim=1))
        conf_gate = torch.sigmoid(self.gate_head(e_diag)).view(-1, 1, 1, 1)

        # Zero out feedback cleanly on segmentation-only samples during mixed training
        if m_cls is not None:
            task_mask = m_cls.to(device=f_dec.device, dtype=f_dec.dtype).view(-1, 1, 1, 1)
            eta = conf_gate * task_mask
        else:
            eta = conf_gate

        f_dec_ref = f_dec + eta * (film_out + spatial_out)
        return {"f_dec_ref": f_dec_ref, "s_proto": s_proto, "eta": eta}
