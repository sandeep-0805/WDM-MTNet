"""Multi-task segmentation, boundary, focal classification, and uncertainty-weighted losses."""

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from preprocessing import extract_boundary_mask


def weighted_structure_loss(
    logits: torch.Tensor,
    mask: torch.Tensor,
    sample_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Structure-aware weighted BCE + weighted IoU loss (F3Net / PraNet style).

    Up-weights hard pixels near polyp boundaries using local contrast weights
    computed from average-pooled ground truth masks.
    """
    weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)

    wbce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / (weit.sum(dim=(2, 3)) + 1e-8)

    probs = torch.sigmoid(logits)
    inter = ((probs * mask) * weit).sum(dim=(2, 3))
    union = ((probs + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)

    per_sample = (wbce + wiou).squeeze(1)  # (B,)
    if sample_mask is not None:
        valid = sample_mask.to(device=per_sample.device, dtype=per_sample.dtype)
        denom = valid.sum()
        if denom < 0.5:
            return per_sample.sum() * 0.0
        return (per_sample * valid).sum() / denom
    return per_sample.mean()


def soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    sample_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-sample differentiable Dice loss."""
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = (probs + target).sum(dim=(1, 2, 3))
    per_sample = 1.0 - (2.0 * inter + eps) / (denom + eps)

    if sample_mask is not None:
        valid = sample_mask.to(device=per_sample.device, dtype=per_sample.dtype)
        count = valid.sum()
        if count < 0.5:
            return per_sample.sum() * 0.0
        return (per_sample * valid).sum() / count
    return per_sample.mean()


class FocalCrossEntropyLoss(nn.Module):
    """Class-imbalance-aware Focal Cross-Entropy supporting partial-label masking."""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        m_cls: torch.Tensor,
    ) -> torch.Tensor:
        valid = m_cls > 0.5
        if not torch.any(valid):
            return logits.sum() * 0.0

        valid_logits = logits[valid]
        valid_targets = targets[valid]
        weight = self.class_weights.to(valid_logits.device) if self.class_weights is not None else None

        ce = F.cross_entropy(valid_logits, valid_targets, weight=weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(valid_logits, valid_targets, reduction="none"))
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


class MultiTaskLoss(nn.Module):
    """
    Joint objective combining multi-scale structure-aware segmentation,
    high-frequency edge supervision, and masked focal classification with
    optional homoscedastic task-uncertainty weighting.
    """

    def __init__(
        self,
        use_uncertainty_weighting: bool = True,
        seg_weight: float = 1.0,
        cls_weight: float = 0.5,
        edge_weight: float = 0.5,
        focal_gamma: float = 2.0,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight
        self.edge_weight = edge_weight
        self.cls_loss_fn = FocalCrossEntropyLoss(gamma=focal_gamma, class_weights=class_weights)

        if use_uncertainty_weighting:
            # log(sigma^2) parameters for [seg, cls]
            self.log_vars = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        else:
            self.log_vars = None

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        gt_mask: torch.Tensor,
        m_seg: torch.Tensor,
        cls_label: torch.Tensor,
        m_cls: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        l_main = weighted_structure_loss(outputs["seg_logits"], gt_mask, m_seg)
        l_coarse = weighted_structure_loss(outputs["coarse_logits"], gt_mask, m_seg)
        l_z2 = weighted_structure_loss(outputs["aux_z2_logits"], gt_mask, m_seg)
        l_z3 = weighted_structure_loss(outputs["aux_z3_logits"], gt_mask, m_seg)
        l_seg_region = l_main + 0.5 * l_coarse + 0.25 * (l_z2 + l_z3)

        if "edge_logits" in outputs:
            gt_edge = extract_boundary_mask(gt_mask, kernel_size=3)
            edge_bce = F.binary_cross_entropy_with_logits(outputs["edge_logits"], gt_edge, reduction="none")
            edge_bce = (edge_bce.mean(dim=(1, 2, 3)) * m_seg).sum() / (m_seg.sum() + 1e-8)
            edge_dice = soft_dice_loss(outputs["edge_logits"], gt_edge, m_seg)
            l_edge = edge_bce + edge_dice
        else:
            l_edge = l_main * 0.0

        l_seg_total = l_seg_region + self.edge_weight * l_edge
        l_cls = self.cls_loss_fn(outputs["cls_logits"], cls_label, m_cls)
        has_cls = (m_cls > 0.5).any().to(dtype=l_seg_total.dtype)

        if self.use_uncertainty_weighting and self.log_vars is not None:
            s_seg, s_cls = torch.clamp(self.log_vars, min=-4.0, max=4.0)
            term_seg = 0.5 * torch.exp(-s_seg) * l_seg_total + 0.5 * s_seg
            term_cls = has_cls * (0.5 * torch.exp(-s_cls) * l_cls + 0.5 * s_cls)
            total = term_seg + term_cls
            sigma_seg = torch.exp(0.5 * s_seg).detach()
            sigma_cls = torch.exp(0.5 * s_cls).detach()
        else:
            total = self.seg_weight * l_seg_total + self.cls_weight * has_cls * l_cls
            sigma_seg = torch.tensor(1.0, device=total.device)
            sigma_cls = torch.tensor(1.0, device=total.device)

        return {
            "total": total,
            "seg": l_seg_total.detach(),
            "edge": l_edge.detach(),
            "cls": l_cls.detach(),
            "sigma_seg": sigma_seg,
            "sigma_cls": sigma_cls,
        }
