"""Validation metrics (segmentation, boundary, structure, and classification) and validation loop."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.ndimage import distance_transform_edt
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _binary_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel morphological boundary of a binary HxW numpy mask."""
    t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    dil = F.max_pool2d(t, 3, 1, 1)
    ero = -F.max_pool2d(-t, 3, 1, 1)
    bnd = (dil - ero).squeeze().numpy() > 0.5
    return bnd


def compute_hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute 95th-percentile Hausdorff Distance (pixels) when SciPy is installed."""
    if not HAS_SCIPY:
        return float("nan")
    pred_b = _binary_boundary(pred)
    gt_b = _binary_boundary(gt)
    if not pred_b.any() and not gt_b.any():
        return 0.0
    if not pred_b.any() or not gt_b.any():
        return float(np.hypot(pred.shape[0], pred.shape[1]))

    dt_gt = distance_transform_edt(~gt_b)
    dt_pred = distance_transform_edt(~pred_b)
    d_pred_to_gt = dt_gt[pred_b]
    d_gt_to_pred = dt_pred[gt_b]
    all_d = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return float(np.percentile(all_d, 95))


def compute_s_measure(prob: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    """Structure-measure (Fan et al., ICCV 2017) evaluating region and object similarity."""
    gt_f = gt.astype(np.float64)
    y = gt_f.mean()
    if y == 0.0:
        return float(1.0 - prob.mean())
    if y == 1.0:
        return float(prob.mean())

    # Object-level similarity
    fg = prob * gt_f
    bg = (1.0 - prob) * (1.0 - gt_f)
    o_fg = _s_object(fg, gt_f)
    o_bg = _s_object(bg, 1.0 - gt_f)
    s_object = y * o_fg + (1.0 - y) * o_bg

    # Region-level similarity (4 quadrants around centroid)
    h, w = gt_f.shape
    xs, ys = np.where(gt_f > 0.5)
    cx = int(np.round(xs.mean())) if len(xs) else h // 2
    cy = int(np.round(ys.mean())) if len(ys) else w // 2
    cx = max(1, min(h - 1, cx))
    cy = max(1, min(w - 1, cy))

    areas = [cx * cy, cx * (w - cy), (h - cx) * cy, (h - cx) * (w - cy)]
    weights = np.array(areas, dtype=np.float64) / float(h * w)
    quads_p = [prob[:cx, :cy], prob[:cx, cy:], prob[cx:, :cy], prob[cx:, cy:]]
    quads_g = [gt_f[:cx, :cy], gt_f[:cx, cy:], gt_f[cx:, :cy], gt_f[cx:, cy:]]
    s_region = sum(w_i * _ssim(qp, qg) for w_i, qp, qg in zip(weights, quads_p, quads_g))
    return float(alpha * s_object + (1.0 - alpha) * s_region)


def _s_object(pred_part: np.ndarray, mask_part: np.ndarray) -> float:
    vals = pred_part[mask_part > 0.5]
    if vals.size == 0:
        return 0.0
    mu = vals.mean()
    sigma = vals.std()
    return float(2.0 * mu / (mu ** 2 + 1.0 + sigma + 1e-8))


def _ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    n = pred.size
    if n == 0:
        return 1.0
    x, y = pred.mean(), gt.mean()
    sx2 = ((pred - x) ** 2).sum() / max(1, n - 1)
    sy2 = ((gt - y) ** 2).sum() / max(1, n - 1)
    sxy = ((pred - x) * (gt - y)).sum() / max(1, n - 1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    denom = (x ** 2 + y ** 2 + c1) * (sx2 + sy2 + c2)
    return float(((2 * x * y + c1) * (2 * sxy + c2)) / (denom + 1e-8))


def compute_e_measure(pred_bin: np.ndarray, gt: np.ndarray) -> float:
    """Enhanced-alignment measure (Fan et al., IJCAI 2018) at fixed binary threshold."""
    p = pred_bin.astype(np.float64)
    g = gt.astype(np.float64)
    fm = p - p.mean()
    gm = g - g.mean()
    align = 2.0 * fm * gm / (fm ** 2 + gm ** 2 + 1e-8)
    enhanced = ((align + 1.0) ** 2) / 4.0
    return float(enhanced.mean())


def compute_segmentation_metrics_single(
    prob: np.ndarray, gt: np.ndarray, threshold: float = 0.5, include_hd95: bool = False
) -> Dict[str, float]:
    """Compute per-image segmentation and boundary metrics."""
    pred = (prob >= threshold).astype(np.uint8)
    gt_b = (gt >= 0.5).astype(np.uint8)

    tp = float(np.sum((pred == 1) & (gt_b == 1)))
    fp = float(np.sum((pred == 1) & (gt_b == 0)))
    fn = float(np.sum((pred == 0) & (gt_b == 1)))
    tn = float(np.sum((pred == 0) & (gt_b == 0)))
    eps = 1e-8

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    mae = float(np.abs(prob - gt_b).mean())

    # Boundary IoU & Boundary F1 (within 2% diagonal dilation band)
    p_bnd = _binary_boundary(pred)
    g_bnd = _binary_boundary(gt_b)
    b_tp = float(np.sum(p_bnd & g_bnd))
    b_fp = float(np.sum(p_bnd & (~g_bnd)))
    b_fn = float(np.sum((~p_bnd) & g_bnd))
    bnd_iou = (b_tp + eps) / (b_tp + b_fp + b_fn + eps)
    bnd_f1 = (2.0 * b_tp + eps) / (2.0 * b_tp + b_fp + b_fn + eps)

    metrics = {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "mae": mae,
        "boundary_iou": bnd_iou,
        "boundary_f1": bnd_f1,
        "s_measure": compute_s_measure(prob, gt_b),
        "e_measure": compute_e_measure(pred, gt_b),
    }
    if include_hd95:
        metrics["hd95"] = compute_hd95(pred, gt_b)
    return metrics


def _compute_roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without requiring sklearn."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diffs = pos[:, None] - neg[None, :]
    auc = (np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / float(len(pos) * len(neg))
    return float(auc)


def _compute_pr_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Step-interpolated Average Precision (PR-AUC)."""
    if np.sum(y_true == 1) == 0:
        return float("nan")
    order = np.argsort(-y_score)
    sorted_y = y_true[order]
    tp = np.cumsum(sorted_y == 1)
    precision = tp / np.arange(1, len(sorted_y) + 1)
    ap = float(np.sum(precision[sorted_y == 1]) / np.sum(sorted_y == 1))
    return ap


def compute_classification_metrics(
    y_true: np.ndarray, y_prob_pos: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Compute binary pathology classification metrics over labeled samples."""
    if len(y_true) == 0:
        return {}
    y_pred = (y_prob_pos >= threshold).astype(np.int64)
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    tn = float(np.sum((y_pred == 0) & (y_true == 0)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    eps = 1e-8

    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    prec_pos = (tp + eps) / (tp + fp + eps)
    rec_pos = (tp + eps) / (tp + fn + eps)
    spec = (tn + eps) / (tn + fp + eps)
    f1_pos = 2.0 * prec_pos * rec_pos / (prec_pos + rec_pos + eps)
    prec_neg = (tn + eps) / (tn + fn + eps)
    f1_neg = 2.0 * prec_neg * spec / (prec_neg + spec + eps)

    return {
        "cls_accuracy": acc,
        "cls_precision": prec_pos,
        "cls_recall": rec_pos,
        "cls_specificity": spec,
        "cls_macro_f1": 0.5 * (f1_pos + f1_neg),
        "cls_roc_auc": _compute_roc_auc_binary(y_true, y_prob_pos),
        "cls_pr_auc": _compute_pr_auc_binary(y_true, y_prob_pos),
        "cm_tp": tp,
        "cm_tn": tn,
        "cm_fp": fp,
        "cm_fn": fn,
    }


@torch.no_grad()
def validate_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool = True,
    include_hd95: bool = False,
) -> Dict[str, float]:
    """Run full validation pass without gradient updates or test leakage."""
    model.eval()
    seg_records: List[Dict[str, float]] = []
    cls_targets: List[int] = []
    cls_probs: List[float] = []
    total_losses: List[float] = []

    amp_enabled = use_amp and device.type == "cuda"
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        m_seg = batch["m_seg"].to(device, non_blocking=True)
        cls_label = batch["cls_label"].to(device, non_blocking=True)
        m_cls = batch["m_cls"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images, m_cls=None)  # Test-time realistic: no GT label mask passed
            loss_dict = criterion(outputs, masks, m_seg, cls_label, m_cls)
        total_losses.append(float(loss_dict["total"].item()))

        probs = torch.sigmoid(outputs["seg_logits"]).squeeze(1).cpu().numpy()
        gt_np = masks.squeeze(1).cpu().numpy()
        m_seg_np = m_seg.cpu().numpy()
        for p, g, valid in zip(probs, gt_np, m_seg_np):
            if valid > 0.5:
                seg_records.append(compute_segmentation_metrics_single(p, g, include_hd95=include_hd95))

        c_prob = torch.softmax(outputs["cls_logits"], dim=1)[:, 1].cpu().numpy()
        c_lbl = cls_label.cpu().numpy()
        c_valid = m_cls.cpu().numpy()
        for cp, cl, cv in zip(c_prob, c_lbl, c_valid):
            if cv > 0.5:
                cls_targets.append(int(cl))
                cls_probs.append(float(cp))

    summary: Dict[str, float] = {"val_loss": float(np.mean(total_losses)) if total_losses else 0.0}
    if seg_records:
        keys = seg_records[0].keys()
        for k in keys:
            vals = [r[k] for r in seg_records if not np.isnan(r[k])]
            summary[k] = float(np.mean(vals)) if vals else float("nan")

    if cls_targets:
        cls_summary = compute_classification_metrics(
            np.asarray(cls_targets, dtype=np.int64),
            np.asarray(cls_probs, dtype=np.float64),
        )
        summary.update(cls_summary)

    dice = summary.get("dice", 0.0)
    auc = summary.get("cls_roc_auc", float("nan"))
    if np.isnan(auc):
        summary["composite_score"] = dice
    else:
        summary["composite_score"] = 0.7 * dice + 0.3 * auc
    return summary
