"""Independent per-dataset evaluation, stratified small-polyp analysis, and visualizations."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from augmentation import PolypEvalTransform
from config import ModelConfig
from dataset import (
    PolypMultiTaskDataset,
    PolypSample,
    discover_image_mask_pairs,
    load_manifest_csv,
    load_pranet_benchmark_splits,
)
from model import build_model
from preprocessing import load_rgb_image
from validate import compute_classification_metrics, compute_segmentation_metrics_single


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    """Compute mean, std, and 95% bootstrap confidence interval."""
    arr = np.asarray([v for v in values if not np.isnan(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    boot_means = [
        float(rng.choice(arr, size=arr.size, replace=True).mean()) for _ in range(n_boot)
    ]
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
    }


def save_qualitative_panel(
    image_path: str,
    gt_mask: np.ndarray,
    prob_map: np.ndarray,
    save_path: Path,
) -> None:
    """Save side-by-side [Image | GT | Pred Mask | Boundary Overlay] panel."""
    orig = load_rgb_image(image_path)
    h, w = prob_map.shape
    orig_resized = np.array(Image.fromarray(orig).resize((w, h), Image.BILINEAR))

    pred_bin = (prob_map >= 0.5).astype(np.uint8)
    gt_rgb = np.stack([gt_mask * 255] * 3, axis=-1).astype(np.uint8)
    pred_rgb = np.stack([pred_bin * 255] * 3, axis=-1).astype(np.uint8)

    overlay = orig_resized.copy()
    # Green = GT, Red = Prediction
    overlay[gt_mask > 0.5, 1] = np.clip(overlay[gt_mask > 0.5, 1].astype(int) + 90, 0, 255)
    overlay[pred_bin > 0.5, 0] = np.clip(overlay[pred_bin > 0.5, 0].astype(int) + 90, 0, 255)

    panel = np.concatenate([orig_resized, gt_rgb, pred_rgb, overlay], axis=1)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(save_path)


@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    samples: List[PolypSample],
    device: torch.device,
    image_size: tuple = (352, 352),
    batch_size: int = 16,
    vis_dir: Path = None,
    max_vis: int = 12,
) -> Dict[str, object]:
    """Evaluate a single cohort independently with small-polyp stratification."""
    model.eval()
    ds = PolypMultiTaskDataset(samples, transform=PolypEvalTransform(image_size=image_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    all_seg: List[Dict[str, float]] = []
    small_seg: List[Dict[str, float]] = []  # Polyp area < 1% of image
    cls_targets: List[int] = []
    cls_probs: List[float] = []
    vis_count = 0

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].squeeze(1).numpy()
        m_seg = batch["m_seg"].numpy()
        c_lbl = batch["cls_label"].numpy()
        m_cls = batch["m_cls"].numpy()
        img_paths = batch["image_path"]

        outputs = model(images, m_cls=None)
        seg_probs = torch.sigmoid(outputs["seg_logits"]).squeeze(1).cpu().numpy()
        c_prob = torch.softmax(outputs["cls_logits"], dim=1)[:, 1].cpu().numpy()

        for i in range(len(images)):
            if m_seg[i] > 0.5:
                m = compute_segmentation_metrics_single(seg_probs[i], masks[i], include_hd95=True)
                all_seg.append(m)
                area_ratio = float((masks[i] > 0.5).mean())
                if area_ratio < 0.01:
                    small_seg.append(m)
                if vis_dir is not None and vis_count < max_vis:
                    save_qualitative_panel(
                        img_paths[i],
                        (masks[i] > 0.5).astype(np.uint8),
                        seg_probs[i],
                        vis_dir / f"sample_{vis_count:03d}.png",
                    )
                    vis_count += 1
            if m_cls[i] > 0.5:
                cls_targets.append(int(c_lbl[i]))
                cls_probs.append(float(c_prob[i]))

    results: Dict[str, object] = {"num_samples": len(samples), "num_small_polyps": len(small_seg)}
    if all_seg:
        results["segmentation"] = {
            k: bootstrap_ci([r[k] for r in all_seg]) for k in all_seg[0].keys()
        }
    if small_seg:
        results["small_polyp_segmentation"] = {
            k: bootstrap_ci([r[k] for r in small_seg]) for k in ("dice", "iou", "boundary_iou")
        }
    if cls_targets:
        results["classification"] = compute_classification_metrics(
            np.asarray(cls_targets, dtype=np.int64),
            np.asarray(cls_probs, dtype=np.float64),
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WDM-MTNet per dataset.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--pranet-dir", type=Path, default=None, help="Evaluate all 5 PraNet TestDataset cohorts independently.")
    parser.add_argument("--pranet-test-dir", type=Path, default=None, help="Separate TestDataset path (e.g., Kaggle).")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--dataset-name", type=str, default="ExternalOOD")
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/eval_results.json"))
    parser.add_argument("--vis-dir", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg: ModelConfig = ckpt.get("model_cfg", ModelConfig())
    model_cfg.pretrained_backbone = False
    model = build_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    if args.pranet_dir or args.pranet_test_dir:
        test_sets = load_pranet_benchmark_splits(
            pranet_root=args.pranet_dir, test_dir=args.pranet_test_dir
        )["test_sets"]
        all_res: Dict[str, object] = {}
        for name, samples in test_sets.items():
            vis_sub = (args.vis_dir / name) if args.vis_dir is not None else None
            all_res[name] = evaluate_dataset(
                model,
                samples,
                device=device,
                image_size=(args.image_size, args.image_size),
                vis_dir=vis_sub,
            )
        res = all_res
    elif args.test_csv:
        samples = load_manifest_csv(args.test_csv)
        res = evaluate_dataset(
            model,
            samples,
            device=device,
            image_size=(args.image_size, args.image_size),
            vis_dir=args.vis_dir,
        )
    elif args.dataset_dir:
        samples = discover_image_mask_pairs(args.dataset_dir, dataset_name=args.dataset_name)
        res = evaluate_dataset(
            model,
            samples,
            device=device,
            image_size=(args.image_size, args.image_size),
            vis_dir=args.vis_dir,
        )
    else:
        raise ValueError("Provide --pranet-dir, --pranet-test-dir, --test-csv, or --dataset-dir.")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
