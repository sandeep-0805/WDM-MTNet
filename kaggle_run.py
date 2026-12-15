"""End-to-end Kaggle training, 5-dataset OOD evaluation, ONNX export, and archiving script."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

import torch

from config import ExperimentConfig, ModelConfig
from dataset import (
    create_patient_grouped_folds,
    discover_bkai_neopolyp,
    find_cross_split_duplicates,
    load_pranet_benchmark_splits,
)
from evaluate import evaluate_dataset
from inference import benchmark_latency, export_onnx
from model import build_model, count_parameters
from train import run_training


def auto_locate_pranet_root(search_root: Path = Path("/kaggle/input")) -> Optional[Path]:
    """Search Kaggle input mounts for a directory containing TrainDataset."""
    if not search_root.exists():
        return None
    for candidate in sorted(search_root.rglob("TrainDataset")):
        if candidate.is_dir():
            return candidate.parent
    return None


def auto_locate_bkai_root(search_root: Path = Path("/kaggle/input")) -> Optional[Path]:
    """Search Kaggle input mounts for BKAI-IGH NeoPolyp if attached."""
    if not search_root.exists():
        return None
    for candidate in sorted(search_root.rglob("train_gt")):
        if candidate.is_dir():
            return candidate.parent
    return None


def print_results_table(eval_results: dict) -> None:
    """Print clean per-dataset Dice / IoU / Boundary-IoU / S-measure / HD95 / AUC table."""
    header = (
        f"{'Dataset':<20} | {'N':>4} | {'mDice':>7} | {'mIoU':>7} | "
        f"{'BndIoU':>7} | {'S-meas':>7} | {'HD95':>6} | {'AUC':>6}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, metrics in eval_results.items():
        seg = metrics.get("segmentation", {})
        cls = metrics.get("classification", {})
        dice = seg.get("dice", {}).get("mean", float("nan"))
        iou = seg.get("iou", {}).get("mean", float("nan"))
        biou = seg.get("boundary_iou", {}).get("mean", float("nan"))
        sm = seg.get("s_measure", {}).get("mean", float("nan"))
        hd95 = seg.get("hd95", {}).get("mean", float("nan"))
        auc = cls.get("cls_roc_auc", float("nan"))
        n = metrics.get("num_samples", 0)
        print(
            f"{name:<20} | {n:>4} | {dice:>7.4f} | {iou:>7.4f} | "
            f"{biou:>7.4f} | {sm:>7.4f} | {hd95:>6.2f} | {auc:>6.4f}"
        )
    print("=" * len(header) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Total Kaggle runner for WDM-MTNet.")
    parser.add_argument("--pranet-dir", type=Path, default=None, help="Path to `pranet` folder.")
    parser.add_argument("--bkai-dir", type=Path, default=None, help="Optional BKAI-IGH folder.")
    parser.add_argument("--variant", choices=["wdm_mtnet", "wdm_mtnet_lite", "both"], default="wdm_mtnet")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/outputs"))
    parser.add_argument("--skip-smoke-tests", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Run smoke tests first so environment issues fail fast
    if not args.skip_smoke_tests:
        smoke_script = Path(__file__).resolve().parent / "tests" / "test_smoke.py"
        if smoke_script.exists():
            print("Running smoke tests...")
            subprocess.run([sys.executable, str(smoke_script)], check=True)

    # 2. Resolve dataset paths (auto-discover under /kaggle/input if omitted)
    pranet_dir = args.pranet_dir or auto_locate_pranet_root()
    bkai_dir = args.bkai_dir or auto_locate_bkai_root()
    if pranet_dir is None and bkai_dir is None:
        raise FileNotFoundError(
            "Could not find `pranet` (TrainDataset/TestDataset) under /kaggle/input. "
            "Pass --pranet-dir /kaggle/input/<your-dataset-slug>."
        )

    print(f"Using pranet_dir = {pranet_dir}")
    print(f"Using bkai_dir   = {bkai_dir}")

    # 3. Build train/val/test partitions without leakage
    train_samples, val_samples = [], []
    test_sets = {}
    if pranet_dir is not None:
        pranet_splits = load_pranet_benchmark_splits(pranet_root=pranet_dir, val_ratio=0.1, seed=args.seed)
        train_samples.extend(pranet_splits["train"])
        val_samples.extend(pranet_splits["val"])
        test_sets.update(pranet_splits["test_sets"])
        for t_name, t_list in pranet_splits["test_sets"].items():
            dups = find_cross_split_duplicates(train_samples + val_samples, t_list)
            if dups:
                print(f"WARNING: {len(dups)} exact duplicate image(s) found between Train and {t_name}!")

    if bkai_dir is not None:
        bkai_all = discover_bkai_neopolyp(bkai_dir)
        b_train, b_val = create_patient_grouped_folds(bkai_all, num_folds=5, seed=args.seed)[args.fold]
        train_samples.extend(b_train)
        val_samples.extend(b_val)
        test_sets["BKAI-IGH_val_fold"] = b_val

    print(f"Split sizes -> Train: {len(train_samples)} | Val: {len(val_samples)} | Test sets: {list(test_sets.keys())}")

    # 4. Configure, train, evaluate, benchmark, and archive each requested variant
    variants_to_run = ["wdm_mtnet", "wdm_mtnet_lite"] if args.variant == "both" else [args.variant]
    for variant_name in variants_to_run:
        print(f"\n>>> Starting pipeline for variant: {variant_name}")
        model_cfg = ModelConfig.lite() if variant_name == "wdm_mtnet_lite" else ModelConfig()
        model_cfg.pretrained_backbone = not args.no_pretrained
        run_dir = args.output_dir / variant_name

        cfg = ExperimentConfig(model=model_cfg)
        cfg.data.seed = args.seed
        cfg.data.image_size = (args.image_size, args.image_size)
        cfg.data.num_workers = args.num_workers
        cfg.train.epochs = args.epochs
        cfg.train.batch_size = args.batch_size
        cfg.train.learning_rate = args.lr
        cfg.train.output_dir = run_dir

        best_ckpt = run_training(cfg, train_samples, val_samples)

        # 5. Evaluate independently across every test cohort
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        eval_cfg: ModelConfig = ckpt.get("model_cfg", model_cfg)
        eval_cfg.pretrained_backbone = False
        model = build_model(eval_cfg).to(device)
        model.load_state_dict(ckpt["model_state"])

        eval_results = {}
        for name, samples in test_sets.items():
            print(f"Evaluating {name} ({len(samples)} samples)...")
            eval_results[name] = evaluate_dataset(
                model,
                samples,
                device=device,
                image_size=(args.image_size, args.image_size),
                batch_size=args.batch_size,
                vis_dir=run_dir / "vis" / name,
            )

        eval_json = run_dir / "eval_results.json"
        with open(eval_json, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, indent=2)
        print_results_table(eval_results)

        # 6. Benchmark efficiency & export ONNX for Jetson Orin Nano
        print("Parameters:", count_parameters(model))
        lat_fp32 = benchmark_latency(model, device, (args.image_size, args.image_size), fp16=False)
        print(f"Latency FP32 ({device}): {lat_fp32['latency_ms']:.2f} ms ({lat_fp32['fps']:.2f} FPS)")
        if device.type == "cuda":
            lat_fp16 = benchmark_latency(model, device, (args.image_size, args.image_size), fp16=True)
            print(f"Latency FP16 ({device}): {lat_fp16['latency_ms']:.2f} ms ({lat_fp16['fps']:.2f} FPS)")

        try:
            onnx_path = export_onnx(model, run_dir / f"{variant_name}.onnx", (args.image_size, args.image_size))
            print(f"Exported ONNX -> {onnx_path}")
        except Exception as exc:
            print(f"ONNX export skipped ({exc})")

        # 7. Archive all outputs for easy download from Kaggle
        archive_base = args.output_dir.parent / f"{variant_name}_kaggle_results"
        zip_file = shutil.make_archive(str(archive_base), "zip", root_dir=str(run_dir))
        print(f"Archived all results -> {zip_file}")


if __name__ == "__main__":
    main()
