"""Reproducible multi-task training script with AMP, cosine LR, and checkpointing."""

import argparse
import json
import math
from pathlib import Path
import random
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from augmentation import PolypEvalTransform, PolypTrainTransform
from config import ExperimentConfig, ModelConfig
from dataset import (
    PolypMultiTaskDataset,
    PolypSample,
    create_patient_grouped_folds,
    discover_bkai_neopolyp,
    find_cross_split_duplicates,
    load_manifest_csv,
    load_pranet_benchmark_splits,
)
from losses import MultiTaskLoss
from model import build_model, count_parameters
from validate import validate_epoch


def seed_everything(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    cfg: ExperimentConfig,
) -> tuple:
    """Configure differential LR (lower on pretrained backbone) and cosine warmup schedule."""
    backbone_params = list(model.encoder.stages.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    loss_params = [p for p in criterion.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg.train.learning_rate * cfg.train.backbone_lr_mult},
            {"params": head_params + loss_params, "lr": cfg.train.learning_rate},
        ],
        weight_decay=cfg.train.weight_decay,
    )

    total_epochs = max(1, cfg.train.epochs)
    warmup = max(1, cfg.train.warmup_epochs)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, total_epochs - warmup))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    cfg: ExperimentConfig,
) -> Dict[str, float]:
    """Execute one training epoch with partial-label masking and gradient clipping."""
    model.train()
    amp_enabled = cfg.train.use_amp and device.type == "cuda"
    gt_mix_alpha = max(0.0, 1.0 - float(epoch) / float(max(1, cfg.train.mask_warmup_epochs))) * 0.5

    running = {"total": 0.0, "seg": 0.0, "edge": 0.0, "cls": 0.0}
    steps = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        m_seg = batch["m_seg"].to(device, non_blocking=True)
        cls_label = batch["cls_label"].to(device, non_blocking=True)
        m_cls = batch["m_cls"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images, m_cls=m_cls, gt_mask=masks, gt_mix_alpha=gt_mix_alpha)
            losses = criterion(outputs, masks, m_seg, cls_label, m_cls)
            loss = losses["total"]

        scaler.scale(loss).backward()
        if cfg.train.grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()),
                max_norm=cfg.train.grad_clip_norm,
            )
        scaler.step(optimizer)
        scaler.update()

        for key in running:
            running[key] += float(losses[key].item())
        steps += 1

    return {k: v / max(1, steps) for k, v in running.items()}


def run_training(
    cfg: ExperimentConfig,
    train_samples: List[PolypSample],
    val_samples: List[PolypSample],
) -> Path:
    """Full training & validation lifecycle with early stopping and logging."""
    seed_everything(cfg.data.seed)
    out_dir = cfg.train.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = PolypMultiTaskDataset(
        train_samples,
        transform=PolypTrainTransform(image_size=cfg.data.image_size),
        mean=cfg.data.mean,
        std=cfg.data.std,
    )
    val_ds = PolypMultiTaskDataset(
        val_samples,
        transform=PolypEvalTransform(image_size=cfg.data.image_size),
        mean=cfg.data.mean,
        std=cfg.data.std,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and device.type == "cuda",
    )

    model = build_model(cfg.model).to(device)
    param_stats = count_parameters(model)
    print(f"[{cfg.model.variant}] Params: {param_stats['total'] / 1e6:.2f}M (device={device})")

    criterion = MultiTaskLoss(
        use_uncertainty_weighting=cfg.model.use_uncertainty_weighting,
        seg_weight=cfg.train.seg_loss_weight,
        cls_weight=cfg.train.cls_loss_weight,
        edge_weight=cfg.train.edge_loss_weight,
        focal_gamma=cfg.train.focal_gamma,
        class_weights=cfg.train.cls_class_weights,
    ).to(device)

    optimizer, scheduler = build_optimizer_and_scheduler(model, criterion, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.train.use_amp and device.type == "cuda")

    best_score = -1.0
    no_improve = 0
    best_ckpt = out_dir / "best_model.pt"
    history: List[Dict[str, object]] = []

    for epoch in range(cfg.train.epochs):
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, cfg
        )
        scheduler.step()
        val_stats = validate_epoch(model, val_loader, criterion, device, use_amp=cfg.train.use_amp)

        metric_key = {
            "dice": "dice",
            "roc_auc": "cls_roc_auc",
            "composite": "composite_score",
        }.get(cfg.train.primary_metric, "composite_score")
        score = val_stats.get(metric_key, 0.0)
        if np.isnan(score):
            score = val_stats.get("dice", 0.0)

        record = {"epoch": epoch + 1, "train": train_stats, "val": val_stats}
        history.append(record)
        print(
            f"Epoch {epoch+1:03d}/{cfg.train.epochs:03d} | "
            f"loss={train_stats['total']:.4f} | "
            f"val_dice={val_stats.get('dice', 0.0):.4f} | "
            f"val_bnd_iou={val_stats.get('boundary_iou', 0.0):.4f} | "
            f"val_auc={val_stats.get('cls_roc_auc', float('nan')):.4f}"
        )

        if score > best_score:
            best_score = score
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "criterion_state": criterion.state_dict(),
                    "model_cfg": cfg.model,
                    "val_stats": val_stats,
                },
                best_ckpt,
            )
        else:
            no_improve += 1

        if (epoch + 1) % cfg.train.save_every_n_epochs == 0:
            torch.save(model.state_dict(), out_dir / "last_model.pt")

        if no_improve >= cfg.train.early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch+1} (best={best_score:.4f}).")
            break

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return best_ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WDM-MTNet on polyp datasets.")
    parser.add_argument("--train-csv", type=Path, default=None, help="Training manifest CSV path.")
    parser.add_argument("--val-csv", type=Path, default=None, help="Validation manifest CSV path.")
    parser.add_argument("--pranet-dir", type=Path, default=None, help="PraNet TrainDataset/TestDataset root.")
    parser.add_argument("--pranet-train-dir", type=Path, default=None, help="Separate TrainDataset path (e.g., Kaggle).")
    parser.add_argument("--pranet-test-dir", type=Path, default=None, help="Separate TestDataset path (e.g., Kaggle).")
    parser.add_argument("--bkai-dir", type=Path, default=None, help="Quick-start folder for BKAI-IGH.")
    parser.add_argument("--variant", choices=["wdm_mtnet", "wdm_mtnet_lite"], default="wdm_mtnet")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=0, help="Fold index when using --bkai-dir.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wdm_mtnet"))
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-hfdr", action="store_true")
    parser.add_argument("--no-asgcb", action="store_true")
    parser.add_argument("--no-seg2cls", action="store_true")
    parser.add_argument("--no-cls2seg", action="store_true")
    parser.add_argument("--fixed-loss", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg = ModelConfig.lite() if args.variant == "wdm_mtnet_lite" else ModelConfig()
    model_cfg.pretrained_backbone = not args.no_pretrained
    model_cfg.use_hfdr = not args.no_hfdr
    model_cfg.use_asgcb = not args.no_asgcb
    model_cfg.use_seg_to_cls = not args.no_seg2cls
    model_cfg.use_cls_to_seg = not args.no_cls2seg
    model_cfg.use_uncertainty_weighting = not args.fixed_loss

    cfg = ExperimentConfig(model=model_cfg)
    cfg.data.seed = args.seed
    cfg.data.image_size = (args.image_size, args.image_size)
    cfg.data.num_workers = args.num_workers
    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.learning_rate = args.lr
    cfg.train.output_dir = args.output_dir

    if args.train_csv and args.val_csv:
        train_samples = load_manifest_csv(args.train_csv)
        val_samples = load_manifest_csv(args.val_csv)
    else:
        train_samples, val_samples = [], []
        if args.pranet_dir or args.pranet_train_dir:
            pranet_splits = load_pranet_benchmark_splits(
                pranet_root=args.pranet_dir,
                val_ratio=0.1,
                seed=args.seed,
                train_dir=args.pranet_train_dir,
                test_dir=args.pranet_test_dir,
            )
            train_samples.extend(pranet_splits["train"])
            val_samples.extend(pranet_splits["val"])
            for test_name, test_list in pranet_splits["test_sets"].items():
                dups = find_cross_split_duplicates(train_samples + val_samples, test_list)
                if dups:
                    print(f"WARNING: Found {len(dups)} exact duplicate image(s) against TestDataset/{test_name}!")
        if args.bkai_dir:
            bkai_samples = discover_bkai_neopolyp(args.bkai_dir)
            folds = create_patient_grouped_folds(bkai_samples, num_folds=5, seed=args.seed)
            b_train, b_val = folds[args.fold]
            train_samples.extend(b_train)
            val_samples.extend(b_val)

        if not train_samples or not val_samples:
            raise ValueError("Provide (--train-csv and --val-csv), --pranet-dir, and/or --bkai-dir.")

    run_training(cfg, train_samples, val_samples)


if __name__ == "__main__":
    main()
