"""Unified multi-dataset loader supporting paired seg+cls and partial seg-only cohorts."""

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import (
    decode_bkai_neopolyp_mask,
    load_binary_mask,
    load_rgb_image,
    mask_to_tensor,
    normalize_image_tensor,
)


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class PolypSample:
    """Metadata record for a single endoscopy frame."""

    image_path: str
    mask_path: Optional[str]
    cls_label: int  # 0: non-neoplastic, 1: neoplastic, -1: unlabeled
    dataset_name: str
    patient_id: str
    modality: str = "WLI"
    mask_format: str = "binary"  # "binary" or "bkai_rgb"


def load_manifest_csv(csv_path: Path) -> List[PolypSample]:
    """
    Load dataset manifest CSV with columns:
      image_path, mask_path, cls_label, dataset_name, patient_id, modality, mask_format
    """
    samples: List[PolypSample] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mask_val = row.get("mask_path", "").strip()
            samples.append(
                PolypSample(
                    image_path=row["image_path"].strip(),
                    mask_path=mask_val if mask_val else None,
                    cls_label=int(row.get("cls_label", -1)),
                    dataset_name=row.get("dataset_name", "unknown").strip(),
                    patient_id=row.get("patient_id", Path(row["image_path"]).stem).strip(),
                    modality=row.get("modality", "WLI").strip(),
                    mask_format=row.get("mask_format", "binary").strip(),
                )
            )
    return samples


def _resolve_subdir(root_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    """Return the first existing subdirectory among candidate names."""
    for name in candidates:
        p = root_dir / name
        if p.exists() and p.is_dir():
            return p
    return None


def discover_image_mask_pairs(
    root_dir: Path,
    dataset_name: str,
    image_subdir: Optional[str] = None,
    mask_subdir: Optional[str] = None,
    mask_format: str = "binary",
    default_cls_label: int = -1,
    modality: str = "WLI",
) -> List[PolypSample]:
    """
    Auto-discover matching image/mask pairs from standard folder layouts.
    Supports both ('images'/'masks') and PraNet-style ('image'/'mask') folders,
    matching files by stem (ignoring .jpg vs .png extension differences).
    """
    img_dir = (
        root_dir / image_subdir
        if image_subdir is not None
        else _resolve_subdir(root_dir, ("images", "image", "Original", "img"))
    )
    if img_dir is None or not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found under {root_dir}")

    msk_dir = (
        root_dir / mask_subdir
        if mask_subdir is not None
        else _resolve_subdir(root_dir, ("masks", "mask", "Ground Truth", "gt"))
    )

    mask_lookup: Dict[str, Path] = {}
    if msk_dir is not None and msk_dir.exists():
        for p in msk_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                mask_lookup[p.stem] = p

    samples: List[PolypSample] = []
    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        msk_path = mask_lookup.get(img_path.stem)
        samples.append(
            PolypSample(
                image_path=str(img_path),
                mask_path=str(msk_path) if msk_path is not None else None,
                cls_label=default_cls_label,
                dataset_name=dataset_name,
                patient_id=f"{dataset_name}_{img_path.stem}",
                modality=modality,
                mask_format=mask_format,
            )
        )
    return samples


def compute_file_sha256(path: str) -> str:
    """Compute SHA-256 hex digest of an image file to detect exact duplicates."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_cross_split_duplicates(
    train_samples: Sequence[PolypSample],
    test_samples: Sequence[PolypSample],
) -> List[Tuple[str, str]]:
    """Return (train_path, test_path) pairs that share identical file bytes."""
    train_hashes = {compute_file_sha256(s.image_path): s.image_path for s in train_samples}
    overlaps: List[Tuple[str, str]] = []
    for s in test_samples:
        digest = compute_file_sha256(s.image_path)
        if digest in train_hashes:
            overlaps.append((train_hashes[digest], s.image_path))
    return overlaps


def _unwrap_nested_dir(path: Path, expected_name: str) -> Path:
    """Unwrap optional nested subfolder (e.g., TrainDataset/TrainDataset) created by zip tools."""
    nested = path / expected_name
    if nested.exists() and nested.is_dir():
        return nested
    return path


def _discover_flat_or_grouped(root: Path, default_name: str) -> List[PolypSample]:
    """Discover pairs either directly under `root` or inside dataset subdirectories."""
    if _resolve_subdir(root, ("images", "image", "Original", "img")) is not None:
        return discover_image_mask_pairs(root, dataset_name=default_name)

    collected: List[PolypSample] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if _resolve_subdir(sub, ("images", "image", "Original", "img")) is not None:
            collected.extend(discover_image_mask_pairs(sub, dataset_name=sub.name))
    if not collected:
        raise FileNotFoundError(f"No image/mask folders found under {root}")
    return collected


def load_pranet_benchmark_splits(
    pranet_root: Optional[Path] = None,
    val_ratio: float = 0.1,
    seed: int = 42,
    train_dir: Optional[Path] = None,
    test_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """
    Load the standard PraNet 5-dataset segmentation protocol from either a combined
    `pranet_root` (`TrainDataset` + `TestDataset`) or separate `train_dir`/`test_dir`.
    Supports both flat `TrainDataset/{image,mask}` and subfoldered `TrainDataset/{Kvasir*,CVC-ClinicDB*}`.
    Carves a leakage-free internal validation split from `TrainDataset` so
    `TestDataset` is NEVER used for hyperparameter tuning or checkpoint selection.
    """
    if pranet_root is not None:
        pranet_root = _unwrap_nested_dir(pranet_root, pranet_root.name)
        pranet_root = _unwrap_nested_dir(pranet_root, "pranet")

    resolved_train = train_dir if train_dir is not None else (
        pranet_root / "TrainDataset" if pranet_root is not None else None
    )
    resolved_test = test_dir if test_dir is not None else (
        pranet_root / "TestDataset" if pranet_root is not None else None
    )

    train_split: List[PolypSample] = []
    val_split: List[PolypSample] = []
    if resolved_train is not None:
        resolved_train = _unwrap_nested_dir(resolved_train, "TrainDataset")
        if not resolved_train.exists():
            raise FileNotFoundError(f"Expected TrainDataset directory at {resolved_train}")
        pool = _discover_flat_or_grouped(resolved_train, default_name="PraNet_Train")
        num_folds = max(2, int(round(1.0 / max(0.05, min(0.5, val_ratio)))))
        train_split, val_split = create_patient_grouped_folds(pool, num_folds=num_folds, seed=seed)[0]

    test_sets: Dict[str, List[PolypSample]] = {}
    if resolved_test is not None:
        resolved_test = _unwrap_nested_dir(resolved_test, "TestDataset")
        if resolved_test.exists():
            for sub in sorted(p for p in resolved_test.iterdir() if p.is_dir()):
                if _resolve_subdir(sub, ("images", "image", "Original", "img")) is not None:
                    test_sets[sub.name] = discover_image_mask_pairs(sub, dataset_name=sub.name)

    return {"train": train_split, "val": val_split, "test_sets": test_sets}


def discover_bkai_neopolyp(bkai_root: Path) -> List[PolypSample]:
    """
    Auto-discover BKAI-IGH NeoPolyp training pairs supporting both direct Kaggle
    layout (`train/`, `train_gt/`) and nested zip layout (`train/train/`, `train_gt/train_gt/`).
    """
    img_dir = _unwrap_nested_dir(bkai_root / "train", "train")
    msk_dir = _unwrap_nested_dir(bkai_root / "train_gt", "train_gt")
    if not img_dir.exists() or not msk_dir.exists():
        raise FileNotFoundError(
            f"Expected BKAI-IGH 'train' and 'train_gt' directories under {bkai_root}"
        )
    rel_img = str(img_dir.relative_to(bkai_root))
    rel_msk = str(msk_dir.relative_to(bkai_root))
    return discover_image_mask_pairs(
        bkai_root,
        dataset_name="BKAI-IGH",
        image_subdir=rel_img,
        mask_subdir=rel_msk,
        mask_format="bkai_rgb",
    )


def create_patient_grouped_folds(
    samples: Sequence[PolypSample],
    num_folds: int = 5,
    seed: int = 42,
) -> List[Tuple[List[PolypSample], List[PolypSample]]]:
    """
    Split samples into K folds grouped strictly by `patient_id` to eliminate
    video-frame and patient-level leakage across train/val/test partitions.
    """
    if num_folds < 2:
        raise ValueError("num_folds must be >= 2.")

    groups: Dict[str, List[PolypSample]] = {}
    for sample in samples:
        groups.setdefault(sample.patient_id, []).append(sample)

    group_keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    folds_keys: List[List[str]] = [[] for _ in range(num_folds)]
    for idx, key in enumerate(group_keys):
        folds_keys[idx % num_folds].append(key)

    folds: List[Tuple[List[PolypSample], List[PolypSample]]] = []
    for fold_idx in range(num_folds):
        val_keys = set(folds_keys[fold_idx])
        train_split, val_split = [], []
        for key, items in groups.items():
            if key in val_keys:
                val_split.extend(items)
            else:
                train_split.extend(items)
        folds.append((train_split, val_split))
    return folds


class PolypMultiTaskDataset(Dataset):
    """
    PyTorch Dataset yielding synchronized images, masks, and partial-task indicators.

    Returned dictionary keys:
      - image: FloatTensor (3, H, W)
      - mask: FloatTensor (1, H, W)
      - m_seg: FloatTensor () in {0.0, 1.0}
      - cls_label: LongTensor () in {0, 1, -1}
      - m_cls: FloatTensor () in {0.0, 1.0}
      - dataset_name: str
      - image_path: str
    """

    def __init__(
        self,
        samples: Sequence[PolypSample],
        transform: Optional[Callable[[np.ndarray, Optional[np.ndarray]], Tuple[np.ndarray, Optional[np.ndarray]]]] = None,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.samples = list(samples)
        self.transform = transform
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        record = self.samples[idx]
        image = load_rgb_image(record.image_path)

        cls_label = record.cls_label
        if record.mask_path is not None:
            if record.mask_format == "bkai_rgb":
                mask, derived_cls = decode_bkai_neopolyp_mask(record.mask_path)
                if cls_label == -1:
                    cls_label = derived_cls
            else:
                mask = load_binary_mask(record.mask_path)
            m_seg = 1.0
        else:
            mask = None
            m_seg = 0.0

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        img_tensor = normalize_image_tensor(image, mean=self.mean, std=self.std)
        if mask is not None:
            mask_tensor = mask_to_tensor(mask)
        else:
            _, h, w = img_tensor.shape
            mask_tensor = torch.zeros((1, h, w), dtype=torch.float32)

        m_cls = 1.0 if cls_label in (0, 1) else 0.0

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "m_seg": torch.tensor(m_seg, dtype=torch.float32),
            "cls_label": torch.tensor(cls_label, dtype=torch.long),
            "m_cls": torch.tensor(m_cls, dtype=torch.float32),
            "dataset_name": record.dataset_name,
            "image_path": record.image_path,
        }
