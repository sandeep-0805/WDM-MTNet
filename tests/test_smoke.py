"""Smoke tests verifying WDM-MTNet variants, Haar DWT invertibility, partial-label masking, and ONNX export."""

from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import ModelConfig
from dataset import find_cross_split_duplicates, load_pranet_benchmark_splits
from losses import MultiTaskLoss
from model import build_model, count_parameters
from novel_modules import HaarDWT2d, HaarIDWT2d
from preprocessing import decode_bkai_neopolyp_mask
from inference import export_onnx


def test_haar_dwt_exact_reconstruction() -> None:
    dwt = HaarDWT2d(channels=16)
    idwt = HaarIDWT2d(channels=16)
    for hw in [(88, 88), (44, 44), (21, 23)]:
        x = torch.randn(2, 16, *hw)
        ll, lh, hl, hh = dwt(x)
        rec = idwt(ll, lh, hl, hh, target_hw=hw)
        err = (x - rec).abs().max().item()
        assert err < 1e-5, f"Haar DWT reconstruction error too high for {hw}: {err}"


def test_variants_forward_backward_and_partial_masking() -> None:
    lite_cfg = ModelConfig.lite()
    lite_cfg.pretrained_backbone = False
    for cfg in [
        ModelConfig(pretrained_backbone=False),
        lite_cfg,
        ModelConfig(backbone="resnet34", pretrained_backbone=False),
    ]:
        model = build_model(cfg)
        criterion = MultiTaskLoss(use_uncertainty_weighting=True)

        x = torch.randn(2, 3, 352, 352)
        gt_mask = (torch.rand(2, 1, 352, 352) > 0.5).float()
        m_seg = torch.tensor([1.0, 1.0])
        cls_label = torch.tensor([1, -1], dtype=torch.long)  # Sample 1 unlabeled
        m_cls = torch.tensor([1.0, 0.0])

        out = model(x, m_cls=m_cls, gt_mask=gt_mask, gt_mix_alpha=0.25)
        assert out["seg_logits"].shape == (2, 1, 352, 352)
        assert out["cls_logits"].shape == (2, 2)
        assert out["edge_logits"].shape == (2, 1, 352, 352)

        losses = criterion(out, gt_mask, m_seg, cls_label, m_cls)
        assert torch.isfinite(losses["total"]), "Total loss became non-finite!"
        losses["total"].backward()

        stats = count_parameters(model)
        print(f"PASS {cfg.backbone}: {stats['total']/1e6:.2f}M params")


def test_all_seg_only_batch_no_nan() -> None:
    cfg = ModelConfig(backbone="resnet34", pretrained_backbone=False)
    model = build_model(cfg)
    criterion = MultiTaskLoss(use_uncertainty_weighting=True)

    x = torch.randn(2, 3, 256, 256)
    gt_mask = (torch.rand(2, 1, 256, 256) > 0.5).float()
    m_seg = torch.tensor([1.0, 1.0])
    cls_label = torch.tensor([-1, -1], dtype=torch.long)
    m_cls = torch.tensor([0.0, 0.0])

    out = model(x, m_cls=m_cls)
    losses = criterion(out, gt_mask, m_seg, cls_label, m_cls)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_bkai_color_mask_decoder() -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[4:12, 4:12, 0] = 220  # Red -> neoplastic (1)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "mask.png"
        Image.fromarray(arr).save(p)
        mask, lbl = decode_bkai_neopolyp_mask(str(p))
        assert lbl == 1 and mask.sum() == 64


def test_onnx_export() -> None:
    cfg = ModelConfig(backbone="resnet34", pretrained_backbone=False)
    model = build_model(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "wdm_mtnet.onnx"
        export_onnx(model, onnx_path, image_size=(352, 352))
        assert onnx_path.exists() and onnx_path.stat().st_size > 1000


def test_pranet_splits_and_duplicate_check() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for sub in ["TrainDataset/image", "TrainDataset/mask", "TestDataset/CVC-ColonDB/images", "TestDataset/CVC-ColonDB/masks"]:
            (root / sub).mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        msk = Image.new("L", (32, 32), color=255)
        for i in range(10):
            img.save(root / f"TrainDataset/image/{i}.png")
            msk.save(root / f"TrainDataset/mask/{i}.png")
        img.save(root / "TestDataset/CVC-ColonDB/images/dup.png")
        msk.save(root / "TestDataset/CVC-ColonDB/masks/dup.png")

        splits = load_pranet_benchmark_splits(root, val_ratio=0.2)
        assert len(splits["train"]) > 0 and len(splits["val"]) > 0
        dups = find_cross_split_duplicates(
            splits["train"] + splits["val"], splits["test_sets"]["CVC-ColonDB"]
        )
        assert len(dups) == 1

    # Also verify subfoldered TrainDataset/{Kvasir-SEG, CVC-ClinicDB}
    with tempfile.TemporaryDirectory() as tmp2:
        root2 = Path(tmp2)
        for sub in ["TrainDataset/Kvasir-SEG/images", "TrainDataset/Kvasir-SEG/masks", "TrainDataset/CVC-ClinicDB/images", "TrainDataset/CVC-ClinicDB/masks"]:
            (root2 / sub).mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        msk = Image.new("L", (32, 32), color=255)
        for i in range(5):
            img.save(root2 / f"TrainDataset/Kvasir-SEG/images/{i}.png")
            msk.save(root2 / f"TrainDataset/Kvasir-SEG/masks/{i}.png")
            img.save(root2 / f"TrainDataset/CVC-ClinicDB/images/{i}.png")
            msk.save(root2 / f"TrainDataset/CVC-ClinicDB/masks/{i}.png")
        splits2 = load_pranet_benchmark_splits(root2, val_ratio=0.2)
        assert len(splits2["train"]) + len(splits2["val"]) == 10


if __name__ == "__main__":
    test_haar_dwt_exact_reconstruction()
    test_variants_forward_backward_and_partial_masking()
    test_all_seg_only_batch_no_nan()
    test_bkai_color_mask_decoder()
    test_onnx_export()
    test_pranet_splits_and_duplicate_check()
    print("ALL SMOKE TESTS PASSED")
