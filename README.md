# WDM-MTNet: Wavelet-Decoupled Multi-Task Network for Colorectal Polyp Segmentation and Classification

[![CI](https://github.com/sandeep-0805/WDM-MTNet/actions/workflows/ci.yml/badge.svg)](https://github.com/sandeep-0805/WDM-MTNet/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

Official modular PyTorch implementation of **WDM-MTNet** (and edge variant **WDM-MTNet-Lite**), a single-pass multi-task deep learning architecture for **colorectal polyp segmentation** and **histopathological neoplasm classification** (Non-Neoplastic vs. Neoplastic) designed for cross-dataset generalization and TensorRT deployment on **NVIDIA Jetson Orin Nano**.

---

## Architecture Overview

`WDM-MTNet` addresses four core bottlenecks in colorectal polyp analysis:
1. **Small-Polyp Spatial Preservation (`HighResStem`)**: A dedicated $H/2$ spatial stem fused at the final decoding stage prevents sub-$1\%$ polyps from vanishing in stride-4 stems.
2. **Wavelet Frequency–Spatial Decoupling (`HFDR`)**: Exact orthonormal 2D Haar DWT/IDWT implemented purely via grouped strided convolutions separates low-frequency structural context ($LL$) from directional high-frequency edge/vascular cues ($LH, HL, HH$) while preserving exact spatial coordinates and full ONNX/TensorRT compatibility.
3. **Linear-Complexity Global Context (`ASGCB`)**: Axial-separable strip pooling + $7\times 7$ depthwise context at the $H/32$ bottleneck captures global lumen structure without quadratic attention overhead.
4. **Mask-Disentangled Bidirectional Exchange (`MDBE`)**:
   - **Segmentation $\to$ Classification**: Differentiable morphological pooling extracts disentangled polyp interior ($M_{\text{int}}$), boundary rim ($M_{\text{bnd}}$), and global context descriptors for neoplasm grading.
   - **Classification $\to$ Segmentation**: Learnable class prototypes refine decoder features via pixel-to-prototype cosine similarity and FiLM modulation, with explicit task-mask gating (`m_cls = 0`) so segmentation-only datasets can be trained jointly without label leakage.

Two model presets are provided in [`config.py`](config.py):
- **`wdm_mtnet`** (Main): `ConvNeXt-Tiny` backbone, decoder channels `(64, 128, 192, 256)`, stem `32`, embedding `64`.
- **`wdm_mtnet_lite`** (Edge / Jetson Orin Nano): `EfficientNet-B2` backbone, decoder channels `(48, 96, 144, 192)`, stem `24`, embedding `48`.

---

## Repository Structure

```text
├── config.py                  # Data, model, and training dataclasses (Main & Lite presets)
├── preprocessing.py           # Image/mask I/O, BKAI RGB mask decoder, boundary extraction
├── augmentation.py            # Synchronized geometric & endoscopy photometric transforms
├── dataset.py                 # Mixed paired/partial-label loader, PraNet & BKAI discovery, SHA-256 dup check
├── encoder.py                 # HighResStem (H/2) + ConvNeXt-Tiny / EfficientNet-B2 / ResNet-34
├── novel_modules.py           # HaarDWT2d, HaarIDWT2d, HFDR, ASGCB
├── segmentation_decoder.py    # Top-down deep-supervised decoder, FinalSegHead, EdgeAuxHead
├── classification_head.py     # MDBE: MaskDisentangledClassifier + PrototypeSpatialRefiner
├── model.py                   # Full WDM_MTNet assembly & parameter counting
├── losses.py                  # Weighted structure loss, edge Dice/BCE, masked Focal-CE, uncertainty weighting
├── train.py                   # AMP training, differential LR, cosine warmup, early stopping
├── validate.py                # Dice, IoU, Boundary IoU/F1, S-meas, E-meas, HD95, ROC-AUC, PR-AUC, Macro-F1
├── evaluate.py                # Per-dataset evaluation with 95% bootstrap CIs & small-polyp stratification
├── inference.py               # Single-image inference, FPS benchmarking, and ONNX export
├── kaggle_run.py              # End-to-end Kaggle runner (smoke test -> train -> OOD eval -> ONNX -> zip)
├── tests/test_smoke.py        # Unit & smoke tests (DWT invertibility, partial-label masking, ONNX export)
├── results/                   # Logged evaluation JSON and training history from Kaggle runs
└── assets/samples/            # Qualitative [Input | GT | Pred | Boundary Overlay] panels (1 per dataset)
```

---

## Experimental Results (`WDM-MTNet`, Seed 42, 352×352)

Trained jointly on **PraNet `TrainDataset`** (900 Kvasir-SEG + 550 CVC-ClinicDB, with a 10% internal validation split carved out so test sets remain strictly unseen during model selection) and **BKAI-IGH NeoPolyp** (Fold 0 of 5-fold CV). Best checkpoint selected at epoch 57 (early stopped at epoch 77); full raw metrics are stored in [`results/wdm_mtnet_eval_results.json`](results/wdm_mtnet_eval_results.json).

| Dataset | Protocol | N | mDice | mIoU | S-measure | E-measure | HD95 (px) | Cls ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CVC-ClinicDB** | Seen Test | 62 | 0.9374 | 0.8870 | 0.9511 | 0.9851 | 10.23 | — |
| **Kvasir** | Seen Test | 100 | 0.9111 | 0.8577 | 0.9203 | 0.9511 | 27.61 | — |
| **CVC-300** | **Unseen OOD** | 60 | 0.9121 | 0.8498 | 0.9442 | 0.9775 | 11.89 | — |
| **ETIS-LaribPolypDB** | **Unseen OOD** | 196 | 0.8242 | 0.7557 | 0.9075 | 0.9223 | 47.68 | — |
| **CVC-ColonDB** | **Unseen OOD** | 380 | 0.7451 | 0.6757 | 0.8461 | 0.8525 | 80.08 | — |
| **BKAI-IGH (Fold 0)** | Joint Val Fold | 200 | 0.9351 | 0.8951 | 0.9564 | 0.9777 | 12.62 | **0.9466** |

- **BKAI-IGH Classification Breakdown (Fold 0, N=200):** Accuracy `89.50%`, Precision `91.95%`, Recall `93.84%`, Specificity `77.78%`, Macro-F1 `0.8644`, ROC-AUC `0.9466`, PR-AUC `0.9792` (`TP=137, TN=42, FP=12, FN=9`).
- **Small-Polyp Stratification (`<1%` mask area):** `ETIS-LaribPolypDB` (`N=62`): `0.7348 mDice` | `BKAI-IGH` (`N=16`): `0.8230 mDice` | `CVC-ColonDB` (`N=45`): `0.4497 mDice`.

---

## Qualitative Samples (`Input | Ground Truth | Prediction | Boundary Overlay`)

> In the rightmost overlay panel, **green** indicates ground-truth pixels, **red** indicates predicted pixels, and **yellow** indicates overlap.

| Dataset | Qualitative Panel |
| :--- | :--- |
| **Kvasir** (Seen) | ![Kvasir sample](assets/samples/Kvasir_sample.png) |
| **CVC-ClinicDB** (Seen) | ![CVC-ClinicDB sample](assets/samples/CVC-ClinicDB_sample.png) |
| **CVC-300** (Unseen OOD) | ![CVC-300 sample](assets/samples/CVC-300_sample.png) |
| **ETIS-LaribPolypDB** (Unseen OOD, small/flat) | ![ETIS sample](assets/samples/ETIS-LaribPolypDB_sample.png) |
| **CVC-ColonDB** (Unseen OOD, low contrast) | ![CVC-ColonDB sample](assets/samples/CVC-ColonDB_sample.png) |
| **BKAI-IGH NeoPolyp** (Joint Seg + Cls) | ![BKAI-IGH sample](assets/samples/BKAI-IGH_val_fold_sample.png) |

---

## Quick Start

### 1. Installation & Verification
```bash
git clone https://github.com/sandeep-0805/WDM-MTNet.git
cd WDM-MTNet
pip install -r requirements.txt
python tests/test_smoke.py
```

### 2. Datasets Setup
Datasets are **not** distributed in this repository. Download the public benchmarks and place them under `data/`:
- **PraNet Segmentation Benchmarks (`Kvasir-SEG`, `CVC-ClinicDB`, `CVC-ColonDB`, `ETIS-LaribPolypDB`, `CVC-300`)**: [DengPingFan/PraNet](https://github.com/DengPingFan/PraNet) / [Simula Kvasir-SEG (`CC BY 4.0`)](https://datasets.simula.no/kvasir-seg/) $\to$ `data/pranet/{TrainDataset, TestDataset}`
- **BKAI-IGH NeoPolyp (Joint Seg + Neoplasm Labels)**: [Kaggle Competition](https://www.kaggle.com/competitions/bkai-igh-neopolyp) $\to$ `data/BKAI-IGH-NeoPolyp/{train, train_gt}`

### 3. Training & Evaluation
```bash
# Joint Multi-Task Training (PraNet + BKAI-IGH)
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --variant wdm_mtnet --epochs 100 --batch-size 16

# Independent 5-Dataset PraNet Evaluation
python evaluate.py --checkpoint outputs/wdm_mtnet/best_model.pt --pranet-dir data/pranet --out-json outputs/eval_5sets.json

# Benchmark & Export ONNX for NVIDIA Jetson Orin Nano
python inference.py --checkpoint outputs/wdm_mtnet/best_model.pt --benchmark --export-onnx outputs/wdm_mtnet.onnx
```

### 4. Ablation Flags
```bash
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --no-hfdr       # Disable Haar HFDR
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --no-asgcb      # Disable ASGCB bottleneck
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --no-cls2seg    # Disable Cls -> Seg prototype feedback
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --fixed-loss    # Fixed weights instead of uncertainty weighting
```

---

## Dataset Attributions & License
Code in this repository is released under the [MIT License](LICENSE). Qualitative sample panels in `assets/samples/` originate from public academic colonoscopy benchmarks (**Kvasir-SEG** [Jha et al., *MMM 2020*, `CC BY 4.0`], **CVC-ClinicDB** [Bernal et al., *CMIG 2015*], **CVC-ColonDB** [Tajbakhsh et al., *IEEE TMI 2016*], **ETIS-LaribPolypDB** [Silva et al., *IJCARS 2014*], **CVC-300 / EndoScene** [Vázquez et al., *JHE 2017*], and **BKAI-IGH NeoPolyp** [Lan et al., 2021]) and are included solely for research illustration.
