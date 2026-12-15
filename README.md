# WDM-MTNet: Wavelet-Decoupled Multi-Task Network for Colorectal Polyp Segmentation and Classification

[![CI](https://github.com/sandeep-0805/WDM-MTNet/actions/workflows/ci.yml/badge.svg)](https://github.com/sandeep-0805/WDM-MTNet/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

Modular, end-to-end PyTorch implementation of **WDM-MTNet** (and edge variant **WDM-MTNet-Lite**), a single-pass multi-task deep learning architecture for simultaneous **colorectal polyp segmentation** and **histopathological neoplasm classification** (*Non-Neoplastic* vs. *Neoplastic*).

Designed around five strict clinical and engineering priorities:
1. **Boundary & Small-Polyp Precision:** Preserves sub-$1\%$ flat and diminutive polyps via an $H/2$ high-resolution stem and spatially localized Haar wavelet refinement.
2. **Cross-Dataset & Low-Contrast Generalization:** Evaluates strictly under zero-shot out-of-distribution (OOD) protocols (`CVC-300`, `ETIS-LaribPolypDB`, `CVC-ColonDB`) with internal validation separation and SHA-256 duplicate auditing.
3. **Clinically Grounded Multi-Task Synergy:** Uses genuine histopathological ground truth (rather than synthetic visual labels) and cleanly supports mixed training across **paired** (`seg + cls`) and **partial** (`seg-only`) datasets.
4. **Hardware-Friendly Edge Deployment:** Uses 100% standard PyTorch/ONNX primitives (grouped strided convolutions, pooling, depthwise-separable convs, matrix multiplication) for seamless FP16 TensorRT compilation on **NVIDIA Jetson Orin Nano**.
5. **Reproducibility & Modularity:** Clean, self-contained codebase built from scratch with deterministic seeding, AMP training, bootstrap confidence intervals, and full ablation flags.

---

## Table of Contents
- [Architecture Overview](#architecture-overview)
- [Mathematical Formulation of Core Modules](#mathematical-formulation-of-core-modules)
- [Model Presets](#model-presets)
- [Datasets, Label Harmonization & Anti-Leakage Protocol](#datasets-label-harmonization--anti-leakage-protocol)
- [Experimental Results](#experimental-results)
- [Qualitative Samples](#qualitative-samples)
- [Installation & Verification](#installation--verification)
- [Training, Evaluation & Ablations](#training-evaluation--ablations)
- [Kaggle & Jetson Orin Nano Deployment](#kaggle--jetson-orin-nano-deployment)
- [Repository Structure](#repository-structure)
- [Dataset Attributions & License](#dataset-attributions--license)

---

## Architecture Overview

```mermaid
flowchart LR
    I["Input RGB (3 x 352 x 352)"] --> S0["HighResStem (32 x 176 x 176)"]
    I --> ENC["Shared Encoder (E1..E4)"]
    ENC -->|"E1..E3 (H/4..H/16)"| HFDR["HFDR (2D Haar DWT / IDWT)"]
    ENC -->|"E4 (256 x 11 x 11)"| ASGCB["ASGCB Bottleneck"]
    HFDR -->|"High-Freq Sub-bands"| EDGE["EdgeAuxHead -> Z_edge"]
    ASGCB --> DEC["Top-Down Decoder (D3, D2, F_dec)"]
    HFDR --> DEC
    DEC -->|"Coarse Mask M_fg"| MDBE_A["MDBE Step A: Interior/Boundary Pooling -> Cls MLP"]
    MDBE_A -->|"Logits (2 classes)"| CLS["cls_logits"]
    MDBE_A -->|"Class Prototype e_proto"| MDBE_B["MDBE Step B: Cosine + FiLM Refiner (gated by m_cls)"]
    DEC -->|"F_dec"| MDBE_B
    MDBE_B -->|"F_dec_ref"| FINAL["FinalSegHead (+ S0)"]
    S0 --> FINAL
    FINAL --> SEG["seg_logits (1 x 352 x 352)"]
```

### Stage-by-Stage Tensor Flow ($H = W = 352$)

| Stage | Module (`File`) | Output Tensor Shape | Role |
| :--- | :--- | :--- | :--- |
| **Input** | RGB Endoscopy Frame | `(B, 3, 352, 352)` | Normalized image |
| **HR Stem** | `HighResStem` (`encoder.py`) | `S0: (B, 32, 176, 176)` | Preserves fine spatial details of $<1\%$ polyps |
| **Encoder** | `MultiScaleEncoder` (`encoder.py`) | `E1:(B,64,88,88)`, `E2:(B,128,44,44)`, `E3:(B,192,22,22)`, `E4:(B,256,11,11)` | ImageNet-1K pretrained hierarchy projected to decoder widths |
| **Skip Refinement** | `HFDR` on `E1..E3` (`novel_modules.py`) | `E1_hat..E3_hat`, `hf1: (B, 192, 44, 44)` | Wavelet separation of structure ($LL$) and edges ($LH,HL,HH$) |
| **Bottleneck** | `ASGCB` on `E4` (`novel_modules.py`) | `B4: (B, 256, 11, 11)` | Linear-complexity axial strip + $7\times 7$ global context |
| **Decoder** | `SegmentationDecoder` (`segmentation_decoder.py`) | `F_dec: (B, 64, 88, 88)`, `z2, z3, z_coarse` | Top-down skip fusion with deep supervision |
| **Cross-Task** | `MaskDisentangledClassifier` + `PrototypeSpatialRefiner` (`classification_head.py`) | `cls_logits: (B, 2)`, `F_dec_ref: (B, 64, 88, 88)` | Bidirectional interior/boundary pooling & prototype spatial refinement |
| **Output Heads** | `FinalSegHead` + `EdgeAuxHead` (`segmentation_decoder.py`) | `seg_logits: (B, 1, 352, 352)`, `edge_logits: (B, 1, 352, 352)` | Full-resolution polyp mask + auxiliary boundary supervision |

---

## Mathematical Formulation of Core Modules

### 1. Haar Frequency–Spatial Decoupled Refinement (`HFDR`)
Unlike 2D DCT/FFT representations where adjacent coefficients index frequencies rather than pixels, orthonormal **2D Haar DWT** implemented via grouped $`2\times 2`$ strided convolutions (`HaarDWT2d` / `HaarIDWT2d`) preserves **exact spatial locality**:

```math
[F_{LL}, F_{LH}, F_{HL}, F_{HH}] = \mathrm{HaarDWT}_{2\times 2}(E_i)
```

- **Low-Frequency Structural Context ($`F_{LL}`$):** Refined using parallel dilated depthwise convolutions ($`d \in \{1, 2\}`$) + pointwise fusion:

```math
\tilde{F}_{LL} = F_{LL} + \mathrm{Conv}_{1\times 1}\Big(\mathrm{DWConv}_{3\times 3,\, d=1}(F_{LL}) + \mathrm{DWConv}_{3\times 3,\, d=2}(F_{LL})\Big)
```

- **High-Frequency Directional Edge/Texture ($`F_{\text{HF}} = [F_{LH}, F_{HL}, F_{HH}]`$):** Refined with orientation-matched kernels ($`\mathrm{DW}_{1\times 3}`$ on $`LH`$, $`\mathrm{DW}_{3\times 1}`$ on $`HL`$, $`\mathrm{DW}_{3\times 3}`$ on $`HH`$) and gated by a sigmoid frequency attention map $`A_{\text{hf}}`$ to suppress specular glare while preserving vascular/pit borders:

```math
H_{\text{dir}} = \mathrm{Concat}\big(\mathrm{DW}_{1\times 3}(F_{LH}),\; \mathrm{DW}_{3\times 1}(F_{HL}),\; \mathrm{DW}_{3\times 3}(F_{HH})\big)
```

```math
\tilde{F}_{\text{HF}} = F_{\text{HF}} + A_{\text{hf}} \odot \mathrm{Conv}_{1\times 1}(H_{\text{dir}})
```

- **Reconstruction:** Exact inverse Haar transform + LayerScale residual ($`\gamma_i`$ initialized to `0.1`):

```math
\hat{E}_i = E_i + \gamma_i \odot \mathrm{HaarIDWT}_{2\times 2}\big(\tilde{F}_{LL}, \tilde{F}_{LH}, \tilde{F}_{HL}, \tilde{F}_{HH}\big)
```

### 2. Axial-Separable Global Context Bottleneck (`ASGCB`)
Applied at $`E_4`$ ($`11\times 11`$ tokens), capturing full-row and full-column colon lumen context alongside a $`7\times 7`$ depthwise receptive field in $`\mathcal{O}(HW(H+W))`$ complexity:

```math
F_h = \mathrm{Conv1D}_3\big(\mathrm{AvgPool}_W(E_4)\big), \qquad F_w = \mathrm{Conv1D}_3\big(\mathrm{AvgPool}_H(E_4)\big)
```

```math
B_4 = E_4 + \mathrm{Conv}_{1\times 1}\Big(\mathrm{DWConv}_{7\times 7}(E_4) + E_4 \odot \sigma(F_h \otimes F_w)\Big)
```

### 3. Mask-Disentangled Bidirectional Exchange (`MDBE`)
- **Segmentation $\to$ Classification (`MaskDisentangledClassifier`):** From coarse foreground probability $`M_{\text{fg}} = \sigma(Z_{\text{coarse}})`$, differentiable $`3\times 3`$ morphological pooling extracts a soft **interior** mask and **boundary rim** mask:

```math
M_{\text{int}} = -\mathrm{MaxPool}_{3\times 3}(-M_{\text{fg}}), \qquad M_{\text{bnd}} = \mathrm{clamp}\big(\mathrm{MaxPool}_{3\times 3}(M_{\text{fg}}) - M_{\text{int}},\, 0,\, 1\big)
```

Normalized spatial pooling yields $`[z_{\text{int}}, z_{\text{bnd}}, z_{\text{ctx}}]`$, which an MLP maps to pathology logits $`\hat{y}_{\text{cls}}`$ and a diagnostic embedding $`e_{\text{diag}}`$.

- **Classification $\to$ Segmentation (`PrototypeSpatialRefiner`):** A learnable prototype bank $`P_{\text{proto}} \in \mathbb{R}^{2\times d}`$ forms the sample prototype representation, and pixel-to-prototype cosine similarity $`S_{\text{proto}}`$ plus channel FiLM $`(\gamma_{\text{cls}}, \beta_{\text{cls}})`$ refine $`F_{\text{dec}}`$, modulated by a **missing-label safety gate** so segmentation-only samples (`m_cls = 0`) never leak unverified gradients:

```math
e_{\text{proto}} = \sum_{k=1}^{2} p_k P_{\text{proto}}[k] + W_e e_{\text{diag}}, \qquad \eta = \sigma(w^T e_{\text{diag}}) \cdot m_{\text{cls}}
```

```math
F_{\text{dec}}^{\text{ref}} = F_{\text{dec}} + \eta \cdot \Big(\gamma_{\text{cls}} \odot F_{\text{dec}} + \beta_{\text{cls}} + \mathrm{DSConv}_{3\times 3}\big([F_{\text{dec}},\, S_{\text{proto}}]\big)\Big)
```

### 4. Multi-Task Objective (`losses.py`)
- **Segmentation + Edge Loss:** Multi-scale weighted BCE + weighted IoU across $`(Z_{\text{seg}}, Z_{\text{coarse}}, Z_2, Z_3)`$ plus BCE + soft Dice on $`Z_{\text{edge}}`$ against morphological ground-truth contours.
- **Classification Loss:** Masked Focal Cross-Entropy ($`\gamma = 2.0`$) computed strictly over samples with `m_cls == 1`.
- **Homoscedastic Uncertainty Balancing:** Learnable log-variances $`(s_{\text{seg}}, s_{\text{cls}}) \in [-4, 4]`$ balance task scales automatically (or fixed weights via `--fixed-loss`):

```math
\mathcal{L}_{\text{total}} = \frac{1}{2}e^{-s_{\text{seg}}}\mathcal{L}_{\text{seg}} + \frac{1}{2}s_{\text{seg}} + \mathbb{1}_{\text{cls}}\Big(\frac{1}{2}e^{-s_{\text{cls}}}\mathcal{L}_{\text{cls}} + \frac{1}{2}s_{\text{cls}}\Big)
```

---

## Model Presets

| Preset Flag | Backbone | Stem Channels | Decoder Channels | Cls Embed Dim | Target Use Case |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `--variant wdm_mtnet` | `convnext_tiny` | `32` | `(64, 128, 192, 256)` | `64` | Maximum accuracy & OOD generalization |
| `--variant wdm_mtnet_lite` | `efficientnet_b2` | `24` | `(48, 96, 144, 192)` | `48` | Edge / **NVIDIA Jetson Orin Nano** deployment |

*(Also supports `--backbone resnet34` via `ModelConfig` for architectural comparisons.)*

---

## Datasets, Label Harmonization & Anti-Leakage Protocol

1. **Segmentation-Only Cohorts (`m_cls = 0`, `cls_label = -1`):**
   - **PraNet `TrainDataset` (1,450 images):** 900 `Kvasir-SEG` + 550 `CVC-ClinicDB`. A **10% internal validation split (`145` images)** is carved out via `create_patient_grouped_folds()` so **none of the test sets are ever touched during model selection or early stopping**.
   - **PraNet `TestDataset`:** Independent evaluation on **Kvasir** (100, seen), **CVC-ClinicDB** (62, seen), **CVC-300** (60, unseen OOD), **ETIS-LaribPolypDB** (196, unseen OOD), and **CVC-ColonDB** (380, unseen OOD).
   - **Automatic Integrity Check:** `find_cross_split_duplicates()` hashes every file with SHA-256 before training to verify zero byte-identical leakage across splits.
2. **Paired Segmentation + Pathology Cohort (`m_cls = 1`):**
   - **BKAI-IGH NeoPolyp (1,000 labeled images):** `decode_bkai_neopolyp_mask()` parses BKAI's RGB masks into binary polyp masks (`Green | Red > 0`) and histopathological labels (**`0` = Non-Neoplastic [Green]**, **`1` = Neoplastic [Red]**), split via 5-fold cross-validation (`800` train / `200` val per fold).

---

## Experimental Results

Observed results for **`WDM-MTNet`** (`convnext_tiny`, `352x352`, `batch_size=16`, `lr=1e-4`, `seed=42`, Fold 0). Training converged to best validation composite score (`0.9391`) at **epoch 57**, triggering early stopping at **epoch 77**. Full 1,000-resample bootstrap confidence intervals and epoch histories are archived in [`results/wdm_mtnet_eval_results.json`](results/wdm_mtnet_eval_results.json) and [`results/wdm_mtnet_history.json`](results/wdm_mtnet_history.json).

### Segmentation Performance Across All 6 Cohorts (Mean & 95% Bootstrap CI)

| Dataset | Protocol | N | mDice [95% CI] | mIoU [95% CI] | S-measure | E-measure | HD95 (px) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CVC-ClinicDB** | Seen Test | 62 | `0.9374` `[0.9213, 0.9509]` | `0.8870` `[0.8616, 0.9083]` | `0.9511` | `0.9851` | `10.23` |
| **Kvasir** | Seen Test | 100 | `0.9111` `[0.8833, 0.9349]` | `0.8577` `[0.8213, 0.8889]` | `0.9203` | `0.9511` | `27.61` |
| **CVC-300** | **Unseen OOD** | 60 | `0.9121` `[0.8849, 0.9343]` | `0.8498` `[0.8146, 0.8807]` | `0.9442` | `0.9775` | `11.89` |
| **ETIS-LaribPolypDB** | **Unseen OOD** | 196 | `0.8242` `[0.7850, 0.8562]` | `0.7557` `[0.7171, 0.7899]` | `0.9075` | `0.9223` | `47.68` |
| **CVC-ColonDB** | **Unseen OOD** | 380 | `0.7451` `[0.7109, 0.7756]` | `0.6757` `[0.6427, 0.7067]` | `0.8461` | `0.8525` | `80.08` |
| **BKAI-IGH (Fold 0)** | Joint Val Fold | 200 | `0.9351` `[0.9179, 0.9505]` | `0.8951` `[0.8739, 0.9146]` | `0.9564` | `0.9777` | `12.62` |

### Small-Polyp Stratification (Polyp Area $< 1\%$ of Frame)

| Dataset | Small Polyps (`N`) | Small-Polyp mDice | Small-Polyp mIoU |
| :--- | :---: | :---: | :---: |
| **BKAI-IGH (Fold 0)** | 16 | `0.8230` | `0.7435` |
| **ETIS-LaribPolypDB (OOD)** | 62 | `0.7348` | `0.6518` |
| **CVC-ColonDB (OOD)** | 45 | `0.4497` | `0.3874` |

### Joint Neoplasm Classification Performance (`BKAI-IGH` Fold 0, `N = 200`)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **ROC-AUC** | **`0.9466`** | Neoplastic vs. Non-Neoplastic discrimination |
| **PR-AUC** | **`0.9792`** | Precision–Recall area under curve |
| **Accuracy** | `89.50%` | `179 / 200` correctly classified |
| **Macro-F1** | `0.8644` | Balanced across both classes |
| **Sensitivity (Recall)** | `93.84%` | `TP = 137`, `FN = 9` |
| **Specificity** | `77.78%` | `TN = 42`, `FP = 12` |
| **Precision** | `91.95%` | Positive predictive value for neoplastic lesions |

> **Scientific Note:** `CVC-ColonDB` (`0.7451 mDice`, `HD95 = 80.08 px`) exhibits higher variance on low-contrast frames and distant fold artifacts, and `BKAI-IGH` Fold 0 metrics are reported on the validation fold; full 5-fold cross-validation, `--no-cls2seg` negative-transfer ablations, and `WDM-MTNet-Lite` edge benchmarks are the next planned experiments.

---

## Qualitative Samples

Each panel displays **[Input RGB Image | Ground-Truth Mask | Predicted Mask | Boundary Overlay]** (Green = Ground Truth, Red = Prediction, Yellow = Overlap):

| Dataset | Qualitative Panel |
| :--- | :--- |
| **Kvasir** (Seen Test) | ![Kvasir sample](assets/samples/Kvasir_sample.png) |
| **CVC-ClinicDB** (Seen Test) | ![CVC-ClinicDB sample](assets/samples/CVC-ClinicDB_sample.png) |
| **CVC-300** (Unseen OOD) | ![CVC-300 sample](assets/samples/CVC-300_sample.png) |
| **ETIS-LaribPolypDB** (Unseen OOD, diminutive/flat polyp) | ![ETIS sample](assets/samples/ETIS-LaribPolypDB_sample.png) |
| **CVC-ColonDB** (Unseen OOD, low-contrast polyp) | ![CVC-ColonDB sample](assets/samples/CVC-ColonDB_sample.png) |
| **BKAI-IGH NeoPolyp** (Joint Seg + Neoplasm Cls) | ![BKAI-IGH sample](assets/samples/BKAI-IGH_val_fold_sample.png) |

---

## Installation & Verification

```bash
git clone https://github.com/sandeep-0805/WDM-MTNet.git
cd WDM-MTNet
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tests/test_smoke.py
```

[`tests/test_smoke.py`](tests/test_smoke.py) verifies:
- Exact orthonormal `HaarDWT2d` / `HaarIDWT2d` reconstruction across even and odd feature dimensions.
- Forward/backward passes and finite loss gradients for `wdm_mtnet` (`ConvNeXt-Tiny`), `wdm_mtnet_lite` (`EfficientNet-B2`), and `resnet34`.
- Partial-label masking (`m_cls = 0` batches without NaNs).
- BKAI-IGH RGB mask decoding and static-shape ONNX export.

---

## Training, Evaluation & Ablations

### 1. Prepare Public Datasets
Download and extract datasets into `data/` (not tracked by Git):
- **PraNet Benchmarks** (`Kvasir-SEG`, `CVC-ClinicDB`, `CVC-ColonDB`, `ETIS-LaribPolypDB`, `CVC-300`): [DengPingFan/PraNet](https://github.com/DengPingFan/PraNet) / [Simula Kvasir-SEG (`CC BY 4.0`)](https://datasets.simula.no/kvasir-seg/) $\to$ `data/pranet/{TrainDataset, TestDataset}`
- **BKAI-IGH NeoPolyp**: [Kaggle Competition](https://www.kaggle.com/competitions/bkai-igh-neopolyp) $\to$ `data/BKAI-IGH-NeoPolyp/{train, train_gt}`
- **Optional Multi-Center / Multi-Modality Extensions** (supported via CSV manifests in [`dataset.py`](dataset.py)): `PICCOLO`, `SUN-SEG`, `PolypGen`, `PolypDB`, `TPSD`.

### 2. Joint Training & Evaluation
```bash
# Joint Multi-Task Training (PraNet + BKAI-IGH Fold 0)
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --variant wdm_mtnet --epochs 100 --batch-size 16

# Train Edge Variant (WDM-MTNet-Lite)
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --variant wdm_mtnet_lite --epochs 100 --batch-size 16 --output-dir outputs/wdm_mtnet_lite

# Evaluate Independently Across All 5 PraNet Test Cohorts
python evaluate.py --checkpoint outputs/wdm_mtnet/best_model.pt --pranet-dir data/pranet --out-json outputs/eval_5sets.json --vis-dir outputs/vis
```

### 3. Ablation Study Commands
```bash
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --no-hfdr       # Remove Haar HFDR
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --no-asgcb      # Remove ASGCB bottleneck
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --no-seg2cls    # Global avg pooling instead of MDBE pooling
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --no-cls2seg    # Disable Cls -> Seg prototype refinement
python train.py --pranet-dir data/pranet --bkai-dir data/BKAI-IGH-NeoPolyp --fixed-loss    # Fixed weights instead of uncertainty weighting
python train.py --pranet-dir data/pranet --output-dir outputs/seg_only                     # Segmentation-only baseline (no BKAI-IGH)
```

---

## Kaggle & Jetson Orin Nano Deployment

### One-Command Kaggle Runner
Attach your `pranet` dataset and `bkai-igh-neopolyp` in Kaggle and run [`kaggle_run.py`](kaggle_run.py) (auto-discovers datasets under `/kaggle/input`, runs smoke tests, trains, evaluates all cohorts, exports ONNX, and zips results):
```bash
python -u kaggle_run.py --variant wdm_mtnet --epochs 100 --batch-size 16 --image-size 352 --num-workers 2 --seed 42
```

### ONNX Export & TensorRT Conversion (Jetson Orin Nano)
```bash
# 1. Benchmark & export static (1, 3, 352, 352) ONNX model
python inference.py --checkpoint outputs/wdm_mtnet_lite/best_model.pt --benchmark --export-onnx outputs/wdm_mtnet_lite.onnx

# 2. On NVIDIA Jetson Orin Nano: compile FP16 TensorRT engine & profile latency
trtexec --onnx=wdm_mtnet_lite.onnx --saveEngine=wdm_mtnet_lite_fp16.engine --fp16
```

---

## Repository Structure

```text
├── .github/workflows/ci.yml   # GitHub Actions CI: compile check + CPU PyTorch smoke tests
├── assets/samples/            # Qualitative [Input | GT | Pred | Boundary Overlay] panels (1 per dataset)
├── results/                   # Observed Kaggle evaluation JSON (eval_results.json) & training history
├── tests/test_smoke.py        # Unit tests for Haar DWT, variants, partial-label masking, BKAI & ONNX
├── config.py                  # DataConfig, ModelConfig (Main & Lite), TrainConfig, ExperimentConfig
├── preprocessing.py           # Image/mask I/O, BKAI RGB mask decoder, morphological boundary extraction
├── augmentation.py            # Synchronized geometric & endoscopy photometric augmentations
├── dataset.py                 # Mixed paired/partial-label dataset, grouped CV folds, SHA-256 dup check
├── encoder.py                 # HighResStem (H/2) + ConvNeXt-Tiny / EfficientNet-B2 / ResNet-34
├── novel_modules.py           # HaarDWT2d, HaarIDWT2d, HFDR, ASGCB
├── segmentation_decoder.py    # Top-down deep-supervised decoder, FinalSegHead, EdgeAuxHead
├── classification_head.py     # MDBE: MaskDisentangledClassifier + PrototypeSpatialRefiner
├── model.py                   # WDM_MTNet assembly & parameter counter
├── losses.py                  # Weighted structure loss, edge Dice/BCE, masked Focal-CE, uncertainty loss
├── train.py                   # AMP training, differential LR, cosine warmup, early stopping
├── validate.py                # Dice, IoU, Boundary IoU/F1, S-measure, E-measure, HD95, ROC-AUC, PR-AUC
├── evaluate.py                # Per-dataset evaluation with 95% bootstrap CIs & small-polyp metrics
├── inference.py               # Single-image inference, FPS benchmarking, and ONNX export
├── kaggle_run.py              # End-to-end Kaggle orchestration script
├── requirements.txt           # Minimal runtime dependencies
├── .gitignore                 # Excludes datasets, checkpoints, ONNX engines, zips, caches
└── LICENSE                    # MIT License
```

---

## Dataset Attributions & License
Code in this repository is released under the [MIT License](LICENSE). Qualitative sample panels in [`assets/samples/`](assets/samples) originate from public academic colonoscopy benchmarks and are included solely for research illustration:
- **Kvasir-SEG:** D. Jha *et al.*, *MultiMedia Modeling (MMM)*, 2020 (`CC BY 4.0`).
- **CVC-ClinicDB:** J. Bernal *et al.*, *Computerized Medical Imaging and Graphics*, 2015.
- **CVC-ColonDB:** N. Tajbakhsh *et al.*, *IEEE Transactions on Medical Imaging*, 2016.
- **ETIS-LaribPolypDB:** J. Silva *et al.*, *International Journal of Computer Assisted Radiology and Surgery*, 2014.
- **CVC-300 (EndoScene):** D. Vázquez *et al.*, *Journal of Healthcare Engineering*, 2017.
- **BKAI-IGH NeoPolyp:** P. N. Lan *et al.*, *BKAI-IGH NeoPolyp Benchmark*, 2021.
