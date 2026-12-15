"""Central configuration for WDM-MTNet training, evaluation, and deployment."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class DataConfig:
    """Dataset paths, image sizing, class mapping, and split settings."""

    data_root: Path = Path("data")
    image_size: Tuple[int, int] = (352, 352)
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42

    # Harmonized binary pathology taxonomy (strictly clinical histology).
    # -1 denotes missing classification ground truth (segmentation-only datasets).
    class_names: Tuple[str, ...] = ("non_neoplastic", "neoplastic")
    ignore_cls_index: int = -1

    # Imagenet normalization defaults
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Default dataset sub-directories under data_root
    dataset_dirs: Dict[str, str] = field(
        default_factory=lambda: {
            "kvasir_seg": "Kvasir-SEG",
            "cvc_clinicdb": "CVC-ClinicDB",
            "cvc_colondb": "CVC-ColonDB",
            "etis_larib": "ETIS-LaribPolypDB",
            "cvc_300": "CVC-300",
            "bkai_neopolyp": "BKAI-IGH-NeoPolyp",
            "piccolo": "PICCOLO",
            "sun_seg": "SUN-SEG",
            "polypgen": "PolypGen",
            "tpsd": "TPSD",
            "polypdb": "PolypDB",
        }
    )


@dataclass
class ModelConfig:
    """Architecture hyperparameters for WDM-MTNet and WDM-MTNet-Lite."""

    variant: str = "wdm_mtnet"  # "wdm_mtnet" (ConvNeXt-Tiny) or "wdm_mtnet_lite" (EfficientNet-B2)
    backbone: str = "convnext_tiny"  # "convnext_tiny", "efficientnet_b2", "resnet34"
    pretrained_backbone: bool = True
    num_classes: int = 2
    decoder_channels: Tuple[int, int, int, int] = (64, 128, 192, 256)
    stem_channels: int = 32
    cls_embed_dim: int = 64
    cls_dropout: float = 0.3

    # Ablation switches (enable/disable individual proposed mechanisms)
    use_hfdr: bool = True
    use_asgcb: bool = True
    use_seg_to_cls: bool = True
    use_cls_to_seg: bool = True
    use_uncertainty_weighting: bool = True

    @classmethod
    def lite(cls) -> "ModelConfig":
        """Factory preset for the edge-optimized Jetson Orin Nano variant."""
        return cls(
            variant="wdm_mtnet_lite",
            backbone="efficientnet_b2",
            decoder_channels=(48, 96, 144, 192),
            stem_channels=24,
            cls_embed_dim=48,
        )


@dataclass
class TrainConfig:
    """Optimization, scheduling, checkpointing, and multi-task loss settings."""

    output_dir: Path = Path("outputs/wdm_mtnet")
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 1e-4
    backbone_lr_mult: float = 0.5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    early_stopping_patience: int = 20
    warmup_epochs: int = 5
    mask_warmup_epochs: int = 10  # Scheduled mixing of coarse mask during early MTL epochs

    # Fixed loss weights (used when use_uncertainty_weighting=False)
    seg_loss_weight: float = 1.0
    cls_loss_weight: float = 0.5
    edge_loss_weight: float = 0.5
    focal_gamma: float = 2.0
    cls_class_weights: Optional[List[float]] = None

    # Evaluation / checkpoint metric
    primary_metric: str = "composite"  # "dice", "roc_auc", or "composite" (0.7*dice + 0.3*auc)
    save_every_n_epochs: int = 10


@dataclass
class ExperimentConfig:
    """Top-level experiment bundle."""

    experiment_name: str = "wdm_mtnet_default"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
