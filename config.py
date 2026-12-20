"""Centralized configuration for Lightweight Virtual Try-On V3.

All paths, model architecture settings, training hyperparameters, and digital
image processing defaults are defined here so training, inference, evaluation,
and UI share a single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


# =============================================================================
# Directory Paths
# =============================================================================
ROOT_DIR: Path = Path(__file__).resolve().parent
DATASET_DIR: Path = ROOT_DIR / "dataset"
SAMPLES_DIR: Path = DATASET_DIR / "samples"
CHECKPOINT_DIR: Path = ROOT_DIR / "checkpoints"
UPGRADE_CHECKPOINT_DIR: Path = CHECKPOINT_DIR / "upgrade_v3"
OUTPUT_DIR: Path = ROOT_DIR / "outputs"
UPGRADE_OUTPUT_DIR: Path = OUTPUT_DIR / "upgrade_v3"
NOTEBOOKS_DIR: Path = ROOT_DIR / "notebooks"
DOCS_DIR: Path = ROOT_DIR / "docs"


def ensure_directories() -> None:
    """Create standard workspace directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        SAMPLES_DIR,
        CHECKPOINT_DIR,
        UPGRADE_CHECKPOINT_DIR,
        OUTPUT_DIR,
        OUTPUT_DIR / "figures",
        OUTPUT_DIR / "benchmarks",
        OUTPUT_DIR / "tryon_results",
        UPGRADE_OUTPUT_DIR,
        UPGRADE_OUTPUT_DIR / "figures",
        DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Model & Training Configuration
# =============================================================================
@dataclass(frozen=True)
class ModelConfig:
    """Mini U-Net architecture configuration (< 1M parameters; exact 450,593 bilinear)."""

    in_channels: int = 3
    out_channels: int = 1
    encoder_channels: Tuple[int, int, int] = (16, 32, 64)
    bottleneck_channels: int = 128
    input_size: int = 256  # Supported: 128 or 256
    upsample_mode: str = "bilinear"  # "bilinear" or "transpose"
    prob_threshold: float = 0.5


@dataclass(frozen=True)
class TrainConfig:
    """Default training hyperparameters (CPU-friendly batch_size=4 for fine-tuning)."""

    seed: int = 42
    image_size: int = 256
    batch_size: int = 4
    epochs: int = 25
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    edge_weight: float = 0.0  # 0.05 enables SobelEdgeLoss experiment (Config C)
    early_stopping_patience: int = 6
    num_workers: int = 0  # Safe default on Windows CPU
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    grad_clip_norm: float = 1.0


# =============================================================================
# Digital Image Processing Configuration
# =============================================================================
@dataclass
class MorphologyConfig:
    """Morphological refinement parameters for garment binary masks.

    Note on hole filling:
    Only fills small enclosed interior holes (`max_hole_area_ratio`) by default
    so valid neckline/underarm gaps or large cutouts are not accidentally sealed!
    """

    prob_threshold: float = 0.55
    open_kernel_size: int = 3
    close_kernel_size: int = 5
    erode_iterations: int = 0
    dilate_iterations: int = 0
    min_component_area_ratio: float = 0.015
    keep_largest_only: bool = True
    fill_holes: bool = True
    max_hole_area_ratio: float = 0.05  # Avoid filling valid large openings/cutouts
    feather_sigma: float = 1.8


@dataclass
class ProcessingConfig:
    """End-to-end virtual try-on inference defaults."""

    max_image_dim: int = 768
    denoise_kernel_size: int = 3
    segmentation_method: str = "auto"  # auto | mini_unet_onnx | mini_unet_int8 | mini_unet_torch | otsu | hsv | grabcut | alpha
    enable_guided_filter: bool = True  # Validation-selected winner (Config D: +7.86% macro BIoU on test)
    guided_filter_radius: int = 8
    guided_filter_eps: float = 1e-3
    guided_filter_color: bool = True
    warp_method: str = "tps"  # affine | perspective | piecewise_affine | tps
    enable_color_correction: bool = True
    color_correction_method: str = "lab_hybrid"  # lab | histogram | lab_hybrid | none
    color_strength: float = 0.45
    enable_occlusion: bool = True
    human_parsing_backend: str = "auto"  # auto | fashn_onnx | schp_atr_onnx | schp_lip_onnx | none
    garment_type: str = "short_sleeve"  # sleeveless | short_sleeve | long_sleeve | dress
    fit_preset: str = "follow_product"  # match_old_garment | follow_product
    enforce_compatibility_gate: bool = False  # M02.2: when True, block auto-warp if decision != auto_fit (unless manual adjustments are provided)
    enable_old_garment_restore: bool = True
    restore_method: str = "opencv"  # opencv | auto | lama_onnx | none
    blending_method: str = "alpha"  # alpha | poisson_normal | poisson_mixed
    feather_radius: int = 5
    use_morphology: bool = True
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)


# =============================================================================
# Default Checkpoint File Paths (Legacy preserved; active ONNX updated after A-D)
# =============================================================================
BEST_PT_CHECKPOINT: Path = CHECKPOINT_DIR / "mini_unet_best.pt"
BEST_PT_128_CHECKPOINT: Path = CHECKPOINT_DIR / "mini_unet_128_best.pt"
ONNX_FP32_PATH: Path = CHECKPOINT_DIR / "mini_unet.onnx"
ONNX_INT8_PATH: Path = CHECKPOINT_DIR / "mini_unet_int8.onnx"

DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_TRAIN_CONFIG = TrainConfig()
DEFAULT_PROCESSING_CONFIG = ProcessingConfig()
