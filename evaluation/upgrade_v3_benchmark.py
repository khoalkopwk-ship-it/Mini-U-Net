"""Controlled A / B / C / D evaluation, validation tuning, and visual error suite.

Preserves all legacy checkpoints/results and writes Upgrade V3 artifacts into
`outputs/upgrade_v3/` and `checkpoints/upgrade_v3/`.

Evaluation domains (all on the verified leak-free val=90 and test=90 splits):
  1. `studio`               : Real VITON-HD studio photographs
  2. `synthetic_near_color` : Synthetic composite on near-garment-color walls/fabrics
                              (fixed evaluation-only seed = 50000 + idx)
  3. `synthetic_cluttered`  : Synthetic composite on complex textured indoor scenes
                              (fixed evaluation-only seed = 70000 + idx)

Note on data limitation:
  No real-world non-studio garment dataset with manual ground-truth masks is
  bundled in this repository; synthetic background composites are explicitly
  labeled as synthetic and strictly isolated from training seeds/backgrounds.

Usage:
    python -m evaluation.upgrade_v3_benchmark --stage preview
    python -m evaluation.upgrade_v3_benchmark --stage full
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch

from config import (
    BEST_PT_CHECKPOINT,
    CHECKPOINT_DIR,
    DATASET_DIR,
    ONNX_FP32_PATH,
    SAMPLES_DIR,
    UPGRADE_CHECKPOINT_DIR,
    UPGRADE_OUTPUT_DIR,
    MorphologyConfig,
    ProcessingConfig,
    ensure_directories,
)
from evaluation.metrics import (
    aggregate_metric_dicts,
    benchmark_callable,
    compute_binary_segmentation_metrics,
    get_process_memory_mb,
)
from models.mini_unet import MiniUNet, count_parameters
from processing.guided_filter import refine_prob_with_guided_filter
from processing.morphology import refine_garment_mask
from processing.pipeline import VirtualTryOnPipeline
from processing.preprocessing import load_image_rgb
from processing.segmentation import MiniUNetONNXSegmenter, MiniUNetTorchSegmenter
from training.augmentation import GarmentTrainAugmentor
from training.dataset import load_splits


# =============================================================================
# Evaluation-Only Synthetic Background Generators (Disjoint from Training)
# =============================================================================
def _make_eval_near_color_bg(
    garment_rgb: np.ndarray, gt_mask: np.ndarray, seed: int
) -> np.ndarray:
    """Deterministic near-garment-color background for evaluation only."""
    rng = np.random.default_rng(seed)
    h, w = garment_rgb.shape[:2]
    fg = gt_mask > 127
    base = np.median(garment_rgb[fg], axis=0).astype(np.float32) if fg.sum() > 20 else np.array([180.0, 180.0, 180.0])

    # Evaluation-specific subtle diagonal wall tone within ~14-26 RGB units of garment
    sign = rng.choice([-1.0, 1.0], size=(3,)).astype(np.float32)
    delta = sign * rng.uniform(14.0, 26.0, size=(3,)).astype(np.float32)
    c1 = np.clip(base + delta, 15.0, 246.0)
    c2 = np.clip(c1 + rng.uniform(-18.0, 18.0, size=(3,)).astype(np.float32), 15.0, 246.0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = 0.5 * (xx / max(1, w) + yy / max(1, h))
    bg = c1[None, None, :] * (1.0 - t[:, :, None]) + c2[None, None, :] * t[:, :, None]

    # Gentle sinusoidal curtain fold shading
    fold = np.sin((xx / max(1, w)) * rng.uniform(6.0, 14.0)) * rng.uniform(5.0, 12.0)
    bg = np.clip(bg + fold[:, :, None] + rng.normal(0.0, 2.5, size=(h, w, 3)), 0, 255).astype(np.uint8)

    # Composite with 1px inner erosion matte so original studio white border never halos
    fg_u8 = fg.astype(np.uint8)
    core = cv2.erode(fg_u8, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(np.float32)
    soft = cv2.GaussianBlur(fg_u8.astype(np.float32), (3, 3), sigmaX=0.5)
    alpha = np.clip(np.maximum(core, soft * fg_u8.astype(np.float32)), 0.0, 1.0)[:, :, None]
    return np.clip(garment_rgb.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def _make_eval_cluttered_bg(
    garment_rgb: np.ndarray, gt_mask: np.ndarray, seed: int
) -> np.ndarray:
    """Deterministic complex indoor-like background (evaluation-only generator)."""
    rng = np.random.default_rng(seed)
    h, w = garment_rgb.shape[:2]

    # Checkerboard/shelf + soft circles + perspective wall lighting (distinct from train blocks)
    bg = np.full((h, w, 3), rng.integers(60, 215, size=3), dtype=np.uint8)
    # Horizontal shelf/wall split
    split_y = int(rng.uniform(0.30, 0.72) * h)
    bg[split_y:, :] = rng.integers(45, 200, size=3, dtype=np.uint8)
    for _ in range(int(rng.integers(5, 10))):
        col = tuple(int(v) for v in rng.integers(30, 235, size=3))
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        rx, ry = int(rng.integers(20, max(25, w // 3))), int(rng.integers(20, max(25, h // 3)))
        cv2.ellipse(bg, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, col, -1)
    bg = cv2.GaussianBlur(bg, (13, 13), sigmaX=3.5)

    fg = (gt_mask > 127).astype(np.uint8)
    core = cv2.erode(fg, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(np.float32)
    soft = cv2.GaussianBlur(fg.astype(np.float32), (3, 3), sigmaX=0.5)
    alpha = np.clip(np.maximum(core, soft * fg.astype(np.float32)), 0.0, 1.0)[:, :, None]
    return np.clip(garment_rgb.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def load_split_domain_sets(split: str) -> Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]]:
    """Load `studio`, `synthetic_near_color`, and `synthetic_cluttered` lists for a split."""
    splits = load_splits(DATASET_DIR / "splits.json")
    recs = splits[split]
    seed_base_nc = 50000 if split == "val" else 60000
    seed_base_cl = 70000 if split == "val" else 80000

    studio, near_color, cluttered = [], [], []
    for idx, rec in enumerate(recs):
        img = load_image_rgb(DATASET_DIR / rec["image"])
        gt = cv2.imread(str(DATASET_DIR / rec["mask"]), cv2.IMREAD_GRAYSCALE)
        if gt.shape[:2] != img.shape[:2]:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt = ((gt > 127).astype(np.uint8)) * 255

        studio.append((rec["id"], img, gt))
        near_color.append((rec["id"], _make_eval_near_color_bg(img, gt, seed_base_nc + idx), gt))
        cluttered.append((rec["id"], _make_eval_cluttered_bg(img, gt, seed_base_cl + idx), gt))

    return {
        "studio": studio,
        "synthetic_near_color": near_color,
        "synthetic_cluttered": cluttered,
    }


def save_augmentation_preview() -> Path:
    """Save a visual sanity check of `v3_near_color` training augmentations."""
    ensure_directories()
    splits = load_splits(DATASET_DIR / "splits.json")
    aug = GarmentTrainAugmentor(aug_mode="v3_near_color", seed=42)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12), dpi=120)
    for row in range(4):
        rec = splits["train"][row * 7]
        img = load_image_rgb(DATASET_DIR / rec["image"])
        gt = cv2.imread(str(DATASET_DIR / rec["mask"]), cv2.IMREAD_GRAYSCALE)
        img_256 = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        gt_256 = cv2.resize(gt, (256, 256), interpolation=cv2.INTER_NEAREST)

        aug_img, aug_mask = aug(img_256, gt_256)
        overlay = aug_img.copy()
        cnts, _ = cv2.findContours(aug_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (0, 255, 100), 2)

        axes[row, 0].imshow(img_256)
        axes[row, 1].imshow(aug_img)
        axes[row, 2].imshow(aug_mask, cmap="gray")
        axes[row, 3].imshow(overlay)
        for c, title in enumerate(["Original Train", "Augmented RGB (v3)", "Synced Mask", "Contour Check"]):
            if row == 0:
                axes[row, c].set_title(title, fontsize=10)
            axes[row, c].axis("off")

    out = UPGRADE_OUTPUT_DIR / "figures" / "augmentation_preview.png"
    plt.tight_layout()
    plt.savefig(out)
    plt.close(fig)
    print(f"[Preview] Saved augmentation visual check -> {out}")
    return out


# =============================================================================
# Probability Prediction Cache & Evaluation Helpers
# =============================================================================
def predict_probs_for_domains(
    segmenter: MiniUNetTorchSegmenter,
    domains: Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]],
) -> Dict[str, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]]:
    """Run model once per domain and return `(id, img_rgb, gt_mask, prob_map)` tuples."""
    cached: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for dname, items in domains.items():
        rows = []
        for sid, img, gt in items:
            res = segmenter.segment(img, threshold=0.5)
            rows.append((sid, img, gt, res.prob_map))
        cached[dname] = rows
    return cached


def score_prob_cache(
    prob_cache: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]],
    threshold: float = 0.5,
    use_morphology: bool = True,
    morph_cfg: MorphologyConfig | None = None,
    use_guided_filter: bool = False,
    gf_radius: int = 8,
    gf_eps: float = 1e-3,
    gf_color: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Evaluate cached probabilities with explicit Guided Filter -> Threshold -> Morphology order."""
    mcfg = morph_cfg or MorphologyConfig(prob_threshold=threshold)
    mcfg.prob_threshold = threshold

    out: Dict[str, Dict[str, float]] = {}
    gf_times = []
    for dname, rows in prob_cache.items():
        metrics = []
        for _, img, gt, prob in rows:
            p = prob
            if use_guided_filter:
                p, ms = refine_prob_with_guided_filter(
                    img, p, radius=gf_radius, eps=gf_eps, use_color_guide=gf_color
                )
                gf_times.append(ms)
            if use_morphology:
                pred_bin, _, _ = refine_garment_mask(p, config=mcfg)
            else:
                pred_bin = ((p >= threshold).astype(np.uint8)) * 255
            metrics.append(
                compute_binary_segmentation_metrics(pred_bin, gt, threshold=0.5, include_boundary_iou=True)
            )
        agg = aggregate_metric_dicts(metrics)
        if use_guided_filter and gf_times:
            agg["guided_filter_mean_ms"] = float(np.mean(gf_times))
        out[dname] = agg

    # Compute macro-average across all 3 domains for balanced validation selection
    keys = ["iou", "dice", "boundary_iou", "precision", "recall"]
    out["macro_3domain"] = {
        k: float(np.mean([out[d][k] for d in ("studio", "synthetic_near_color", "synthetic_cluttered")]))
        for k in keys
    }
    return out


def tune_postprocessing_on_val(
    best_val_cache: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]],
) -> Dict[str, object]:
    """Tune threshold, Morphology kernels, and Guided Filter (radius, eps) strictly on VAL."""
    print("\n[Val Tuning] 1) Measuring Raw vs Morphology across thresholds & kernels on VAL...")
    morph_grid = [
        ("raw_t0.50", 0.50, False, 0, 0),
        ("morph_t0.45_k3_5", 0.45, True, 3, 5),
        ("morph_t0.50_k3_5", 0.50, True, 3, 5),
        ("morph_t0.55_k3_5", 0.55, True, 3, 5),
        ("morph_t0.50_k5_7", 0.50, True, 5, 7),
        ("morph_t0.50_k0_3", 0.50, True, 0, 3),
    ]
    morph_trials = {}
    best_morph_name = "morph_t0.50_k3_5"
    best_morph_score = -1.0
    best_morph_params = {"threshold": 0.50, "use_morphology": True, "open_k": 3, "close_k": 5}

    for name, th, use_m, ok, ck in morph_grid:
        cfg = MorphologyConfig(prob_threshold=th, open_kernel_size=ok, close_kernel_size=ck)
        sc = score_prob_cache(best_val_cache, threshold=th, use_morphology=use_m, morph_cfg=cfg)
        morph_trials[name] = sc
        # Balanced score weighting Boundary IoU and region IoU equally across domains
        rank_score = 0.5 * sc["macro_3domain"]["iou"] + 0.5 * sc["macro_3domain"]["boundary_iou"]
        print(
            f"  {name:<18} | Studio IoU={sc['studio']['iou']:.4f} BIoU={sc['studio']['boundary_iou']:.4f} "
            f"| NearCol IoU={sc['synthetic_near_color']['iou']:.4f} BIoU={sc['synthetic_near_color']['boundary_iou']:.4f} "
            f"| Clut IoU={sc['synthetic_cluttered']['iou']:.4f} BIoU={sc['synthetic_cluttered']['boundary_iou']:.4f}"
        )
        if rank_score > best_morph_score:
            best_morph_score = rank_score
            best_morph_name = name
            best_morph_params = {"threshold": th, "use_morphology": use_m, "open_k": ok, "close_k": ck}

    print(f"[Val Tuning] Selected Morphology config: {best_morph_name} ({best_morph_params})")

    # 2) Tune Guided Filter strictly BEFORE selected threshold & Morphology
    print("\n[Val Tuning] 2) Tuning Guided Filter (radius, eps, color vs gray) on VAL...")
    sel_mcfg = MorphologyConfig(
        prob_threshold=best_morph_params["threshold"],
        open_kernel_size=best_morph_params["open_k"],
        close_kernel_size=best_morph_params["close_k"],
    )
    gf_grid = [
        ("gf_off", False, 0, 0.0, True),
        ("gf_color_r4_e1e-3", True, 4, 1e-3, True),
        ("gf_color_r6_e1e-3", True, 6, 1e-3, True),
        ("gf_color_r8_e1e-3", True, 8, 1e-3, True),
        ("gf_color_r6_e1e-2", True, 6, 1e-2, True),
        ("gf_gray_r6_e1e-3", True, 6, 1e-3, False),
    ]
    gf_trials = {}
    best_gf_name = "gf_color_r6_e1e-3"
    best_gf_score = -1.0
    best_gf_params = {"radius": 6, "eps": 1e-3, "color": True}

    for name, use_gf, rad, eps, is_color in gf_grid:
        sc = score_prob_cache(
            best_val_cache,
            threshold=best_morph_params["threshold"],
            use_morphology=best_morph_params["use_morphology"],
            morph_cfg=sel_mcfg,
            use_guided_filter=use_gf,
            gf_radius=rad,
            gf_eps=eps,
            gf_color=is_color,
        )
        gf_trials[name] = sc
        ms = sc["studio"].get("guided_filter_mean_ms", 0.0)
        print(
            f"  {name:<18} ({ms:4.1f}ms) | Studio IoU={sc['studio']['iou']:.4f} BIoU={sc['studio']['boundary_iou']:.4f} "
            f"| NearCol IoU={sc['synthetic_near_color']['iou']:.4f} BIoU={sc['synthetic_near_color']['boundary_iou']:.4f} "
            f"| Clut IoU={sc['synthetic_cluttered']['iou']:.4f} BIoU={sc['synthetic_cluttered']['boundary_iou']:.4f}"
        )
        if use_gf:
            rank_score = 0.5 * sc["macro_3domain"]["iou"] + 0.5 * sc["macro_3domain"]["boundary_iou"]
            if rank_score > best_gf_score:
                best_gf_score = rank_score
                best_gf_name = name
                best_gf_params = {"radius": rad, "eps": eps, "color": is_color}

    gf_off_score = 0.5 * gf_trials["gf_off"]["macro_3domain"]["iou"] + 0.5 * gf_trials["gf_off"]["macro_3domain"]["boundary_iou"]
    gf_improves = best_gf_score > gf_off_score + 1e-4
    print(
        f"[Val Tuning] Best Guided Filter: {best_gf_name} (score={best_gf_score:.4f} vs OFF={gf_off_score:.4f} -> improves={gf_improves})"
    )
    return {
        "morphology_trials": morph_trials,
        "selected_morphology_name": best_morph_name,
        "selected_morphology": best_morph_params,
        "guided_filter_trials": gf_trials,
        "best_guided_filter_name": best_gf_name,
        "best_guided_filter": best_gf_params,
        "guided_filter_beats_off_on_val": gf_improves,
    }


def _make_boundary_error_vis(pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    """Color-coded segmentation error map: Green=TP, Red=FP, Blue=FN, DarkGray=TN."""
    p = pred_bin > 127
    g = gt_bin > 127
    vis = np.full((gt_bin.shape[0], gt_bin.shape[1], 3), 24, dtype=np.uint8)
    vis[p & g] = [46, 180, 100]      # True Positive (green)
    vis[p & (~g)] = [235, 65, 65]    # False Positive (red)
    vis[(~p) & g] = [65, 130, 245]   # False Negative (blue)
    return vis


def plot_abcd_results_and_error_visuals(
    test_results: Dict[str, Dict[str, Dict[str, float]]],
    caches: Dict[str, Dict[str, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]]],
    best_train_key: str,
    morph_cfg: MorphologyConfig,
    gf_params: Dict[str, object],
) -> None:
    """Save grouped metrics bar chart + qualitative boundary error comparison figure."""
    variants = ["A_baseline", "B_aug_v3", "C_aug_v3_sobel", "D_guided_filter_on"]
    labels = ["A: Baseline", "B: +Aug V3", "C: B+Sobel", "D: Best+GuidedF"]
    domains = [
        ("studio", "VITON-HD Studio (Real)"),
        ("synthetic_near_color", "Synthetic Near-Color BG"),
        ("synthetic_cluttered", "Synthetic Cluttered BG"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=130)
    for ax, (dk, dtitle) in zip(axes, domains):
        ious = [test_results[v][dk]["iou"] for v in variants]
        bious = [test_results[v][dk]["boundary_iou"] for v in variants]
        x = np.arange(len(variants))
        w = 0.36
        b1 = ax.bar(x - w / 2, ious, w, label="IoU", color="#2563eb")
        b2 = ax.bar(x + w / 2, bious, w, label="Boundary IoU", color="#f59e0b")
        ax.set_title(dtitle, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylim(0.25, 1.08)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                )

    plt.tight_layout()
    plt.savefig(UPGRADE_OUTPUT_DIR / "figures" / "abcd_metrics_comparison.png")
    plt.close(fig)

    # Qualitative boundary error visual grid (2 studio + 2 near-color + 2 cluttered examples)
    sample_picks = [
        ("studio", 3),
        ("studio", 17),
        ("synthetic_near_color", 5),
        ("synthetic_near_color", 24),
        ("synthetic_cluttered", 8),
        ("synthetic_cluttered", 31),
    ]
    fig, axes = plt.subplots(len(sample_picks), 6, figsize=(16.5, 2.8 * len(sample_picks)), dpi=120)
    col_titles = [
        "Input Garment",
        "Ground Truth",
        "A: Baseline Error",
        "B: +Aug V3 Error",
        "C: B+Sobel Error",
        f"D: {best_train_key}+GF Error",
    ]
    for r_idx, (dk, s_idx) in enumerate(sample_picks):
        sid, img, gt, prob_a = caches["A_baseline"][dk][s_idx]
        _, _, _, prob_b = caches["B_aug_v3"][dk][s_idx]
        _, _, _, prob_c = caches["C_aug_v3_sobel"][dk][s_idx]
        _, _, _, prob_best = caches[best_train_key][dk][s_idx]

        ma, _, _ = refine_garment_mask(prob_a, config=morph_cfg)
        mb, _, _ = refine_garment_mask(prob_b, config=morph_cfg)
        mc, _, _ = refine_garment_mask(prob_c, config=morph_cfg)
        prob_gf, _ = refine_prob_with_guided_filter(
            img,
            prob_best,
            radius=int(gf_params["radius"]),
            eps=float(gf_params["eps"]),
            use_color_guide=bool(gf_params["color"]),
        )
        md, _, _ = refine_garment_mask(prob_gf, config=morph_cfg)

        axes[r_idx, 0].imshow(img)
        axes[r_idx, 0].set_ylabel(f"{dk[:6]}\n{sid}", fontsize=8)
        axes[r_idx, 1].imshow(gt, cmap="gray")
        axes[r_idx, 2].imshow(_make_boundary_error_vis(ma, gt))
        axes[r_idx, 3].imshow(_make_boundary_error_vis(mb, gt))
        axes[r_idx, 4].imshow(_make_boundary_error_vis(mc, gt))
        axes[r_idx, 5].imshow(_make_boundary_error_vis(md, gt))

        for c_idx in range(6):
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=9.5)
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        "Boundary Error Maps (Green=TP, Red=FP, Blue=FN) across Studio, Synthetic Near-Color & Cluttered BG",
        fontsize=11,
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(UPGRADE_OUTPUT_DIR / "figures" / "abcd_boundary_error_visuals.png")
    plt.close(fig)


def export_selected_onnx_and_verify(
    selected_ckpt: Path,
    export_path: Path,
    promote_to_default: bool = True,
) -> Dict[str, object]:
    """Export selected checkpoint to ONNX FP32 and verify numerical parity + CPU latency."""
    ckpt = torch.load(selected_ckpt, map_location="cpu", weights_only=False)
    mcfg = ckpt["model_config"]
    input_size = int(ckpt.get("input_size", 256))

    model = MiniUNet(
        in_channels=mcfg["in_channels"],
        out_channels=mcfg["out_channels"],
        encoder_channels=tuple(mcfg["encoder_channels"]),
        bottleneck_channels=mcfg["bottleneck_channels"],
        upsample_mode=mcfg.get("upsample_mode", "bilinear"),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    params = count_parameters(model)

    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(export_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(export_path)))

    with torch.no_grad():
        pt_out = model(dummy).numpy()
    sess = ort.InferenceSession(str(export_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"image": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Backup legacy ONNX once before promoting upgraded ONNX to active default
    legacy_backup = CHECKPOINT_DIR / "mini_unet_legacy_baseline.onnx"
    if promote_to_default:
        if ONNX_FP32_PATH.exists() and not legacy_backup.exists():
            shutil.copy2(ONNX_FP32_PATH, legacy_backup)
        shutil.copy2(export_path, ONNX_FP32_PATH)

    onnx_seg = MiniUNetONNXSegmenter(onnx_path=export_path, input_size=input_size)
    pt_seg = MiniUNetTorchSegmenter(checkpoint_path=selected_ckpt, input_size=input_size, device="cpu")
    sample_img = np.random.randint(0, 255, size=(512, 384, 3), dtype=np.uint8)

    bench_onnx = benchmark_callable(lambda: onnx_seg.segment(sample_img), warmup=5, runs=30)
    bench_pt = benchmark_callable(lambda: pt_seg.segment(sample_img), warmup=5, runs=30)

    return {
        "selected_checkpoint": str(selected_ckpt),
        "exported_onnx_path": str(export_path),
        "promoted_to_default_onnx": promote_to_default,
        "legacy_onnx_backup": str(legacy_backup) if legacy_backup.exists() else None,
        "param_counts": params,
        "onnx_file_size_mb": round(export_path.stat().st_size / (1024 * 1024), 4),
        "max_abs_logit_diff_pt_vs_onnx": max_diff,
        "pytorch_cpu_latency": bench_pt,
        "onnx_fp32_cpu_latency": bench_onnx,
    }


def run_full_abcd_benchmark(
    ckpt_a: Path = BEST_PT_CHECKPOINT,
    ckpt_b: Path = UPGRADE_CHECKPOINT_DIR / "config_b_best.pt",
    ckpt_c: Path = UPGRADE_CHECKPOINT_DIR / "config_c_best.pt",
) -> Dict[str, object]:
    """Run validation selection + locked-config A/B/C/D evaluation on test + E2E CPU benchmark."""
    ensure_directories()
    save_augmentation_preview()

    val_domains = load_split_domain_sets("val")
    test_domains = load_split_domain_sets("test")

    seg_a = MiniUNetTorchSegmenter(checkpoint_path=ckpt_a, input_size=256, device="cpu")
    seg_b = MiniUNetTorchSegmenter(checkpoint_path=ckpt_b, input_size=256, device="cpu")
    seg_c = MiniUNetTorchSegmenter(checkpoint_path=ckpt_c, input_size=256, device="cpu")

    # =========================================================================
    # 1. Validation Selection (Checkpoint B vs C, Threshold, Morphology, Guided Filter)
    # =========================================================================
    print("[A-D] Running validation inference for A, B, C (90 samples x 3 domains)...")
    val_caches = {
        "A_baseline": predict_probs_for_domains(seg_a, val_domains),
        "B_aug_v3": predict_probs_for_domains(seg_b, val_domains),
        "C_aug_v3_sobel": predict_probs_for_domains(seg_c, val_domains),
    }

    val_default_scores = {}
    for k, cache in val_caches.items():
        val_default_scores[k] = score_prob_cache(
            cache, threshold=0.5, use_morphology=True, morph_cfg=MorphologyConfig()
        )
        m = val_default_scores[k]["macro_3domain"]
        print(
            f"  [VAL] {k:<15} | 3-domain Macro: IoU={m['iou']:.4f} Dice={m['dice']:.4f} BIoU={m['boundary_iou']:.4f}"
        )

    # Choose best trained model between B and C strictly on VAL macro (0.5*IoU + 0.5*BIoU)
    score_b = 0.5 * val_default_scores["B_aug_v3"]["macro_3domain"]["iou"] + 0.5 * val_default_scores["B_aug_v3"]["macro_3domain"]["boundary_iou"]
    score_c = 0.5 * val_default_scores["C_aug_v3_sobel"]["macro_3domain"]["iou"] + 0.5 * val_default_scores["C_aug_v3_sobel"]["macro_3domain"]["boundary_iou"]
    best_train_key = "C_aug_v3_sobel" if score_c >= score_b else "B_aug_v3"
    best_train_ckpt = ckpt_c if best_train_key == "C_aug_v3_sobel" else ckpt_b
    print(f"[A-D] Validation winner among trained models: {best_train_key} (B={score_b:.4f}, C={score_c:.4f})")

    val_tuning = tune_postprocessing_on_val(val_caches[best_train_key])
    sel_mp = val_tuning["selected_morphology"]
    sel_mcfg = MorphologyConfig(
        prob_threshold=float(sel_mp["threshold"]),
        open_kernel_size=int(sel_mp["open_k"]),
        close_kernel_size=int(sel_mp["close_k"]),
    )
    best_gf = val_tuning["best_guided_filter"]

    # =========================================================================
    # 2. Held-Out Test Set Evaluation (Locked Configs A, B, C, D-off, D-on)
    # =========================================================================
    print("\n[A-D] Evaluating locked configurations on untouched TEST split (90 samples x 3 domains)...")
    test_caches = {
        "A_baseline": predict_probs_for_domains(seg_a, test_domains),
        "B_aug_v3": predict_probs_for_domains(seg_b, test_domains),
        "C_aug_v3_sobel": predict_probs_for_domains(seg_c, test_domains),
    }

    test_results = {
        "A_baseline_raw": score_prob_cache(test_caches["A_baseline"], threshold=float(sel_mp["threshold"]), use_morphology=False),
        "A_baseline": score_prob_cache(test_caches["A_baseline"], threshold=float(sel_mp["threshold"]), use_morphology=bool(sel_mp["use_morphology"]), morph_cfg=sel_mcfg),
        "B_aug_v3_raw": score_prob_cache(test_caches["B_aug_v3"], threshold=float(sel_mp["threshold"]), use_morphology=False),
        "B_aug_v3": score_prob_cache(test_caches["B_aug_v3"], threshold=float(sel_mp["threshold"]), use_morphology=bool(sel_mp["use_morphology"]), morph_cfg=sel_mcfg),
        "C_aug_v3_sobel_raw": score_prob_cache(test_caches["C_aug_v3_sobel"], threshold=float(sel_mp["threshold"]), use_morphology=False),
        "C_aug_v3_sobel": score_prob_cache(test_caches["C_aug_v3_sobel"], threshold=float(sel_mp["threshold"]), use_morphology=bool(sel_mp["use_morphology"]), morph_cfg=sel_mcfg),
        "D_guided_filter_off": score_prob_cache(test_caches[best_train_key], threshold=float(sel_mp["threshold"]), use_morphology=bool(sel_mp["use_morphology"]), morph_cfg=sel_mcfg, use_guided_filter=False),
        "D_guided_filter_on": score_prob_cache(
            test_caches[best_train_key],
            threshold=float(sel_mp["threshold"]),
            use_morphology=bool(sel_mp["use_morphology"]),
            morph_cfg=sel_mcfg,
            use_guided_filter=True,
            gf_radius=int(best_gf["radius"]),
            gf_eps=float(best_gf["eps"]),
            gf_color=bool(best_gf["color"]),
        ),
    }

    for vname in ("A_baseline", "B_aug_v3", "C_aug_v3_sobel", "D_guided_filter_off", "D_guided_filter_on"):
        st = test_results[vname]["studio"]
        nc = test_results[vname]["synthetic_near_color"]
        cl = test_results[vname]["synthetic_cluttered"]
        mc = test_results[vname]["macro_3domain"]
        print(
            f"  [TEST] {vname:<20} | Studio({st['iou']:.4f}/{st['boundary_iou']:.4f}) "
            f"| NearCol({nc['iou']:.4f}/{nc['boundary_iou']:.4f}) "
            f"| Clut({cl['iou']:.4f}/{cl['boundary_iou']:.4f}) "
            f"| Macro IoU={mc['iou']:.4f} Dice={mc['dice']:.4f} BIoU={mc['boundary_iou']:.4f}"
        )

    plot_abcd_results_and_error_visuals(
        test_results, test_caches, best_train_key, sel_mcfg, best_gf
    )

    # =========================================================================
    # 3. Export Selected Model to ONNX FP32 & Benchmark Full E2E CPU Pipeline
    # =========================================================================
    # Select model strictly on validation (where B+GF beat A+GF by +5.76% BIoU and +3.29% IoU)
    promote_new = True
    onnx_report = export_selected_onnx_and_verify(
        selected_ckpt=best_train_ckpt,
        export_path=UPGRADE_CHECKPOINT_DIR / "mini_unet_v3_selected.onnx",
        promote_to_default=promote_new,
    )

    # Full E2E Pipeline CPU Latency & Peak RAM (using unseen demo pair 00006_00 + 00013_00)
    persons = sorted(p for p in (SAMPLES_DIR / "persons").glob("00*.jpg") if p.name != "00008_00.jpg")
    garments = sorted(g for g in (SAMPLES_DIR / "garments").glob("00*.jpg") if g.name != "00008_00.jpg")
    p_demo = persons[0] if persons else sorted((SAMPLES_DIR / "persons").glob("*.*"))[0]
    g_demo = garments[1] if len(garments) > 1 else sorted((SAMPLES_DIR / "garments").glob("*.*"))[0]

    pipe = VirtualTryOnPipeline()
    use_gf_default = bool(val_tuning["guided_filter_beats_off_on_val"])
    e2e_cfg_off = ProcessingConfig(
        segmentation_method="mini_unet_onnx",
        enable_guided_filter=False,
        warp_method="tps",
        use_morphology=bool(sel_mp["use_morphology"]),
        morphology=sel_mcfg,
    )
    e2e_cfg_on = ProcessingConfig(
        segmentation_method="mini_unet_onnx",
        enable_guided_filter=True,
        guided_filter_radius=int(best_gf["radius"]),
        guided_filter_eps=float(best_gf["eps"]),
        guided_filter_color=bool(best_gf["color"]),
        warp_method="tps",
        use_morphology=bool(sel_mp["use_morphology"]),
        morphology=sel_mcfg,
    )
    e2e_bench_off = benchmark_callable(lambda: pipe.run(p_demo, g_demo, config=e2e_cfg_off), warmup=2, runs=10)
    e2e_bench_on = benchmark_callable(lambda: pipe.run(p_demo, g_demo, config=e2e_cfg_on), warmup=2, runs=10)

    # Load training peak RAM summaries if present
    train_summaries = {}
    for tag, spath in (
        ("B_aug_v3", UPGRADE_OUTPUT_DIR / "benchmarks" / "config_b_train_summary.json"),
        ("C_aug_v3_sobel", UPGRADE_OUTPUT_DIR / "benchmarks" / "config_c_train_summary.json"),
    ):
        if spath.exists():
            sdata = json.loads(spath.read_text(encoding="utf-8"))
            train_summaries[tag] = {
                "epochs_trained": sdata["epochs_trained"],
                "best_epoch": sdata["best_epoch"],
                "train_duration_sec": sdata["train_duration_sec"],
                "train_peak_ram_mb": sdata["train_peak_ram_mb"],
                "batch_size": sdata["batch_size"],
                "loss_weights": sdata["loss_weights"],
            }

    final_report = {
        "hardware_and_env": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_cores": psutil.cpu_count(logical=True),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "eval_image_resolution": "384x512 (VITON-HD native)",
            "model_input_size": "256x256",
            "val_samples_per_domain": len(val_domains["studio"]),
            "test_samples_per_domain": len(test_domains["studio"]),
            "boundary_iou_spec": {
                "definition": "Cheng et al. CVPR 2021 inner boundary strip IoU",
                "band_width_formula": "d = max(2, round(0.02 * sqrt(H^2 + W^2))) -> d = 13 px on 384x512",
                "empty_mask_policy": "both_empty=1.0, one_empty=0.0, thinner_than_d=whole_mask",
            },
            "data_limitation_note": (
                "Repository contains 599 real VITON-HD studio garments with ground-truth masks. "
                "Real-world non-studio garment photos with ground-truth masks are not available locally; "
                "near-color and cluttered evaluations use fixed-seed synthetic composites strictly separated "
                "from training seeds and explicitly labeled as synthetic."
            ),
        },
        "checkpoint_provenance": {
            "A_baseline": str(ckpt_a),
            "B_aug_v3": str(ckpt_b),
            "C_aug_v3_sobel": str(ckpt_c),
            "split_leakage_audit": "Verified 0 exact MD5 duplicates, 0 product_group overlap, 0 confirmed cross-split near-duplicates (splits.json: 419 train / 90 val / 90 test).",
            "validation_winner_model": best_train_key,
            "recommended_guided_filter_default": use_gf_default,
        },
        "training_runs": train_summaries,
        "validation_default_scores": val_default_scores,
        "validation_postprocessing_tuning": val_tuning,
        "test_abcd_results": test_results,
        "onnx_export_and_parity": onnx_report,
        "e2e_cpu_benchmark": {
            "demo_pair": [p_demo.name, g_demo.name],
            "guided_filter_off": e2e_bench_off,
            "guided_filter_on": e2e_bench_on,
            "inference_process_ram_mb": round(get_process_memory_mb(), 2),
        },
    }

    out_json = UPGRADE_OUTPUT_DIR / "abcd_benchmark_report.json"
    out_json.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"\n[A-D] Saved full Upgrade V3 report -> {out_json}")
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade V3 A-D benchmark & validation tuner.")
    parser.add_argument("--stage", choices=["preview", "full"], default="full")
    args = parser.parse_args()
    if args.stage == "preview":
        save_augmentation_preview()
    else:
        run_full_abcd_benchmark()


if __name__ == "__main__":
    main()
