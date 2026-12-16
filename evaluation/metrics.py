"""Evaluation metrics (IoU, Dice, Boundary IoU, Precision, Recall) and CPU/RAM profiling.

Boundary IoU definition (Cheng et al., CVPR 2021):
    Given binary ground-truth mask G and predicted binary mask P on an H x W image:
      - Band width d = band_px if specified else max(min_band_px, round(band_ratio * sqrt(H^2 + W^2)))
        (default band_ratio = 0.02 -> d = 13 px on 384x512 VITON-HD images; d = 7 px on 256x256)
      - Inner boundary strips:
            G_d = G AND (NOT erode(G, ellipse(2d+1)))
            P_d = P AND (NOT erode(P, ellipse(2d+1)))
      - Boundary IoU = |G_d INTERSECT P_d| / |G_d UNION P_d|
      - Empty-mask handling:
            * Both G and P empty  -> 1.0 (exact match)
            * Exactly one empty   -> 0.0 (complete mismatch)
            * Non-empty mask eroded completely away (mask thinner than d): falls
              back to using the entire non-empty mask as its own boundary strip.
"""

from __future__ import annotations

import math
import os
import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import psutil


def _extract_boundary_band(
    binary_bool: np.ndarray,
    band_px: int,
) -> np.ndarray:
    """Extract interior boundary strip of width `band_px` pixels from a boolean mask."""
    if not np.any(binary_bool):
        return np.zeros_like(binary_bool, dtype=bool)
    h, w = binary_bool.shape[:2]
    # Pad with 1px of zeros so pixels touching the image border are also treated as boundary
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = binary_bool.astype(np.uint8) * 255
    k = 2 * max(1, int(band_px)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(padded, kernel, iterations=1)[1:-1, 1:-1] > 127
    band = binary_bool & (~eroded)
    # If the foreground region is thinner than band_px, its whole area is boundary
    if not np.any(band):
        return binary_bool.copy()
    return band


def compute_boundary_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    band_ratio: float = 0.02,
    min_band_px: int = 2,
    band_px: Optional[int] = None,
) -> float:
    """Compute Boundary IoU strictly on boundary bands of pred_mask and gt_mask."""
    p = pred_mask.astype(np.float32)
    g = gt_mask.astype(np.float32)
    if p.max() > 1.0:
        p = p / 255.0
    if g.max() > 1.0:
        g = g / 255.0

    p_bin = p >= threshold
    g_bin = g >= 0.5

    p_empty = not np.any(p_bin)
    g_empty = not np.any(g_bin)
    if p_empty and g_empty:
        return 1.0
    if p_empty or g_empty:
        return 0.0

    h, w = g_bin.shape[:2]
    d = (
        int(band_px)
        if band_px is not None
        else max(min_band_px, int(round(band_ratio * math.hypot(h, w))))
    )
    g_band = _extract_boundary_band(g_bin, d)
    p_band = _extract_boundary_band(p_bin, d)

    inter = float(np.logical_and(g_band, p_band).sum())
    union = float(np.logical_or(g_band, p_band).sum())
    return float(inter / max(1.0, union))


def compute_binary_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    include_boundary_iou: bool = True,
    boundary_band_ratio: float = 0.02,
) -> Dict[str, float]:
    """Compute IoU, Dice, Precision, Recall, and Boundary IoU for a binary prediction."""
    p = pred_mask.astype(np.float32)
    g = gt_mask.astype(np.float32)
    if p.max() > 1.0:
        p = p / 255.0
    if g.max() > 1.0:
        g = g / 255.0

    p_bin = p >= threshold
    g_bin = g >= 0.5

    tp = float(np.logical_and(p_bin, g_bin).sum())
    fp = float(np.logical_and(p_bin, ~g_bin).sum())
    fn = float(np.logical_and(~p_bin, g_bin).sum())

    if tp == 0.0 and fp == 0.0 and fn == 0.0:
        out = {"iou": 1.0, "dice": 1.0, "precision": 1.0, "recall": 1.0}
    else:
        eps = 1e-7
        out = {
            "iou": float((tp + eps) / (tp + fp + fn + eps)),
            "dice": float((2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)),
            "precision": float((tp + eps) / (tp + fp + eps)),
            "recall": float((tp + eps) / (tp + fn + eps)),
        }

    if include_boundary_iou:
        out["boundary_iou"] = compute_boundary_iou(
            p_bin.astype(np.float32),
            g_bin.astype(np.float32),
            threshold=0.5,
            band_ratio=boundary_band_ratio,
        )
    return out


def aggregate_metric_dicts(metric_list: list[Dict[str, float]]) -> Dict[str, float]:
    """Compute mean of each metric key over a list of per-sample metric dicts."""
    if not metric_list:
        return {"iou": 0.0, "dice": 0.0, "boundary_iou": 0.0, "precision": 0.0, "recall": 0.0}
    keys = metric_list[0].keys()
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}


def compute_paired_psnr_ssim(
    pred_rgb: np.ndarray, target_rgb: np.ndarray
) -> Tuple[float, float]:
    """Compute PSNR and SSIM ONLY for spatially aligned paired ground-truth images."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    if pred_rgb.shape != target_rgb.shape:
        raise ValueError(
            f"Paired PSNR/SSIM requires matching shapes, got {pred_rgb.shape} vs {target_rgb.shape}"
        )
    psnr = float(peak_signal_noise_ratio(target_rgb, pred_rgb, data_range=255))
    ssim = float(
        structural_similarity(target_rgb, pred_rgb, channel_axis=2, data_range=255)
    )
    return psnr, ssim


def get_process_memory_mb() -> float:
    """Return current Python process Resident Set Size (RSS) in Megabytes."""
    proc = psutil.Process(os.getpid())
    return float(proc.memory_info().rss) / (1024.0 * 1024.0)


def benchmark_callable(
    fn: Callable[[], object],
    warmup: int = 3,
    runs: int = 20,
) -> Dict[str, float]:
    """Measure real wall-clock latency (mean/std/median/p95 ms) and peak process RAM."""
    for _ in range(warmup):
        fn()

    times_ms = []
    peak_ram = get_process_memory_mb()
    cpu_before = psutil.cpu_percent(interval=None)
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_ram = max(peak_ram, get_process_memory_mb())
    cpu_after = psutil.cpu_percent(interval=None)

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "warmup": warmup,
        "runs": runs,
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / max(1e-6, float(np.median(arr)))),
        "peak_ram_mb": float(peak_ram),
        "ram_mb": float(peak_ram),
        "cpu_percent": float(max(cpu_before, cpu_after)),
    }
