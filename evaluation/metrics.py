"""Evaluation metrics and CPU/RAM benchmarking utilities.

Provides:
- Binary segmentation metrics: IoU (Jaccard), Dice (F1), Precision, Recall
- Paired try-on image quality metrics (SSIM, PSNR) — ONLY valid when comparing
  against a true paired ground-truth reference image!
- Hardware resource profiling (CPU latency, process RSS RAM via psutil)
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, Tuple

import numpy as np
import psutil


def compute_binary_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute IoU, Dice, Precision, and Recall for a single binary prediction.

    Accepts masks in either [0, 1] float or [0, 255] uint8 format.
    """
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

    eps = 1e-7
    iou = (tp + eps) / (tp + fp + fn + eps)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }


def aggregate_metric_dicts(metric_list: list[Dict[str, float]]) -> Dict[str, float]:
    """Compute mean of each metric key over a list of per-sample metric dicts."""
    if not metric_list:
        return {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
    keys = metric_list[0].keys()
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}


def compute_paired_psnr_ssim(
    pred_rgb: np.ndarray, target_rgb: np.ndarray
) -> Tuple[float, float]:
    """Compute PSNR and SSIM ONLY for spatially aligned paired ground-truth images.

    Warning: Do NOT call this on unpaired try-on outputs where no true target
    photograph wearing the new garment exists.
    """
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
    """Measure real wall-clock latency (mean/median/p95 ms) and process RAM."""
    for _ in range(warmup):
        fn()

    times_ms = []
    mem_before = get_process_memory_mb()
    cpu_before = psutil.cpu_percent(interval=None)
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    cpu_after = psutil.cpu_percent(interval=None)
    mem_after = get_process_memory_mb()

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / max(1e-6, arr.mean())),
        "ram_mb": float(max(mem_before, mem_after)),
        "cpu_percent": float(max(cpu_before, cpu_after)),
    }
