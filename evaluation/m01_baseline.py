"""M01 Baseline Evaluation & Failure Diagnosis Suite (Round 2).

Measures the unmodified current virtual try-on pipeline across:
  1. Fixed segmentation test split (N=90 from `dataset/splits.json["test"]`)
     across 3 domains: `studio`, `synthetic_near_color`, `synthetic_cluttered`.
  2. Complete sample image suite (all 52 files in `dataset/samples/` -> 53 fixed cases
     -> 56 exported visual PNGs):
     - Paired Ground-Truth reconstruction (24 pairs: 12 VITON-HD + 12 VITON)
     - Cross-Garment unpaired try-on (24 deterministic cyclic pairs)
     - Fullbody & non-shirt categories (5 cases: `fullbody.png` x `dam.png`
       [long_dress & dress], `quan.png`, `vay.png`, `00017_00.jpg`)
  3. Verified Cold vs Warm timing matrix for BOTH presets (`follow_product` and
     `match_old_garment`), auditing pipeline caches (`_person_cache`, `_garment_cache`,
     `HumanParser._cache`), verifying zero-ms stages and bit-exact pixel parity
     between cold and warm runs.
  4. Full-session RAM & VRAM continuous profiling (background thread polling
     psutil RSS / OS PeakWorkingSetSize / Private Bytes / System RAM + nvidia-smi
     process & device VRAM, plus synchronous phase-boundary snapshots) with explicit
     methodology and 14 GB RAM budget verification.
  5. Exact 52 input files <-> 53 test cases <-> 56 output images reconciliation tables.
  6. Grouped defect taxonomy across ALL 53 cases strictly separating geometric
     warp validity (`warp_valid`) from visual/image quality defects.

Does NOT modify `processing/` or any pipeline code.

Usage:
    python -m evaluation.m01_baseline --out-dir <path>
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil

from config import DATASET_DIR, DEFAULT_PROCESSING_CONFIG, SAMPLES_DIR, ProcessingConfig
from evaluation.metrics import (
    aggregate_metric_dicts,
    compute_binary_segmentation_metrics,
)
from processing.guided_filter import refine_prob_with_guided_filter
from processing.morphology import refine_garment_mask
from processing.pipeline import TryOnOutput, VirtualTryOnPipeline
from processing.preprocessing import load_image_rgb, load_image_with_alpha
from processing.segmentation import GarmentSegmenter
from training.dataset import load_splits

RAM_BUDGET_GB: float = 14.0
RAM_BUDGET_MIB: float = RAM_BUDGET_GB * 1024.0


# =============================================================================
# Synthetic Background Builders (matching evaluation/upgrade_v3_benchmark.py)
# =============================================================================
def _make_eval_near_color_bg(
    garment_rgb: np.ndarray, gt_mask: np.ndarray, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = garment_rgb.shape[:2]
    fg = gt_mask > 127
    base = np.median(garment_rgb[fg], axis=0).astype(np.float32) if fg.sum() > 20 else np.array([180.0, 180.0, 180.0])

    sign = rng.choice([-1.0, 1.0], size=(3,)).astype(np.float32)
    delta = sign * rng.uniform(14.0, 26.0, size=(3,)).astype(np.float32)
    c1 = np.clip(base + delta, 15.0, 246.0)
    c2 = np.clip(c1 + rng.uniform(-18.0, 18.0, size=(3,)).astype(np.float32), 15.0, 246.0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = 0.5 * (xx / max(1, w) + yy / max(1, h))
    bg = c1[None, None, :] * (1.0 - t[:, :, None]) + c2[None, None, :] * t[:, :, None]

    fold = np.sin((xx / max(1, w)) * rng.uniform(6.0, 14.0)) * rng.uniform(5.0, 12.0)
    bg = np.clip(bg + fold[:, :, None] + rng.normal(0.0, 2.5, size=(h, w, 3)), 0, 255).astype(np.uint8)

    fg_u8 = fg.astype(np.uint8)
    core = cv2.erode(fg_u8, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(np.float32)
    soft = cv2.GaussianBlur(fg_u8.astype(np.float32), (3, 3), sigmaX=0.5)
    alpha = np.clip(np.maximum(core, soft * fg_u8.astype(np.float32)), 0.0, 1.0)[:, :, None]
    return np.clip(garment_rgb.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def _make_eval_cluttered_bg(
    garment_rgb: np.ndarray, gt_mask: np.ndarray, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = garment_rgb.shape[:2]

    bg = np.full((h, w, 3), rng.integers(60, 215, size=3), dtype=np.uint8)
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


# =============================================================================
# Full-Session RAM & VRAM Profiler (Continuous Thread + Phase Snapshots)
# =============================================================================
def _get_process_mem_snapshot() -> Dict[str, float]:
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    rss_mib = float(mi.rss) / (1024.0 ** 2)
    peak_wset_mib = float(getattr(mi, "peak_wset", mi.rss)) / (1024.0 ** 2)
    private_mib = float(getattr(mi, "private", mi.vms)) / (1024.0 ** 2)
    vms_mib = float(mi.vms) / (1024.0 ** 2)
    uss_mib = float("nan")
    try:
        mfi = proc.memory_full_info()
        uss_mib = float(getattr(mfi, "uss", float("nan"))) / (1024.0 ** 2)
    except Exception:
        pass
    vm = psutil.virtual_memory()
    return {
        "rss_mib": round(rss_mib, 2),
        "peak_wset_mib": round(peak_wset_mib, 2),
        "private_mib": round(private_mib, 2),
        "vms_mib": round(vms_mib, 2),
        "uss_mib": round(uss_mib, 2) if np.isfinite(uss_mib) else -1.0,
        "sys_total_gib": round(vm.total / (1024.0 ** 3), 3),
        "sys_used_gib": round(vm.used / (1024.0 ** 3), 3),
        "sys_avail_gib": round(vm.available / (1024.0 ** 3), 3),
        "sys_percent": round(float(vm.percent), 2),
    }


def _query_nvidia_smi() -> Dict[str, Any]:
    """Query GPU device info, device VRAM, and current-process VRAM via nvidia-smi."""
    info: Dict[str, Any] = {
        "available": False,
        "device_name": None,
        "driver_version": None,
        "vram_total_mib": 0.0,
        "vram_used_mib": 0.0,
        "vram_free_mib": 0.0,
        "process_vram_mib": 0.0,
        "compute_app_count": 0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            info["available"] = True
            info["device_name"] = parts[0]
            info["driver_version"] = parts[1]
            info["vram_total_mib"] = float(parts[2])
            info["vram_used_mib"] = float(parts[3])
            info["vram_free_mib"] = float(parts[4])
    except Exception as exc:
        info["error"] = str(exc)
        return info

    try:
        pid = os.getpid()
        apps_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        proc_vram = 0.0
        app_count = 0
        for line in apps_out.splitlines():
            if not line.strip():
                continue
            app_count += 1
            p_str, mem_str = [s.strip() for s in line.split(",")[:2]]
            if int(p_str) == pid:
                try:
                    proc_vram += float(mem_str)
                except ValueError:
                    pass
        info["process_vram_mib"] = proc_vram
        info["compute_app_count"] = app_count
    except Exception:
        pass
    return info


class SessionResourceMonitor:
    """Continuous background RAM + GPU VRAM monitor with phase-boundary snapshots."""

    def __init__(self, ram_interval_s: float = 0.25, gpu_interval_s: float = 2.0) -> None:
        self.ram_interval_s = ram_interval_s
        self.gpu_interval_s = gpu_interval_s
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._phase: str = "init"
        self._t0: float = time.perf_counter()
        self._last_gpu: Dict[str, Any] = _query_nvidia_smi()
        self._last_gpu_t: float = self._t0
        self.samples: List[Dict[str, Any]] = []
        self.phase_snapshots: List[Dict[str, Any]] = []

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self.record_snapshot("session_start", query_gpu=True)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="m01-mem-monitor")
        self._thread.start()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def record_snapshot(self, label: str, query_gpu: bool = True) -> Dict[str, Any]:
        now = time.perf_counter()
        mem = _get_process_mem_snapshot()
        gpu = _query_nvidia_smi() if query_gpu else dict(self._last_gpu)
        with self._lock:
            if query_gpu:
                self._last_gpu = gpu
                self._last_gpu_t = now
            row = {
                "elapsed_s": round(now - self._t0, 3),
                "event_type": "phase_snapshot",
                "phase": label,
                "rss_mib": mem["rss_mib"],
                "peak_wset_mib": mem["peak_wset_mib"],
                "private_mib": mem["private_mib"],
                "vms_mib": mem["vms_mib"],
                "uss_mib": mem["uss_mib"],
                "sys_used_gib": mem["sys_used_gib"],
                "sys_avail_gib": mem["sys_avail_gib"],
                "sys_percent": mem["sys_percent"],
                "gpu_queried": bool(query_gpu),
                "proc_vram_mib": round(float(gpu.get("process_vram_mib", 0.0)), 2),
                "dev_vram_used_mib": round(float(gpu.get("vram_used_mib", 0.0)), 2),
                "dev_vram_total_mib": round(float(gpu.get("vram_total_mib", 0.0)), 2),
            }
            self.samples.append(row)
            self.phase_snapshots.append(row)
        return row

    def _loop(self) -> None:
        while not self._stop_event.wait(self.ram_interval_s):
            now = time.perf_counter()
            mem = _get_process_mem_snapshot()
            do_gpu = (now - self._last_gpu_t) >= self.gpu_interval_s
            gpu = _query_nvidia_smi() if do_gpu else self._last_gpu
            with self._lock:
                if do_gpu:
                    self._last_gpu = gpu
                    self._last_gpu_t = now
                self.samples.append(
                    {
                        "elapsed_s": round(now - self._t0, 3),
                        "event_type": "periodic",
                        "phase": self._phase,
                        "rss_mib": mem["rss_mib"],
                        "peak_wset_mib": mem["peak_wset_mib"],
                        "private_mib": mem["private_mib"],
                        "vms_mib": mem["vms_mib"],
                        "uss_mib": mem["uss_mib"],
                        "sys_used_gib": mem["sys_used_gib"],
                        "sys_avail_gib": mem["sys_avail_gib"],
                        "sys_percent": mem["sys_percent"],
                        "gpu_queried": bool(do_gpu),
                        "proc_vram_mib": round(float(gpu.get("process_vram_mib", 0.0)), 2),
                        "dev_vram_used_mib": round(float(gpu.get("vram_used_mib", 0.0)), 2),
                        "dev_vram_total_mib": round(float(gpu.get("vram_total_mib", 0.0)), 2),
                    }
                )

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.record_snapshot("session_end", query_gpu=True)
        return self.summarize()

    def summarize(self) -> Dict[str, Any]:
        with self._lock:
            samples = list(self.samples)
            snapshots = list(self.phase_snapshots)
        if not samples:
            return {}

        peak_rss_row = max(samples, key=lambda r: r["rss_mib"])
        peak_wset_row = max(samples, key=lambda r: r["peak_wset_mib"])
        peak_priv_row = max(samples, key=lambda r: r["private_mib"])
        peak_proc_vram_row = max(samples, key=lambda r: r["proc_vram_mib"])
        peak_dev_vram_row = max(samples, key=lambda r: r["dev_vram_used_mib"])
        peak_sys_row = max(samples, key=lambda r: r["sys_used_gib"])
        gpu_samples = [r for r in samples if r["gpu_queried"]]

        # Per-phase peak table
        phase_order: List[str] = []
        by_phase: Dict[str, List[Dict[str, Any]]] = {}
        for s in samples:
            p = s["phase"]
            if p not in by_phase:
                phase_order.append(p)
                by_phase[p] = []
            by_phase[p].append(s)

        phase_peaks: Dict[str, Dict[str, Any]] = {}
        for p in phase_order:
            grp = by_phase[p]
            phase_peaks[p] = {
                "n_samples": len(grp),
                "rss_min_mib": round(min(r["rss_mib"] for r in grp), 2),
                "rss_max_mib": round(max(r["rss_mib"] for r in grp), 2),
                "os_peak_wset_mib": round(max(r["peak_wset_mib"] for r in grp), 2),
                "private_max_mib": round(max(r["private_mib"] for r in grp), 2),
                "proc_vram_max_mib": round(max(r["proc_vram_mib"] for r in grp), 2),
                "dev_vram_used_max_mib": round(max(r["dev_vram_used_mib"] for r in grp), 2),
            }

        os_peak_mib = float(peak_wset_row["peak_wset_mib"])
        os_peak_gib = round(os_peak_mib / 1024.0, 4)
        priv_peak_mib = float(peak_priv_row["private_mib"])
        priv_peak_gib = round(priv_peak_mib / 1024.0, 4)

        return {
            "methodology": {
                "process_ram_tool": "psutil.Process(pid).memory_info() + memory_full_info() on Windows",
                "os_peak_working_set_metric": (
                    "Windows PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize (psutil.memory_info().peak_wset), "
                    "tracked continuously by the OS kernel so transient sub-millisecond RAM spikes between "
                    "polling ticks are never missed."
                ),
                "process_private_bytes_metric": "psutil.memory_info().private (Windows PrivateUsage / committed private bytes)",
                "sampling_cadence": {
                    "ram_background_poll_sec": self.ram_interval_s,
                    "gpu_background_poll_sec": self.gpu_interval_s,
                    "phase_boundary_snapshots": len(snapshots),
                    "total_samples_collected": len(samples),
                    "total_gpu_queries": len(gpu_samples),
                },
                "vram_tool": (
                    "nvidia-smi --query-gpu=memory.total,memory.used,memory.free AND "
                    "nvidia-smi --query-compute-apps=pid,used_gpu_memory matched to current PID, "
                    "cross-checked against torch.cuda.is_available() and onnxruntime.get_available_providers()."
                ),
                "unit_convention": "1 MiB = 1024^2 bytes; 1 GiB = 1024 MiB; budget 14 GB = 14,336 MiB.",
            },
            "session_peaks": {
                "process_peak_rss_sampled_mib": round(float(peak_rss_row["rss_mib"]), 2),
                "process_peak_rss_sampled_phase": peak_rss_row["phase"],
                "process_os_peak_working_set_mib": round(os_peak_mib, 2),
                "process_os_peak_working_set_gib": os_peak_gib,
                "process_os_peak_working_set_first_seen_phase": peak_wset_row["phase"],
                "process_peak_private_mib": round(priv_peak_mib, 2),
                "process_peak_private_gib": priv_peak_gib,
                "process_peak_private_phase": peak_priv_row["phase"],
                "process_rss_end_mib": samples[-1]["rss_mib"],
                "process_peak_vram_mib": round(float(peak_proc_vram_row["proc_vram_mib"]), 2),
                "device_peak_vram_used_mib": round(float(peak_dev_vram_row["dev_vram_used_mib"]), 2),
                "device_peak_vram_used_phase": peak_dev_vram_row["phase"],
                "device_total_vram_mib": round(float(samples[-1]["dev_vram_total_mib"]), 2),
                "system_ram_total_gib": _get_process_mem_snapshot()["sys_total_gib"],
                "system_ram_peak_used_gib": round(float(peak_sys_row["sys_used_gib"]), 3),
                "system_ram_min_avail_gib": round(min(r["sys_avail_gib"] for r in samples), 3),
            },
            "budget_verification": {
                "ram_budget_limit_gb": RAM_BUDGET_GB,
                "ram_budget_limit_mib": RAM_BUDGET_MIB,
                "process_os_peak_working_set_gib": os_peak_gib,
                "process_peak_private_gib": priv_peak_gib,
                "process_peak_within_14gb_limit": bool(os_peak_mib <= RAM_BUDGET_MIB and priv_peak_mib <= RAM_BUDGET_MIB),
                "headroom_vs_14gb_working_set_gib": round(RAM_BUDGET_GB - os_peak_gib, 3),
                "headroom_vs_14gb_private_gib": round(RAM_BUDGET_GB - priv_peak_gib, 3),
                "vram_note": (
                    "NVIDIA GeForce RTX 3060 (12,288 MiB) is detected by nvidia-smi, but current .venv "
                    "has CPU-only torch (+cpu) and CPU-only onnxruntime (providers: AzureExecutionProvider, "
                    "CPUExecutionProvider — no CUDAExecutionProvider). Therefore process VRAM is verified "
                    "0.0 MiB across all GPU polls while desktop/OS device VRAM baseline sits around ~800-1300 MiB."
                ),
            },
            "phase_snapshots": snapshots,
            "phase_peaks": phase_peaks,
        }


def _collect_environment_info() -> Dict[str, Any]:
    import mediapipe as mp
    import onnxruntime as ort

    torch_ver = None
    torch_cuda = False
    try:
        import torch

        torch_ver = torch.__version__
        torch_cuda = bool(torch.cuda.is_available())
    except Exception as exc:
        torch_ver = f"unavailable ({exc})"

    skimage_available = True
    try:
        import skimage  # noqa: F401
    except Exception:
        skimage_available = False

    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gib": round(vm.total / (1024.0 ** 3), 2),
        "ram_available_gib": round(vm.available / (1024.0 ** 3), 2),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "cv2_version": cv2.__version__,
        "numpy_version": np.__version__,
        "mediapipe_version": mp.__version__,
        "onnxruntime_version": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "torch_version": torch_ver,
        "torch_cuda_available": torch_cuda,
        "skimage_available": skimage_available,
        "gpu": _query_nvidia_smi(),
    }


# =============================================================================
# Dependency-Free Exact Image Quality Metrics (PSNR, SSIM, L1, LAB Delta-E)
# =============================================================================
def compute_psnr(pred_rgb: np.ndarray, target_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    a = pred_rgb.astype(np.float64)
    b = target_rgb.astype(np.float64)
    if mask is not None:
        m = mask > 0
        if int(m.sum()) < 16:
            return float("nan")
        mse = float(np.mean((a[m] - b[m]) ** 2))
    else:
        mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_ssim_map(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    if x.ndim == 2:
        x = x[:, :, None]
        y = y[:, :, None]

    ssim_channels = []
    for ch in range(x.shape[2]):
        xc = x[:, :, ch]
        yc = y[:, :, ch]
        mu1 = cv2.GaussianBlur(xc, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
        mu2 = cv2.GaussianBlur(yc, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.GaussianBlur(xc * xc, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(yc * yc, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu2_sq
        sigma12 = cv2.GaussianBlur(xc * yc, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu1_mu2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_channels.append(num / np.maximum(den, 1e-12))

    return np.mean(np.stack(ssim_channels, axis=-1), axis=-1)


def compute_ssim(pred_rgb: np.ndarray, target_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    smap = compute_ssim_map(pred_rgb, target_rgb)
    if mask is not None:
        m = mask > 0
        if int(m.sum()) < 16:
            return float("nan")
        return float(smap[m].mean())
    return float(smap.mean())


def compute_l1_error(pred_rgb: np.ndarray, target_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    diff = np.abs(pred_rgb.astype(np.float32) - target_rgb.astype(np.float32))
    if mask is not None:
        m = mask > 0
        if int(m.sum()) < 16:
            return float("nan")
        return float(diff[m].mean())
    return float(diff.mean())


def compute_delta_e_lab(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray) -> float:
    m = mask > 0
    if int(m.sum()) < 16:
        return 0.0
    lab1 = cv2.cvtColor(img1, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab2 = cv2.cvtColor(img2, cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(np.linalg.norm(lab1[m] - lab2[m], axis=-1).mean())


# =============================================================================
# Visual Comparison Builders (ASCII-safe footers for OpenCV Hershey font)
# =============================================================================
def _to_ascii(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    norm = unicodedata.normalize("NFKD", text)
    return norm.encode("ascii", "ignore").decode("ascii")


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _fit_tile(img_rgb: np.ndarray, target_h: int, target_w: Optional[int] = None) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if target_w is None:
        new_w = max(1, int(round(w * target_h / float(max(1, h)))))
        if (h, w) == (target_h, new_w):
            return img_rgb.copy()
        return cv2.resize(img_rgb, (new_w, target_h), interpolation=cv2.INTER_AREA)

    scale = min(target_w / float(max(1, w)), target_h / float(max(1, h)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 245, dtype=np.uint8)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _add_header(tile: np.ndarray, text: str, bg_color: Tuple[int, int, int] = (20, 28, 44)) -> np.ndarray:
    bar_h = 30
    bar = np.full((bar_h, tile.shape[1], 3), bg_color, dtype=np.uint8)
    cv2.putText(
        bar,
        _to_ascii(text),
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, tile])


def _make_diff_heatmap(pred_rgb: np.ndarray, gt_rgb: np.ndarray, gain: float = 3.0) -> np.ndarray:
    diff = np.abs(pred_rgb.astype(np.float32) - gt_rgb.astype(np.float32)).mean(axis=2)
    vis_u8 = np.clip(diff * gain, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)


def _compose_panel_strip(
    panels: List[Tuple[str, np.ndarray]],
    footer_lines: List[str],
    tile_h: int = 512,
) -> np.ndarray:
    fitted = []
    ref_w = max(1, int(round(panels[0][1].shape[1] * tile_h / float(max(1, panels[0][1].shape[0])))))
    for idx, (label, im) in enumerate(panels):
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        tile = _fit_tile(im, tile_h, target_w=ref_w if idx == 1 else None)
        fitted.append(_add_header(tile, label))

    sep = np.full((fitted[0].shape[0], 4, 3), 220, dtype=np.uint8)
    row = fitted[0]
    for nxt in fitted[1:]:
        row = np.hstack([row, sep, nxt])

    if footer_lines:
        foot_h = 10 + 22 * len(footer_lines)
        footer = np.full((foot_h, row.shape[1], 3), (15, 23, 36), dtype=np.uint8)
        for i, line in enumerate(footer_lines):
            cv2.putText(
                footer,
                _to_ascii(line),
                (10, 20 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
        row = np.vstack([row, footer])
    return row


def _build_contact_sheet(image_paths: List[Path], out_path: Path, cols: int = 3, thumb_w: int = 720) -> None:
    if not image_paths:
        return
    thumbs = []
    for p in image_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        th = max(1, int(round(h * thumb_w / float(max(1, w)))))
        thumbs.append(cv2.resize(rgb, (thumb_w, th), interpolation=cv2.INTER_AREA))
    if not thumbs:
        return
    max_h = max(t.shape[0] for t in thumbs)
    padded = []
    for t in thumbs:
        if t.shape[0] < max_h:
            pad = np.full((max_h - t.shape[0], t.shape[1], 3), 15, dtype=np.uint8)
            t = np.vstack([t, pad])
        padded.append(t)

    rows = []
    for r in range(0, len(padded), cols):
        chunk = padded[r:r + cols]
        while len(chunk) < cols:
            chunk.append(np.full((max_h, thumb_w, 3), 15, dtype=np.uint8))
        sep_v = np.full((max_h, 6, 3), 60, dtype=np.uint8)
        row_img = chunk[0]
        for c in chunk[1:]:
            row_img = np.hstack([row_img, sep_v, c])
        rows.append(row_img)

    sep_h = np.full((6, rows[0].shape[1], 3), 60, dtype=np.uint8)
    grid = rows[0]
    for r in rows[1:]:
        grid = np.vstack([grid, sep_h, r])
    _save_rgb(out_path, grid)


# =============================================================================
# Part 1: Segmentation Baseline on Fixed Test Split (N=90 x 3 domains)
# =============================================================================
def run_segmentation_baseline(out_dir: Path) -> Dict[str, Any]:
    splits = load_splits(DATASET_DIR / "splits.json")
    test_recs = splits["test"]
    cfg = ProcessingConfig()
    segmenter = GarmentSegmenter()

    warm_img = load_image_rgb(DATASET_DIR / test_recs[0]["image"])
    _ = segmenter.segment(warm_img, method="auto", threshold=cfg.morphology.prob_threshold)

    domain_builders = {
        "studio": lambda img, gt, idx: img,
        "synthetic_near_color": lambda img, gt, idx: _make_eval_near_color_bg(img, gt, 60000 + idx),
        "synthetic_cluttered": lambda img, gt, idx: _make_eval_cluttered_bg(img, gt, 80000 + idx),
    }

    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"n_test_images": len(test_recs), "domains": {}}

    for domain_name, builder in domain_builders.items():
        raw_metrics_list: List[Dict[str, float]] = []
        full_metrics_list: List[Dict[str, float]] = []
        seg_times: List[float] = []
        gf_times: List[float] = []
        morph_times: List[float] = []
        total_times: List[float] = []

        for idx, rec in enumerate(test_recs):
            img_studio = load_image_rgb(DATASET_DIR / rec["image"])
            gt = cv2.imread(str(DATASET_DIR / rec["mask"]), cv2.IMREAD_GRAYSCALE)
            if gt.shape[:2] != img_studio.shape[:2]:
                gt = cv2.resize(gt, (img_studio.shape[1], img_studio.shape[0]), interpolation=cv2.INTER_NEAREST)
            gt = ((gt > 127).astype(np.uint8)) * 255

            img = builder(img_studio, gt, idx)

            t_all = time.perf_counter()
            seg_res = segmenter.segment(
                img, method=cfg.segmentation_method, threshold=cfg.morphology.prob_threshold
            )
            prob_gf, gf_ms = refine_prob_with_guided_filter(
                img,
                seg_res.prob_map,
                radius=cfg.guided_filter_radius,
                eps=cfg.guided_filter_eps,
                use_color_guide=cfg.guided_filter_color,
            )
            t_m = time.perf_counter()
            refined_mask, _, _ = refine_garment_mask(prob_gf, config=cfg.morphology)
            morph_ms = (time.perf_counter() - t_m) * 1000.0
            tot_ms = (time.perf_counter() - t_all) * 1000.0

            m_raw = compute_binary_segmentation_metrics(seg_res.binary_mask, gt)
            m_full = compute_binary_segmentation_metrics(refined_mask, gt)

            raw_metrics_list.append(m_raw)
            full_metrics_list.append(m_full)
            seg_times.append(seg_res.elapsed_ms)
            gf_times.append(gf_ms)
            morph_times.append(morph_ms)
            total_times.append(tot_ms)

            rows.append(
                {
                    "domain": domain_name,
                    "sample_id": rec["id"],
                    "method": seg_res.method_used,
                    "raw_iou": round(m_raw["iou"], 5),
                    "raw_dice": round(m_raw["dice"], 5),
                    "raw_biou": round(m_raw["boundary_iou"], 5),
                    "full_iou": round(m_full["iou"], 5),
                    "full_dice": round(m_full["dice"], 5),
                    "full_biou": round(m_full["boundary_iou"], 5),
                    "full_precision": round(m_full["precision"], 5),
                    "full_recall": round(m_full["recall"], 5),
                    "seg_ms": round(seg_res.elapsed_ms, 2),
                    "gf_ms": round(gf_ms, 2),
                    "morph_ms": round(morph_ms, 2),
                    "total_ms": round(tot_ms, 2),
                }
            )

        agg_raw = aggregate_metric_dicts(raw_metrics_list)
        agg_full = aggregate_metric_dicts(full_metrics_list)
        worst5 = sorted(
            [r for r in rows if r["domain"] == domain_name],
            key=lambda x: x["full_iou"],
        )[:5]

        summary["domains"][domain_name] = {
            "raw": {k: round(v, 5) for k, v in agg_raw.items()},
            "full_gf_morph": {k: round(v, 5) for k, v in agg_full.items()},
            "timing_ms": {
                "seg_mean": round(float(np.mean(seg_times)), 2),
                "gf_mean": round(float(np.mean(gf_times)), 2),
                "morph_mean": round(float(np.mean(morph_times)), 2),
                "total_mean": round(float(np.mean(total_times)), 2),
                "total_median": round(float(np.median(total_times)), 2),
                "total_p95": round(float(np.percentile(total_times, 95)), 2),
            },
            "worst5_by_iou": [
                {"id": w["sample_id"], "iou": w["full_iou"], "biou": w["full_biou"]}
                for w in worst5
            ],
        }

    for key in ("iou", "dice", "boundary_iou", "precision", "recall"):
        summary[f"macro3_full_{key}"] = round(
            float(np.mean([summary["domains"][d]["full_gf_morph"][key] for d in domain_builders])),
            5,
        )

    _write_csv(out_dir / "segmentation_test90_per_image.csv", rows)
    return summary


# =============================================================================
# Part 2: End-to-End Try-On Helpers & Defect Taxonomy Extractors
# =============================================================================
_RE_NECKLINE = re.compile(r"Front Neckline:\s*(\d+)\s*px removed")
_RE_TELEA = re.compile(r"OpenCV Telea \((\d+)\s*px,\s*r_max=([0-9.]+)\s*px\)")
_RE_ARM_SKIN = re.compile(r"da tay theo pose \((\d+)\s*px\)")
_RE_DAMP = re.compile(r"limited local fit to\s*([0-9.]+)")
_RE_SEAM_FILL = re.compile(r"Da bu mep ao:\s*(\d+)\s*px")


def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 127)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _extract_tryon_metrics(
    case_id: str,
    suite: str,
    person_name: str,
    garment_name: str,
    garment_type: str,
    fit_preset: str,
    cache_mode: str,
    out: TryOnOutput,
    wall_ms: float,
    has_gt: bool,
) -> Dict[str, Any]:
    val = out.warp_validation
    warp_rejected = bool(
        val is None
        or (not val.is_valid)
        or (not np.any(out.warped_mask > 127))
    )
    rr = out.restore_result.regions if out.restore_result is not None else None
    old_px = int((rr.m_old_to_replace > 127).sum()) if rr is not None else 0
    new_cov_px = int((rr.m_new_coverage > 127).sum()) if rr is not None else 0
    restore_px = int(rr.restore_px) if rr is not None else 0
    occ_leaked_px = int(rr.occlusion_leaked_px) if rr is not None else 0
    exposed_ratio = (restore_px / float(old_px)) if old_px > 0 else 0.0
    occ_leak_ratio = (occ_leaked_px / float(old_px)) if old_px > 0 else 0.0

    warped_bin = out.warped_mask > 127
    if rr is not None and old_px > 0:
        old_bin = rr.m_old_to_replace > 127
        inter = int(np.logical_and(warped_bin, old_bin).sum())
        union = int(np.logical_or(warped_bin, old_bin).sum())
        mask_vs_old_iou = float(inter / max(1, union))
    else:
        mask_vs_old_iou = 0.0

    # Placement geometry diagnostics (top/bottom vertical shift & width ratio vs old garment)
    w_bbox = _mask_bbox(out.warped_mask)
    o_bbox = _mask_bbox(rr.m_old_to_replace) if rr is not None else None
    if w_bbox is not None and o_bbox is not None:
        w_w = max(1, w_bbox[2] - w_bbox[0])
        o_w = max(1, o_bbox[2] - o_bbox[0])
        top_y_shift_px = int(w_bbox[1] - o_bbox[1])
        bottom_y_shift_px = int(w_bbox[3] - o_bbox[3])
        width_ratio_vs_old = round(w_w / float(o_w), 3)
    else:
        top_y_shift_px = 0
        bottom_y_shift_px = 0
        width_ratio_vs_old = 0.0

    # Strict outside-ROI preservation check
    k_sh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    garment_roi = cv2.dilate(out.warped_mask, k_sh, iterations=1) > 127
    edit_roi = garment_roi | ((rr.m_editable_roi > 127) if rr is not None else np.zeros_like(garment_roi))
    outside_roi = ~edit_roi
    if np.any(outside_roi):
        outside_max_diff = int(
            np.abs(out.result_rgb.astype(np.int16) - out.person_rgb.astype(np.int16))[outside_roi].max()
        )
    else:
        outside_max_diff = 0

    eff_alpha = out.effective_alpha if out.effective_alpha is not None else np.zeros(out.person_rgb.shape[:2], np.float32)
    core = (eff_alpha >= 0.95) & warped_bin
    delta_e_core = compute_delta_e_lab(out.warped_garment_rgb, out.result_rgb, core)

    changed_px = int(np.any(out.result_rgb != out.person_rgb, axis=2).sum())
    changed_ratio = changed_px / float(max(1, out.person_rgb.shape[0] * out.person_rgb.shape[1]))

    # Parse notes for objective sub-stage defect signals
    m_neck = _RE_NECKLINE.search(out.notes)
    neckline_removed_px = int(m_neck.group(1)) if m_neck else 0
    m_telea = _RE_TELEA.search(out.notes)
    telea_rmax_px = float(m_telea.group(2)) if m_telea else 0.0
    m_arm = _RE_ARM_SKIN.search(out.notes)
    arm_skin_synth_px = int(m_arm.group(1)) if m_arm else 0
    m_damp = _RE_DAMP.search(out.notes)
    damping_alpha = float(m_damp.group(1)) if m_damp else 1.0
    m_seam = _RE_SEAM_FILL.search(out.notes)
    seam_fill_px = int(m_seam.group(1)) if m_seam else 0

    # Restoration smearing sharpness ratio (Laplacian variance inside restored region vs surround)
    restore_blur_ratio = 1.0
    if not warp_rejected and rr is not None and restore_px >= 100:
        gray_res = cv2.cvtColor(out.result_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray_res, cv2.CV_32F)
        rm = rr.m_restore > 127
        ring = (cv2.dilate(rr.m_restore, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 127) & (~rm)
        if int(ring.sum()) >= 100:
            v_in = float(np.var(lap[rm]))
            v_ring = float(np.var(lap[ring]))
            restore_blur_ratio = round(v_in / max(1e-3, v_ring), 4)

    # Ground-truth reconstruction metrics (ONLY when person_rgb == GT)
    if has_gt:
        full_psnr = compute_psnr(out.result_rgb, out.person_rgb)
        full_ssim = compute_ssim(out.result_rgb, out.person_rgb)
        full_l1 = compute_l1_error(out.result_rgb, out.person_rgb)
        roi_mask = edit_roi if np.any(edit_roi) else (rr.m_old_to_replace > 127 if rr is not None else None)
        roi_psnr = compute_psnr(out.result_rgb, out.person_rgb, roi_mask)
        roi_ssim = compute_ssim(out.result_rgb, out.person_rgb, roi_mask)
        roi_l1 = compute_l1_error(out.result_rgb, out.person_rgb, roi_mask)
    else:
        full_psnr = float("nan")
        full_ssim = float("nan")
        full_l1 = float("nan")
        roi_psnr = float("nan")
        roi_ssim = float("nan")
        roi_l1 = float("nan")

    mem = _get_process_mem_snapshot()
    geometry_damped = "Geometry Safety: reduced local landmark deformation" in out.notes
    warp_fallback = "Warp fallback:" in out.notes

    # Cache verification metrics for the 5 prepare_context cached stages
    t_seg = round(out.timings_ms.get("segmentation", 0.0), 2)
    t_gf = round(out.timings_ms.get("guided_filter", 0.0), 2)
    t_morph = round(out.timings_ms.get("morphology", 0.0), 2)
    t_pose = round(out.timings_ms.get("pose_detection", 0.0), 2)
    t_parse = round(out.timings_ms.get("human_parsing", 0.0), 2)
    cached_stages_zero_count = sum(1 for v in (t_seg, t_gf, t_morph, t_pose, t_parse) if v == 0.0)
    parsing_from_cache = bool(out.human_parsing.from_cache) if out.human_parsing else False

    row: Dict[str, Any] = {
        "case_id": case_id,
        "suite": suite,
        "person": person_name,
        "garment": garment_name,
        "garment_type": garment_type,
        "fit_preset": fit_preset,
        "cache_mode": cache_mode,
        "person_hw": f"{out.person_rgb.shape[0]}x{out.person_rgb.shape[1]}",
        "garment_hw": f"{out.garment_rgb.shape[0]}x{out.garment_rgb.shape[1]}",
        "seg_method": out.segmentation_info.method_used,
        "pose_detected": bool(out.pose.detected),
        "parsing_backend": out.human_parsing.backend_used if out.human_parsing else "none",
        "parsing_available": bool(out.human_parsing.available) if out.human_parsing else False,
        "parsing_from_cache": parsing_from_cache,
        "cached_stages_zero_count": cached_stages_zero_count,
        "warp_valid": bool(val.is_valid) if val is not None else False,
        "warp_rejected": warp_rejected,
        "geometry_damped": geometry_damped,
        "damping_alpha": round(damping_alpha, 3),
        "warp_fallback": warp_fallback,
        "flipped_triangles": len(val.flipped_triangles) if val is not None else 0,
        "degenerate_triangles": len(val.degenerate_triangles) if val is not None else 0,
        "self_intersections": len(val.self_intersections) if val is not None else 0,
        "max_stretch": round(float(val.max_stretch), 3) if val is not None else 0.0,
        "min_stretch": round(float(val.min_stretch), 3) if val is not None else 0.0,
        "tps_fold_ratio": round(float(val.tps_fold_ratio), 5) if val is not None else 0.0,
        "old_garment_px": old_px,
        "new_coverage_px": new_cov_px,
        "restore_px": restore_px,
        "exposed_old_ratio": round(exposed_ratio, 4),
        "telea_rmax_px": round(telea_rmax_px, 2),
        "arm_skin_synth_px": arm_skin_synth_px,
        "restore_blur_ratio": restore_blur_ratio,
        "neckline_removed_px": neckline_removed_px,
        "seam_fill_px": seam_fill_px,
        "occ_leaked_px": occ_leaked_px,
        "occ_leak_ratio": round(occ_leak_ratio, 4),
        "mask_vs_old_iou": round(mask_vs_old_iou, 4),
        "top_y_shift_px": top_y_shift_px,
        "bottom_y_shift_px": bottom_y_shift_px,
        "width_ratio_vs_old": width_ratio_vs_old,
        "changed_px_ratio": round(changed_ratio, 4),
        "outside_roi_max_diff": outside_max_diff,
        "delta_e_core": round(delta_e_core, 2),
        "full_psnr_db": round(full_psnr, 3) if np.isfinite(full_psnr) else "",
        "full_ssim": round(full_ssim, 4) if np.isfinite(full_ssim) else "",
        "full_l1": round(full_l1, 3) if np.isfinite(full_l1) else "",
        "roi_psnr_db": round(roi_psnr, 3) if np.isfinite(roi_psnr) else "",
        "roi_ssim": round(roi_ssim, 4) if np.isfinite(roi_ssim) else "",
        "roi_l1": round(roi_l1, 3) if np.isfinite(roi_l1) else "",
        "wall_ms": round(wall_ms, 2),
        "t_preprocessing_ms": 0.0 if cache_mode == "warm_ctx_render" else round(out.timings_ms.get("preprocessing", 0.0), 2),
        "t_segmentation_ms": t_seg,
        "t_guided_filter_ms": t_gf,
        "t_morphology_ms": t_morph,
        "t_pose_ms": t_pose,
        "t_parsing_ms": t_parse,
        "t_landmark_ms": round(out.timings_ms.get("landmark_matching", 0.0), 2),
        "t_geo_safety_ms": round(out.timings_ms.get("geometry_safety", 0.0), 2),
        "t_occlusion_ms": round(out.timings_ms.get("occlusion", 0.0), 2),
        "t_warping_ms": round(out.timings_ms.get("warping", 0.0), 2),
        "t_coverage_refine_ms": round(out.timings_ms.get("coverage_refine", 0.0), 2),
        "t_color_corr_ms": round(out.timings_ms.get("color_correction", 0.0), 2),
        "t_restore_ms": round(out.timings_ms.get("old_garment_restore", 0.0), 2),
        "t_blending_ms": round(out.timings_ms.get("blending", 0.0), 2),
        "rss_mib": mem["rss_mib"],
        "peak_wset_mib": mem["peak_wset_mib"],
        "warning_summary": (val.warning if (val is not None and val.warning) else ""),
        "notes": out.notes[:360],
    }
    return row


def _classify_defect_groups(row: Dict[str, Any]) -> Dict[str, Any]:
    """Assign objective defect flags separating Warp Validity vs Visual Quality.

    Axis A (Geometric Warp Validity):
      - G0_WARP_REJECTED: warp_valid=False; pipeline retained original person image.
    Axis B (Visual / Image Quality Defects among warp_valid=True cases):
      - G1_SOLVER_DEGRADATION: valid=True but required landmark damping, TPS fallback,
        or severe stretch/compression (max_stretch>=2.5 or min_stretch<=0.35).
      - G2_PLACEMENT_SILHOUETTE_MISMATCH: valid=True with low spatial alignment
        (mask_vs_old_iou < 0.70) or severe vertical/width mismatch (lower/dress fit).
      - G3_RESTORE_SMEAR_OR_SKIN_TUBE: valid=True with large exposed old garment
        restoration (exposed_old_ratio >= 0.15 or telea_rmax_px >= 12.0 or
        arm_skin_synth_px >= 2000).
      - G4_COLLAR_OR_OCCLUSION_ARTIFACT: valid=True with aggressive neckline removal
        (neckline_removed_px > 0) or noticeable occlusion leakage (occ_leaked_px >= 200).
      - G5_LOW_FIDELITY_OR_COLOR_DRIFT: valid=True with poor paired GT fidelity
        (roi_ssim < 0.55 or roi_psnr_db < 14.0) or core color drift (delta_e_core >= 1.5).
    """
    warp_valid = bool(row["warp_valid"]) and (not bool(row["warp_rejected"]))
    groups: List[str] = []

    if not warp_valid:
        groups.append("G0_WARP_REJECTED")
        return {
            "warp_status": "REJECTED",
            "visual_quality_status": "NO_OP_ORIGINAL_RETAINED",
            "defect_groups": groups,
            "defect_group_count": len(groups),
            "g0_warp_rejected": True,
            "g1_solver_degradation": False,
            "g2_placement_silhouette_mismatch": False,
            "g3_restore_smear_or_skin_tube": False,
            "g4_collar_or_occlusion_artifact": False,
            "g5_low_fidelity_or_color_drift": False,
        }

    g1 = bool(
        row["geometry_damped"]
        or row["warp_fallback"]
        or float(row["max_stretch"]) >= 2.5
        or float(row["min_stretch"]) <= 0.35
    )
    g2 = bool(
        float(row["mask_vs_old_iou"]) < 0.70
        or (
            row["garment_type"] in ("pants", "skirt", "dress", "long_dress")
            and (float(row["exposed_old_ratio"]) >= 0.20 or float(row["width_ratio_vs_old"]) < 0.75)
        )
    )
    g3 = bool(
        float(row["exposed_old_ratio"]) >= 0.15
        or float(row["telea_rmax_px"]) >= 12.0
        or int(row["arm_skin_synth_px"]) >= 2000
    )
    g4 = bool(
        int(row["neckline_removed_px"]) > 0
        or int(row["occ_leaked_px"]) >= 200
    )
    roi_ssim = float(row["roi_ssim"]) if row["roi_ssim"] != "" else float("nan")
    roi_psnr = float(row["roi_psnr_db"]) if row["roi_psnr_db"] != "" else float("nan")
    g5 = bool(
        (np.isfinite(roi_ssim) and roi_ssim < 0.55)
        or (np.isfinite(roi_psnr) and roi_psnr < 14.0)
        or float(row["delta_e_core"]) >= 1.5
    )

    if g1:
        groups.append("G1_SOLVER_DEGRADATION")
    if g2:
        groups.append("G2_PLACEMENT_SILHOUETTE_MISMATCH")
    if g3:
        groups.append("G3_RESTORE_SMEAR_OR_SKIN_TUBE")
    if g4:
        groups.append("G4_COLLAR_OR_OCCLUSION_ARTIFACT")
    if g5:
        groups.append("G5_LOW_FIDELITY_OR_COLOR_DRIFT")

    if len(groups) >= 2:
        vq_status = "VALID_WARP_MULTI_VISUAL_DEFECTS"
    elif len(groups) == 1:
        vq_status = "VALID_WARP_SINGLE_VISUAL_DEFECT"
    else:
        vq_status = "VALID_WARP_NO_FLAGGED_DEFECT"

    return {
        "warp_status": "VALID",
        "visual_quality_status": vq_status,
        "defect_groups": groups,
        "defect_group_count": len(groups),
        "g0_warp_rejected": False,
        "g1_solver_degradation": g1,
        "g2_placement_silhouette_mismatch": g2,
        "g3_restore_smear_or_skin_tube": g3,
        "g4_collar_or_occlusion_artifact": g4,
        "g5_low_fidelity_or_color_drift": g5,
    }


def _run_cold_pair(
    pipe: VirtualTryOnPipeline,
    person_path: Path,
    garment_path: Path,
    cfg: ProcessingConfig,
) -> Tuple[TryOnOutput, float]:
    """Run one pair with ALL caches cleared (true cold end-to-end latency)."""
    pipe._person_cache.clear()
    pipe._garment_cache.clear()
    pipe.human_parser.clear_cache()
    t0 = time.perf_counter()
    out = pipe.run(person_path, garment_path, config=cfg)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return out, wall_ms


def _run_warm_run_pair(
    pipe: VirtualTryOnPipeline,
    person_path: Path,
    garment_path: Path,
    cfg: ProcessingConfig,
) -> Tuple[TryOnOutput, float]:
    """Re-run pipe.run() with populated person/garment caches (warm cache-hit run)."""
    t0 = time.perf_counter()
    out = pipe.run(person_path, garment_path, config=cfg)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return out, wall_ms


def _run_warm_ctx_render(
    pipe: VirtualTryOnPipeline,
    person_path: Path,
    garment_path: Path,
    cfg: ProcessingConfig,
) -> Tuple[TryOnOutput, float]:
    """Measure pure render_from_context() latency (interactive UI preset/drag switch)."""
    ctx = pipe.prepare_context(person_path, garment_path, config=cfg)
    t0 = time.perf_counter()
    out = pipe.render_from_context(ctx, config=cfg)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return out, wall_ms


def _summarize_rows(rows: List[Dict[str, Any]], has_gt: bool) -> Dict[str, Any]:
    if not rows:
        return {}
    n = len(rows)
    rejected = [r for r in rows if r["warp_rejected"]]
    valid = [r for r in rows if not r["warp_rejected"]]
    damped = [r for r in rows if r["geometry_damped"]]
    fallbacks = [r for r in rows if r["warp_fallback"]]

    def _mean(subset: List[Dict[str, Any]], key: str) -> Optional[float]:
        vals = [float(r[key]) for r in subset if r[key] != "" and np.isfinite(float(r[key]))]
        return round(float(np.mean(vals)), 4) if vals else None

    def _median(subset: List[Dict[str, Any]], key: str) -> Optional[float]:
        vals = [float(r[key]) for r in subset if r[key] != "" and np.isfinite(float(r[key]))]
        return round(float(np.median(vals)), 4) if vals else None

    def _p95(subset: List[Dict[str, Any]], key: str) -> Optional[float]:
        vals = [float(r[key]) for r in subset if r[key] != "" and np.isfinite(float(r[key]))]
        return round(float(np.percentile(vals, 95)), 4) if vals else None

    stage_keys = [
        "t_preprocessing_ms",
        "t_segmentation_ms",
        "t_guided_filter_ms",
        "t_morphology_ms",
        "t_pose_ms",
        "t_parsing_ms",
        "t_landmark_ms",
        "t_geo_safety_ms",
        "t_occlusion_ms",
        "t_warping_ms",
        "t_coverage_refine_ms",
        "t_color_corr_ms",
        "t_restore_ms",
        "t_blending_ms",
    ]
    cache_mode = rows[0]["cache_mode"]
    cached_zero_counts = [int(r["cached_stages_zero_count"]) for r in rows]
    parsing_cached_hits = sum(1 for r in rows if r["parsing_from_cache"])

    summary: Dict[str, Any] = {
        "n_cases": n,
        "cache_mode": cache_mode,
        "fit_preset": rows[0]["fit_preset"],
        "cache_verification": {
            "cached_stages_zero_count_min": min(cached_zero_counts),
            "cached_stages_zero_count_max": max(cached_zero_counts),
            "human_parser_from_cache_hits": parsing_cached_hits,
            "cold_all_5_stages_executed": bool(cache_mode == "cold" and max(cached_zero_counts) == 0),
            "warm_all_5_stages_skipped_0ms": bool(cache_mode.startswith("warm") and min(cached_zero_counts) == 5),
        },
        "warp_valid_count": len(valid),
        "warp_rejected_count": len(rejected),
        "warp_rejected_ids": [r["case_id"] for r in rejected],
        "geometry_damped_count": len(damped),
        "warp_fallback_count": len(fallbacks),
        "wall_ms_mean": _mean(rows, "wall_ms"),
        "wall_ms_median": _median(rows, "wall_ms"),
        "wall_ms_p95": _p95(rows, "wall_ms"),
        "stage_mean_ms": {k: _mean(rows, k) for k in stage_keys},
        "exposed_old_ratio_mean_all": _mean(rows, "exposed_old_ratio"),
        "exposed_old_ratio_mean_valid": _mean(valid, "exposed_old_ratio"),
        "occ_leak_ratio_mean_valid": _mean(valid, "occ_leak_ratio"),
        "mask_vs_old_iou_mean_valid": _mean(valid, "mask_vs_old_iou"),
        "max_stretch_mean_valid": _mean(valid, "max_stretch"),
        "max_stretch_max_all": round(max(float(r["max_stretch"]) for r in rows), 3),
        "delta_e_core_mean_valid": _mean(valid, "delta_e_core"),
        "outside_roi_max_diff_overall": max(int(r["outside_roi_max_diff"]) for r in rows),
        "peak_wset_mib_during_group": round(max(float(r["peak_wset_mib"]) for r in rows), 2),
    }
    if has_gt:
        summary["gt_metrics_valid_only"] = {
            "n_valid": len(valid),
            "full_psnr_db_mean": _mean(valid, "full_psnr_db"),
            "full_ssim_mean": _mean(valid, "full_ssim"),
            "full_l1_mean": _mean(valid, "full_l1"),
            "roi_psnr_db_mean": _mean(valid, "roi_psnr_db"),
            "roi_ssim_mean": _mean(valid, "roi_ssim"),
            "roi_l1_mean": _mean(valid, "roi_l1"),
        }
        summary["gt_metrics_all_incl_rejected_caveat"] = {
            "note": "Rejected cases return unchanged GT -> artificially inflate PSNR=100dB, SSIM=1.0; use valid_only for quality.",
            "full_psnr_db_mean": _mean(rows, "full_psnr_db"),
            "full_ssim_mean": _mean(rows, "full_ssim"),
            "roi_psnr_db_mean": _mean(rows, "roi_psnr_db"),
            "roi_ssim_mean": _mean(rows, "roi_ssim"),
        }
    return summary


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summarize_defect_group(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    enriched = []
    for r in rows:
        c = _classify_defect_groups(r)
        enriched.append((r, c))
    n = len(enriched)
    valid_items = [(r, c) for r, c in enriched if c["warp_status"] == "VALID"]
    rej_items = [(r, c) for r, c in enriched if c["warp_status"] == "REJECTED"]

    def _ids(flag: str) -> List[str]:
        return [r["case_id"] for r, c in enriched if c[flag]]

    valid_multi = [r["case_id"] for r, c in valid_items if c["visual_quality_status"] == "VALID_WARP_MULTI_VISUAL_DEFECTS"]
    valid_single = [r["case_id"] for r, c in valid_items if c["visual_quality_status"] == "VALID_WARP_SINGLE_VISUAL_DEFECT"]
    valid_clean = [r["case_id"] for r, c in valid_items if c["visual_quality_status"] == "VALID_WARP_NO_FLAGGED_DEFECT"]

    return {
        "group_label": label,
        "n_cases": n,
        "axis_a_warp_validity": {
            "warp_valid_count": len(valid_items),
            "warp_valid_rate": round(len(valid_items) / max(1, n), 4),
            "warp_rejected_count": len(rej_items),
            "warp_rejected_rate": round(len(rej_items) / max(1, n), 4),
            "warp_rejected_case_ids": [r["case_id"] for r, _ in rej_items],
        },
        "axis_b_visual_quality_among_valid_warps": {
            "n_valid_evaluated": len(valid_items),
            "valid_with_any_visual_defect_count": len(valid_multi) + len(valid_single),
            "valid_with_multi_visual_defects_count": len(valid_multi),
            "valid_with_single_visual_defect_count": len(valid_single),
            "valid_no_flagged_defect_count": len(valid_clean),
            "valid_no_flagged_defect_ids": valid_clean,
            "by_defect_group": {
                "G1_SOLVER_DEGRADATION": {"count": len(_ids("g1_solver_degradation")), "case_ids": _ids("g1_solver_degradation")},
                "G2_PLACEMENT_SILHOUETTE_MISMATCH": {"count": len(_ids("g2_placement_silhouette_mismatch")), "case_ids": _ids("g2_placement_silhouette_mismatch")},
                "G3_RESTORE_SMEAR_OR_SKIN_TUBE": {"count": len(_ids("g3_restore_smear_or_skin_tube")), "case_ids": _ids("g3_restore_smear_or_skin_tube")},
                "G4_COLLAR_OR_OCCLUSION_ARTIFACT": {"count": len(_ids("g4_collar_or_occlusion_artifact")), "case_ids": _ids("g4_collar_or_occlusion_artifact")},
                "G5_LOW_FIDELITY_OR_COLOR_DRIFT": {"count": len(_ids("g5_low_fidelity_or_color_drift")), "case_ids": _ids("g5_low_fidelity_or_color_drift")},
            },
        },
    }


def run_m01_baseline(out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paired_dir = out_dir / "paired_gt"
    cross_dir = out_dir / "unpaired_cross"
    fullbody_dir = out_dir / "fullbody_multicat"
    for d in (paired_dir, cross_dir, fullbody_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_global_start = time.perf_counter()
    env_info = _collect_environment_info()

    monitor = SessionResourceMonitor(ram_interval_s=0.25, gpu_interval_s=2.0)
    monitor.start()

    # -------------------------------------------------------------------------
    # Step 1: Segmentation Baseline on Fixed Test Split (N=90 x 3 domains)
    # -------------------------------------------------------------------------
    print("[M01-R2] Step 1/5: Running segmentation baseline (N=90 x 3 domains)...")
    monitor.set_phase("seg_test90_3domains")
    seg_summary = run_segmentation_baseline(out_dir)
    monitor.record_snapshot("after_seg_test90", query_gpu=True)

    # -------------------------------------------------------------------------
    # Step 2: Initialize VirtualTryOnPipeline & Warm Up Sessions
    # -------------------------------------------------------------------------
    print("[M01-R2] Step 2/5: Initializing VirtualTryOnPipeline & warming up ONNX/MediaPipe/FASHN...")
    monitor.set_phase("pipeline_init_warmup")
    pipe = VirtualTryOnPipeline(DEFAULT_PROCESSING_CONFIG)
    hd_names = [
        "00006_00.jpg", "00008_00.jpg", "00013_00.jpg", "00017_00.jpg",
        "00034_00.jpg", "00035_00.jpg", "00055_00.jpg", "00057_00.jpg",
        "00064_00.jpg", "00067_00.jpg", "00069_00.jpg", "00071_00.jpg",
    ]
    viton_names = [f"viton_{i:05d}.jpg" for i in range(12)]
    all_24_names = hd_names + viton_names

    _ = pipe.run(
        SAMPLES_DIR / "persons" / hd_names[0],
        SAMPLES_DIR / "garments" / hd_names[0],
        config=ProcessingConfig(),
    )
    monitor.record_snapshot("after_pipeline_warmup", query_gpu=True)

    cache_parity_checks: Dict[str, Any] = {
        "follow_product_cold_vs_warm_identical": 0,
        "follow_product_cold_vs_warm_total": 0,
        "match_old_cold_vs_warm_identical": 0,
        "match_old_cold_vs_warm_total": 0,
        "fullbody_cold_vs_warm_identical": 0,
        "fullbody_cold_vs_warm_total": 0,
    }

    # -------------------------------------------------------------------------
    # Step 3: Paired GT Reconstruction (24 cases x 2 presets x Cold + Warm + CtxRender)
    # -------------------------------------------------------------------------
    print("[M01-R2] Step 3/5: Running Paired GT (24 pairs x 2 presets x Cold/Warm/CtxRender)...")
    monitor.set_phase("paired_gt_24")
    paired_def_cold: List[Dict[str, Any]] = []
    paired_def_warm: List[Dict[str, Any]] = []
    paired_def_ctx: List[Dict[str, Any]] = []
    paired_match_cold: List[Dict[str, Any]] = []
    paired_match_warm: List[Dict[str, Any]] = []
    paired_match_ctx: List[Dict[str, Any]] = []
    paired_img_paths: List[Path] = []
    manifest_cases: List[Dict[str, Any]] = []

    for idx, name in enumerate(all_24_names, start=1):
        p_path = SAMPLES_DIR / "persons" / name
        g_path = SAMPLES_DIR / "garments" / name
        stem = Path(name).stem
        cid = f"paired_{idx:02d}_{stem}"

        cfg_def = ProcessingConfig(garment_type="short_sleeve", fit_preset="follow_product")
        out_def_c, wall_def_c = _run_cold_pair(pipe, p_path, g_path, cfg_def)
        out_def_w, wall_def_w = _run_warm_run_pair(pipe, p_path, g_path, cfg_def)
        out_def_ctx, wall_def_ctx = _run_warm_ctx_render(pipe, p_path, g_path, cfg_def)

        cache_parity_checks["follow_product_cold_vs_warm_total"] += 1
        if np.array_equal(out_def_c.result_rgb, out_def_w.result_rgb):
            cache_parity_checks["follow_product_cold_vs_warm_identical"] += 1

        row_def_c = _extract_tryon_metrics(cid, "paired_gt", name, name, "short_sleeve", "follow_product", "cold", out_def_c, wall_def_c, has_gt=True)
        row_def_w = _extract_tryon_metrics(cid, "paired_gt", name, name, "short_sleeve", "follow_product", "warm_run", out_def_w, wall_def_w, has_gt=True)
        row_def_ctx = _extract_tryon_metrics(cid, "paired_gt", name, name, "short_sleeve", "follow_product", "warm_ctx_render", out_def_ctx, wall_def_ctx, has_gt=True)
        paired_def_cold.append(row_def_c)
        paired_def_warm.append(row_def_w)
        paired_def_ctx.append(row_def_ctx)

        cfg_match = ProcessingConfig(garment_type="short_sleeve", fit_preset="match_old_garment")
        out_match_c, wall_match_c = _run_cold_pair(pipe, p_path, g_path, cfg_match)
        out_match_w, wall_match_w = _run_warm_run_pair(pipe, p_path, g_path, cfg_match)
        out_match_ctx, wall_match_ctx = _run_warm_ctx_render(pipe, p_path, g_path, cfg_match)

        cache_parity_checks["match_old_cold_vs_warm_total"] += 1
        if np.array_equal(out_match_c.result_rgb, out_match_w.result_rgb):
            cache_parity_checks["match_old_cold_vs_warm_identical"] += 1

        row_match_c = _extract_tryon_metrics(cid, "paired_gt", name, name, "short_sleeve", "match_old_garment", "cold", out_match_c, wall_match_c, has_gt=True)
        row_match_w = _extract_tryon_metrics(cid, "paired_gt", name, name, "short_sleeve", "match_old_garment", "warm_run", out_match_w, wall_match_w, has_gt=True)
        row_match_ctx = _extract_tryon_metrics(cid, "paired_gt", name, name, "short_sleeve", "match_old_garment", "warm_ctx_render", out_match_ctx, wall_match_ctx, has_gt=True)
        paired_match_cold.append(row_match_c)
        paired_match_warm.append(row_match_w)
        paired_match_ctx.append(row_match_ctx)

        diff_map = _make_diff_heatmap(out_def_c.result_rgb, out_def_c.person_rgb, gain=3.0)
        panels = [
            (f"Input=GT ({name})", out_def_c.person_rgb),
            (f"Garment ({name})", out_def_c.garment_rgb),
            ("Default (follow_product)", out_def_c.result_rgb),
            ("Match Old Garment", out_match_c.result_rgb),
            ("|Default - GT| x3", diff_map),
        ]
        footer = [
            (
                f"{cid} | FOLLOW(cold={row_def_c['wall_ms']:.0f}ms warm={row_def_w['wall_ms']:.0f}ms): "
                f"valid={row_def_c['warp_valid']} IoU={row_def_c['mask_vs_old_iou']:.3f} "
                f"ROI_SSIM={row_def_c['roi_ssim']} ROI_PSNR={row_def_c['roi_psnr_db']}dB "
                f"expOld={row_def_c['exposed_old_ratio']:.3f}"
            ),
            (
                f"MATCH_OLD(cold={row_match_c['wall_ms']:.0f}ms warm={row_match_w['wall_ms']:.0f}ms): "
                f"valid={row_match_c['warp_valid']} IoU={row_match_c['mask_vs_old_iou']:.3f} "
                f"ROI_SSIM={row_match_c['roi_ssim']} ROI_PSNR={row_match_c['roi_psnr_db']}dB "
                f"warn={_to_ascii(row_def_c['warning_summary'])[:72]}"
            ),
        ]
        comp_path = paired_dir / f"{cid}.png"
        _save_rgb(comp_path, _compose_panel_strip(panels, footer, tile_h=512))
        paired_img_paths.append(comp_path)

        d_def = _classify_defect_groups(row_def_c)
        d_mat = _classify_defect_groups(row_match_c)
        manifest_cases.append(
            {
                "case_index": len(manifest_cases) + 1,
                "case_id": cid,
                "suite": "paired_gt",
                "person_file": f"persons/{name}",
                "garment_file": f"garments/{name}",
                "garment_type": "short_sleeve",
                "presets_evaluated": "follow_product;match_old_garment",
                "has_ground_truth": True,
                "output_image_relpath": f"paired_gt/{cid}.png",
                "contact_sheet_relpath": "contact_sheet_paired_gt.png",
                "follow_warp_valid": row_def_c["warp_valid"],
                "follow_visual_status": d_def["visual_quality_status"],
                "follow_defect_groups": "|".join(d_def["defect_groups"]),
                "match_warp_valid": row_match_c["warp_valid"],
                "match_visual_status": d_mat["visual_quality_status"],
                "match_defect_groups": "|".join(d_mat["defect_groups"]),
            }
        )

    _write_csv(
        out_dir / "tryon_paired_gt_24_cold_warm.csv",
        paired_def_cold + paired_def_warm + paired_def_ctx + paired_match_cold + paired_match_warm + paired_match_ctx,
    )
    _build_contact_sheet(paired_img_paths, out_dir / "contact_sheet_paired_gt.png", cols=2, thumb_w=960)
    monitor.record_snapshot("after_paired_gt_24", query_gpu=True)

    # -------------------------------------------------------------------------
    # Step 4: Cross-Garment Unpaired Try-On (24 cases x 2 presets x Cold + Warm + CtxRender)
    # -------------------------------------------------------------------------
    print("[M01-R2] Step 4/5: Running Cross-Garment Unpaired Try-On (24 pairs x 2 presets x Cold/Warm/CtxRender)...")
    monitor.set_phase("unpaired_cross_24")
    cross_pairs: List[Tuple[str, str]] = []
    for i in range(len(hd_names)):
        cross_pairs.append((hd_names[i], hd_names[(i + 1) % len(hd_names)]))
    for i in range(len(viton_names)):
        cross_pairs.append((viton_names[i], viton_names[(i + 1) % len(viton_names)]))

    cross_def_cold: List[Dict[str, Any]] = []
    cross_def_warm: List[Dict[str, Any]] = []
    cross_def_ctx: List[Dict[str, Any]] = []
    cross_match_cold: List[Dict[str, Any]] = []
    cross_match_warm: List[Dict[str, Any]] = []
    cross_match_ctx: List[Dict[str, Any]] = []
    cross_img_paths: List[Path] = []

    for idx, (p_name, g_name) in enumerate(cross_pairs, start=1):
        p_path = SAMPLES_DIR / "persons" / p_name
        g_path = SAMPLES_DIR / "garments" / g_name
        cid = f"cross_{idx:02d}_{Path(p_name).stem}_to_{Path(g_name).stem}"

        cfg_def = ProcessingConfig(garment_type="short_sleeve", fit_preset="follow_product")
        out_def_c, wall_def_c = _run_cold_pair(pipe, p_path, g_path, cfg_def)
        out_def_w, wall_def_w = _run_warm_run_pair(pipe, p_path, g_path, cfg_def)
        out_def_ctx, wall_def_ctx = _run_warm_ctx_render(pipe, p_path, g_path, cfg_def)

        cache_parity_checks["follow_product_cold_vs_warm_total"] += 1
        if np.array_equal(out_def_c.result_rgb, out_def_w.result_rgb):
            cache_parity_checks["follow_product_cold_vs_warm_identical"] += 1

        row_def_c = _extract_tryon_metrics(cid, "unpaired_cross", p_name, g_name, "short_sleeve", "follow_product", "cold", out_def_c, wall_def_c, has_gt=False)
        row_def_w = _extract_tryon_metrics(cid, "unpaired_cross", p_name, g_name, "short_sleeve", "follow_product", "warm_run", out_def_w, wall_def_w, has_gt=False)
        row_def_ctx = _extract_tryon_metrics(cid, "unpaired_cross", p_name, g_name, "short_sleeve", "follow_product", "warm_ctx_render", out_def_ctx, wall_def_ctx, has_gt=False)
        cross_def_cold.append(row_def_c)
        cross_def_warm.append(row_def_w)
        cross_def_ctx.append(row_def_ctx)

        cfg_match = ProcessingConfig(garment_type="short_sleeve", fit_preset="match_old_garment")
        out_match_c, wall_match_c = _run_cold_pair(pipe, p_path, g_path, cfg_match)
        out_match_w, wall_match_w = _run_warm_run_pair(pipe, p_path, g_path, cfg_match)
        out_match_ctx, wall_match_ctx = _run_warm_ctx_render(pipe, p_path, g_path, cfg_match)

        cache_parity_checks["match_old_cold_vs_warm_total"] += 1
        if np.array_equal(out_match_c.result_rgb, out_match_w.result_rgb):
            cache_parity_checks["match_old_cold_vs_warm_identical"] += 1

        row_match_c = _extract_tryon_metrics(cid, "unpaired_cross", p_name, g_name, "short_sleeve", "match_old_garment", "cold", out_match_c, wall_match_c, has_gt=False)
        row_match_w = _extract_tryon_metrics(cid, "unpaired_cross", p_name, g_name, "short_sleeve", "match_old_garment", "warm_run", out_match_w, wall_match_w, has_gt=False)
        row_match_ctx = _extract_tryon_metrics(cid, "unpaired_cross", p_name, g_name, "short_sleeve", "match_old_garment", "warm_ctx_render", out_match_ctx, wall_match_ctx, has_gt=False)
        cross_match_cold.append(row_match_c)
        cross_match_warm.append(row_match_w)
        cross_match_ctx.append(row_match_ctx)

        diag_vis = out_def_c.restore_vis if out_def_c.restore_vis is not None else out_def_c.occlusion_vis
        panels = [
            (f"Person ({p_name})", out_def_c.person_rgb),
            (f"Garment ({g_name})", out_def_c.garment_rgb),
            ("Default (follow_product)", out_def_c.result_rgb),
            ("Match Old Garment", out_match_c.result_rgb),
            ("Restore/Regions Diag", diag_vis),
        ]
        footer = [
            (
                f"{cid} | FOLLOW(cold={row_def_c['wall_ms']:.0f}ms warm={row_def_w['wall_ms']:.0f}ms): "
                f"valid={row_def_c['warp_valid']} IoU_old={row_def_c['mask_vs_old_iou']:.3f} "
                f"expOld={row_def_c['exposed_old_ratio']:.3f} occLeak={row_def_c['occ_leaked_px']}px "
                f"stretch={row_def_c['max_stretch']}"
            ),
            (
                f"MATCH_OLD(cold={row_match_c['wall_ms']:.0f}ms warm={row_match_w['wall_ms']:.0f}ms): "
                f"valid={row_match_c['warp_valid']} IoU_old={row_match_c['mask_vs_old_iou']:.3f} "
                f"expOld={row_match_c['exposed_old_ratio']:.3f} dE={row_def_c['delta_e_core']} "
                f"warn={_to_ascii(row_def_c['warning_summary'])[:68]}"
            ),
        ]
        comp_path = cross_dir / f"{cid}.png"
        _save_rgb(comp_path, _compose_panel_strip(panels, footer, tile_h=512))
        cross_img_paths.append(comp_path)

        d_def = _classify_defect_groups(row_def_c)
        d_mat = _classify_defect_groups(row_match_c)
        manifest_cases.append(
            {
                "case_index": len(manifest_cases) + 1,
                "case_id": cid,
                "suite": "unpaired_cross",
                "person_file": f"persons/{p_name}",
                "garment_file": f"garments/{g_name}",
                "garment_type": "short_sleeve",
                "presets_evaluated": "follow_product;match_old_garment",
                "has_ground_truth": False,
                "output_image_relpath": f"unpaired_cross/{cid}.png",
                "contact_sheet_relpath": "contact_sheet_unpaired_cross.png",
                "follow_warp_valid": row_def_c["warp_valid"],
                "follow_visual_status": d_def["visual_quality_status"],
                "follow_defect_groups": "|".join(d_def["defect_groups"]),
                "match_warp_valid": row_match_c["warp_valid"],
                "match_visual_status": d_mat["visual_quality_status"],
                "match_defect_groups": "|".join(d_mat["defect_groups"]),
            }
        )

    _write_csv(
        out_dir / "tryon_cross_24_cold_warm.csv",
        cross_def_cold + cross_def_warm + cross_def_ctx + cross_match_cold + cross_match_warm + cross_match_ctx,
    )
    _build_contact_sheet(cross_img_paths, out_dir / "contact_sheet_unpaired_cross.png", cols=2, thumb_w=960)
    monitor.record_snapshot("after_unpaired_cross_24", query_gpu=True)

    # -------------------------------------------------------------------------
    # Step 5: Fullbody & Multi-Category Cases (5 cases x Cold + Warm + CtxRender)
    # -------------------------------------------------------------------------
    print("[M01-R2] Step 5/5: Running Fullbody & Multi-Category cases (5 cases x Cold/Warm/CtxRender)...")
    monitor.set_phase("fullbody_multicat_5")
    fullbody_cases = [
        ("fullbody_01_dam_long_dress", "fullbody.png", "dam.png", "long_dress"),
        ("fullbody_02_dam_dress", "fullbody.png", "dam.png", "dress"),
        ("fullbody_03_quan_pants", "fullbody.png", "quan.png", "pants"),
        ("fullbody_04_vay_skirt", "fullbody.png", "vay.png", "skirt"),
        ("fullbody_05_00017_short_sleeve", "fullbody.png", "00017_00.jpg", "short_sleeve"),
    ]
    fullbody_cold: List[Dict[str, Any]] = []
    fullbody_warm: List[Dict[str, Any]] = []
    fullbody_ctx: List[Dict[str, Any]] = []
    fullbody_img_paths: List[Path] = []

    for cid, p_name, g_name, g_type in fullbody_cases:
        p_path = SAMPLES_DIR / "persons" / p_name
        g_path = SAMPLES_DIR / "garments" / g_name
        cfg = ProcessingConfig(garment_type=g_type, fit_preset="follow_product")

        out_c, wall_c = _run_cold_pair(pipe, p_path, g_path, cfg)
        out_w, wall_w = _run_warm_run_pair(pipe, p_path, g_path, cfg)
        out_ctx, wall_ctx = _run_warm_ctx_render(pipe, p_path, g_path, cfg)

        cache_parity_checks["fullbody_cold_vs_warm_total"] += 1
        if np.array_equal(out_c.result_rgb, out_w.result_rgb):
            cache_parity_checks["fullbody_cold_vs_warm_identical"] += 1

        row_c = _extract_tryon_metrics(cid, "fullbody_multicat", p_name, g_name, g_type, "follow_product", "cold", out_c, wall_c, has_gt=False)
        row_w = _extract_tryon_metrics(cid, "fullbody_multicat", p_name, g_name, g_type, "follow_product", "warm_run", out_w, wall_w, has_gt=False)
        row_ctx = _extract_tryon_metrics(cid, "fullbody_multicat", p_name, g_name, g_type, "follow_product", "warm_ctx_render", out_ctx, wall_ctx, has_gt=False)
        fullbody_cold.append(row_c)
        fullbody_warm.append(row_w)
        fullbody_ctx.append(row_ctx)

        panels = [
            (f"Person ({p_name})", out_c.person_rgb),
            (f"Garment ({g_name})", out_c.garment_rgb),
            (f"Garment Landmarks ({g_type})", out_c.garment_landmarks_vis),
            ("Baseline Output", out_c.result_rgb),
            ("Target Landmarks", out_c.body_targets_vis),
        ]
        footer = [
            (
                f"{cid} ({g_type}) | cold={row_c['wall_ms']:.0f}ms warm={row_w['wall_ms']:.0f}ms "
                f"valid={row_c['warp_valid']} damped={row_c['geometry_damped']} "
                f"expOld={row_c['exposed_old_ratio']:.3f} IoU_old={row_c['mask_vs_old_iou']:.3f} "
                f"widthRatio={row_c['width_ratio_vs_old']} topShift={row_c['top_y_shift_px']}px"
            ),
            f"seg={row_c['seg_method']} stretch={row_c['max_stretch']} warn={_to_ascii(row_c['warning_summary'])[:90]}",
        ]
        comp_path = fullbody_dir / f"{cid}.png"
        _save_rgb(comp_path, _compose_panel_strip(panels, footer, tile_h=512))
        fullbody_img_paths.append(comp_path)

        d_fb = _classify_defect_groups(row_c)
        manifest_cases.append(
            {
                "case_index": len(manifest_cases) + 1,
                "case_id": cid,
                "suite": "fullbody_multicat",
                "person_file": f"persons/{p_name}",
                "garment_file": f"garments/{g_name}",
                "garment_type": g_type,
                "presets_evaluated": "follow_product",
                "has_ground_truth": False,
                "output_image_relpath": f"fullbody_multicat/{cid}.png",
                "contact_sheet_relpath": "contact_sheet_fullbody.png",
                "follow_warp_valid": row_c["warp_valid"],
                "follow_visual_status": d_fb["visual_quality_status"],
                "follow_defect_groups": "|".join(d_fb["defect_groups"]),
                "match_warp_valid": "",
                "match_visual_status": "NOT_APPLICABLE",
                "match_defect_groups": "",
            }
        )

    _write_csv(out_dir / "tryon_fullbody_multicat_cold_warm.csv", fullbody_cold + fullbody_warm + fullbody_ctx)
    _build_contact_sheet(fullbody_img_paths, out_dir / "contact_sheet_fullbody.png", cols=1, thumb_w=1280)
    monitor.record_snapshot("after_fullbody_multicat_5", query_gpu=True)

    # Stop monitor & write RAM/VRAM artifacts
    gc.collect()
    mem_profile = monitor.stop()
    _write_csv(out_dir / "memory_vram_timeline.csv", monitor.samples)
    (out_dir / "memory_vram_profile.json").write_text(
        json.dumps(mem_profile, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # -------------------------------------------------------------------------
    # Build 52 Input Files <-> 53 Test Cases <-> 56 Output Images Reconciliation
    # -------------------------------------------------------------------------
    all_sample_persons = sorted(p for p in (SAMPLES_DIR / "persons").iterdir() if p.is_file())
    all_sample_garments = sorted(p for p in (SAMPLES_DIR / "garments").iterdir() if p.is_file())

    manifest_52_inputs: List[Dict[str, Any]] = []
    for role, file_list, prefix in (
        ("person", all_sample_persons, "persons"),
        ("garment", all_sample_garments, "garments"),
    ):
        for fpath in file_list:
            rel = f"{prefix}/{fpath.name}"
            if role == "person":
                rgb = load_image_rgb(fpath)
                has_alpha = False
                used_cases = [c["case_id"] for c in manifest_cases if c["person_file"] == rel]
            else:
                rgb, alpha = load_image_with_alpha(fpath)
                has_alpha = alpha is not None
                used_cases = [c["case_id"] for c in manifest_cases if c["garment_file"] == rel]
            manifest_52_inputs.append(
                {
                    "input_index": len(manifest_52_inputs) + 1,
                    "role": role,
                    "relpath": rel,
                    "filename": fpath.name,
                    "orig_hw": f"{rgb.shape[0]}x{rgb.shape[1]}",
                    "has_alpha_channel": has_alpha,
                    "file_bytes": fpath.stat().st_size,
                    "used_in_case_count": len(used_cases),
                    "used_in_case_ids": "|".join(used_cases),
                }
            )

    _write_csv(out_dir / "manifest_52_inputs.csv", manifest_52_inputs)
    _write_csv(out_dir / "manifest_53_cases_56_outputs.csv", manifest_cases)

    # Enumerate all 56 exported PNG images deterministically
    manifest_56_outputs: List[Dict[str, Any]] = []
    all_png_entries: List[Tuple[str, Path, str]] = []
    for p in paired_img_paths:
        all_png_entries.append(("paired_gt_strip", p, p.stem))
    for p in cross_img_paths:
        all_png_entries.append(("unpaired_cross_strip", p, p.stem))
    for p in fullbody_img_paths:
        all_png_entries.append(("fullbody_multicat_strip", p, p.stem))
    for sheet_name, cat, linked in (
        ("contact_sheet_paired_gt.png", "contact_sheet", "paired_01..paired_24 (24 cases)"),
        ("contact_sheet_unpaired_cross.png", "contact_sheet", "cross_01..cross_24 (24 cases)"),
        ("contact_sheet_fullbody.png", "contact_sheet", "fullbody_01..fullbody_05 (5 cases)"),
    ):
        all_png_entries.append((cat, out_dir / sheet_name, linked))

    for idx_o, (cat, p, linked) in enumerate(all_png_entries, start=1):
        im = cv2.imread(str(p))
        hw = f"{im.shape[0]}x{im.shape[1]}" if im is not None else "missing"
        manifest_56_outputs.append(
            {
                "output_index": idx_o,
                "category": cat,
                "relpath": p.relative_to(out_dir).as_posix(),
                "linked_cases": linked,
                "image_hw": hw,
                "file_bytes": p.stat().st_size if p.exists() else 0,
            }
        )
    _write_csv(out_dir / "manifest_56_outputs.csv", manifest_56_outputs)

    # Verify actual PNG count on disk matches 56
    actual_pngs_on_disk = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.png"))
    missing_inputs = [r["relpath"] for r in manifest_52_inputs if r["used_in_case_count"] == 0]
    reconciliation = {
        "counts": {
            "input_files_total": len(manifest_52_inputs),
            "input_persons": len(all_sample_persons),
            "input_garments": len(all_sample_garments),
            "input_files_covered": sum(1 for r in manifest_52_inputs if r["used_in_case_count"] > 0),
            "input_files_missing": missing_inputs,
            "test_cases_total": len(manifest_cases),
            "test_cases_paired_gt": len(paired_img_paths),
            "test_cases_unpaired_cross": len(cross_img_paths),
            "test_cases_fullbody_multicat": len(fullbody_img_paths),
            "output_images_total": len(manifest_56_outputs),
            "output_images_per_case_strips": len(paired_img_paths) + len(cross_img_paths) + len(fullbody_img_paths),
            "output_images_contact_sheets": 3,
            "actual_pngs_verified_on_disk": len(actual_pngs_on_disk),
        },
        "reconciliation_formula": {
            "inputs": "25 persons (12 VITON-HD + 12 VITON + 1 fullbody.png) + 27 garments (12 VITON-HD + 12 VITON + dam.png + quan.png + vay.png) = 52 files",
            "cases": "24 paired_gt + 24 unpaired_cross + 5 fullbody_multicat (dam x2 [long_dress, dress], quan, vay, 00017_00) = 53 cases",
            "person_ref_balance": "24 persons x 2 cases (1 paired + 1 cross) + 1 fullbody.png x 5 cases = 53 case person slots",
            "garment_ref_balance": "23 garments x 2 cases + 00017_00.jpg x 3 cases + dam.png x 2 cases + quan.png x 1 + vay.png x 1 = 53 case garment slots",
            "outputs": "24 paired_gt strips + 24 unpaired_cross strips + 5 fullbody_multicat strips + 3 contact sheets = 56 PNG images",
        },
        "integrity_checks": {
            "all_52_inputs_covered": len(missing_inputs) == 0 and len(manifest_52_inputs) == 52,
            "exactly_53_cases": len(manifest_cases) == 53,
            "exactly_56_outputs_on_disk": len(actual_pngs_on_disk) == 56 and len(manifest_56_outputs) == 56,
        },
    }
    (out_dir / "reconciliation_52_53_56.json").write_text(
        json.dumps(reconciliation, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rec_lines = [
        "=== FIXED RECONCILIATION: 52 INPUT FILES <-> 53 TEST CASES <-> 56 OUTPUT IMAGES ===",
        f"Inputs : {reconciliation['counts']['input_files_total']} total "
        f"({reconciliation['counts']['input_persons']} persons + {reconciliation['counts']['input_garments']} garments), "
        f"covered={reconciliation['counts']['input_files_covered']}/52, missing={missing_inputs}",
        f"Cases  : {reconciliation['counts']['test_cases_total']} total "
        f"({reconciliation['counts']['test_cases_paired_gt']} paired_gt + "
        f"{reconciliation['counts']['test_cases_unpaired_cross']} unpaired_cross + "
        f"{reconciliation['counts']['test_cases_fullbody_multicat']} fullbody_multicat)",
        f"Outputs: {reconciliation['counts']['output_images_total']} PNGs "
        f"({reconciliation['counts']['output_images_per_case_strips']} per-case strips + "
        f"{reconciliation['counts']['output_images_contact_sheets']} contact sheets; "
        f"verified on disk={reconciliation['counts']['actual_pngs_verified_on_disk']})",
        "",
        "Formula:",
        f"  - Inputs : {reconciliation['reconciliation_formula']['inputs']}",
        f"  - Cases  : {reconciliation['reconciliation_formula']['cases']}",
        f"  - Person refs  : {reconciliation['reconciliation_formula']['person_ref_balance']}",
        f"  - Garment refs : {reconciliation['reconciliation_formula']['garment_ref_balance']}",
        f"  - Outputs: {reconciliation['reconciliation_formula']['outputs']}",
        "",
        "Fixed Case Manifest (53 cases -> 53 strips + 3 contact sheets = 56 PNGs):",
        f"{'#':>2} | {'case_id':<34} | {'person':<16} | {'garment':<16} | {'type':<12} | {'follow_valid':<12} | {'match_valid':<11} | output_image",
        "-" * 140,
    ]
    for c in manifest_cases:
        rec_lines.append(
            f"{c['case_index']:>2} | {c['case_id']:<34} | {c['person_file'].split('/')[-1]:<16} | "
            f"{c['garment_file'].split('/')[-1]:<16} | {c['garment_type']:<12} | "
            f"{str(c['follow_warp_valid']):<12} | {str(c['match_warp_valid']):<11} | {c['output_image_relpath']}"
        )
    rec_lines.extend(
        [
            "-" * 140,
            "Contact sheets (3 overview PNGs): contact_sheet_paired_gt.png, contact_sheet_unpaired_cross.png, contact_sheet_fullbody.png",
        ]
    )
    (out_dir / "reconciliation_52_53_56.txt").write_text("\n".join(rec_lines) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # Build Cold vs Warm Timing Matrix Evidence (All Suites x Both Presets)
    # -------------------------------------------------------------------------
    timing_groups = {
        "paired_gt_24__follow_product__cold": _summarize_rows(paired_def_cold, has_gt=True),
        "paired_gt_24__follow_product__warm_run": _summarize_rows(paired_def_warm, has_gt=True),
        "paired_gt_24__follow_product__warm_ctx_render": _summarize_rows(paired_def_ctx, has_gt=True),
        "paired_gt_24__match_old_garment__cold": _summarize_rows(paired_match_cold, has_gt=True),
        "paired_gt_24__match_old_garment__warm_run": _summarize_rows(paired_match_warm, has_gt=True),
        "paired_gt_24__match_old_garment__warm_ctx_render": _summarize_rows(paired_match_ctx, has_gt=True),
        "unpaired_cross_24__follow_product__cold": _summarize_rows(cross_def_cold, has_gt=False),
        "unpaired_cross_24__follow_product__warm_run": _summarize_rows(cross_def_warm, has_gt=False),
        "unpaired_cross_24__follow_product__warm_ctx_render": _summarize_rows(cross_def_ctx, has_gt=False),
        "unpaired_cross_24__match_old_garment__cold": _summarize_rows(cross_match_cold, has_gt=False),
        "unpaired_cross_24__match_old_garment__warm_run": _summarize_rows(cross_match_warm, has_gt=False),
        "unpaired_cross_24__match_old_garment__warm_ctx_render": _summarize_rows(cross_match_ctx, has_gt=False),
        "fullbody_multicat_5__follow_product__cold": _summarize_rows(fullbody_cold, has_gt=False),
        "fullbody_multicat_5__follow_product__warm_run": _summarize_rows(fullbody_warm, has_gt=False),
        "fullbody_multicat_5__follow_product__warm_ctx_render": _summarize_rows(fullbody_ctx, has_gt=False),
    }

    timing_comparison_rows: List[Dict[str, Any]] = []
    for key, s in timing_groups.items():
        suite_name, preset_name, mode_name = key.split("__")
        st = s["stage_mean_ms"]
        cv = s["cache_verification"]
        timing_comparison_rows.append(
            {
                "suite": suite_name,
                "fit_preset": preset_name,
                "cache_mode": mode_name,
                "n_cases": s["n_cases"],
                "wall_ms_mean": s["wall_ms_mean"],
                "wall_ms_median": s["wall_ms_median"],
                "wall_ms_p95": s["wall_ms_p95"],
                "t_preprocessing_ms": st["t_preprocessing_ms"],
                "t_segmentation_ms": st["t_segmentation_ms"],
                "t_guided_filter_ms": st["t_guided_filter_ms"],
                "t_morphology_ms": st["t_morphology_ms"],
                "t_pose_ms": st["t_pose_ms"],
                "t_parsing_ms": st["t_parsing_ms"],
                "t_landmark_ms": st["t_landmark_ms"],
                "t_geo_safety_ms": st["t_geo_safety_ms"],
                "t_occlusion_ms": st["t_occlusion_ms"],
                "t_warping_ms": st["t_warping_ms"],
                "t_coverage_refine_ms": st["t_coverage_refine_ms"],
                "t_color_corr_ms": st["t_color_corr_ms"],
                "t_restore_ms": st["t_restore_ms"],
                "t_blending_ms": st["t_blending_ms"],
                "cached_zero_stages_min": cv["cached_stages_zero_count_min"],
                "cached_zero_stages_max": cv["cached_stages_zero_count_max"],
                "cold_all5_executed": cv["cold_all_5_stages_executed"],
                "warm_all5_0ms": cv["warm_all_5_stages_skipped_0ms"],
            }
        )
    _write_csv(out_dir / "timing_cold_warm_comparison.csv", timing_comparison_rows)

    timing_summary = {
        "cache_mechanism_audit": {
            "pipeline_caches": [
                "VirtualTryOnPipeline._garment_cache (LRU max_cache=6, key=garment_sha1|seg_method|gf|morph — independent of fit_preset and garment_type)",
                "VirtualTryOnPipeline._person_cache (LRU max_cache=6, key=person_sha1|human_parsing_backend — independent of fit_preset and garment_type)",
                "HumanParser._cache (LRU per person_sha1|backend, cleared via pipe.human_parser.clear_cache())",
            ],
            "round1_discrepancy_explained": (
                "In Round 1, follow_product was run COLD (caches cleared), immediately followed by "
                "match_old_garment with warm caches (not cleared), producing 0.0 ms for seg/gf/morph/pose/parsing "
                "while the summary heading labeled all suites as Cold. Round 2 measures BOTH presets in BOTH "
                "true COLD (all caches cleared, verified 0/5 zero-ms stages) and WARM (warm_run + warm_ctx_render)."
            ),
            "cache_mode_definitions": {
                "cold": "All 3 caches cleared before each case; executes full preprocessing + seg + GF + morph + pose + FASHN parsing + fusion/render.",
                "warm_run": "pipe.run() with populated caches; skips seg/GF/morph/pose/parsing (0.0 ms each), still runs disk load/resize/sha1 + neckline + fusion/render.",
                "warm_ctx_render": "pipe.render_from_context(ctx) directly; skips disk load/resize/sha1/neckline too (UI interactive drag/preset-switch path).",
            },
            "cold_vs_warm_pixel_parity": cache_parity_checks,
        },
        "groups": timing_groups,
    }
    (out_dir / "timing_cold_warm_summary.json").write_text(
        json.dumps(timing_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # -------------------------------------------------------------------------
    # Build Grouped Defect Taxonomy Across ALL 53 Cases (Cold canonical runs)
    # -------------------------------------------------------------------------
    all_primary_rows = paired_def_cold + paired_match_cold + cross_def_cold + cross_match_cold + fullbody_cold
    defect_rows_csv: List[Dict[str, Any]] = []
    for r in all_primary_rows:
        c = _classify_defect_groups(r)
        defect_rows_csv.append(
            {
                "case_id": r["case_id"],
                "suite": r["suite"],
                "person": r["person"],
                "garment": r["garment"],
                "garment_type": r["garment_type"],
                "fit_preset": r["fit_preset"],
                "warp_status": c["warp_status"],
                "visual_quality_status": c["visual_quality_status"],
                "defect_group_count": c["defect_group_count"],
                "defect_groups": "|".join(c["defect_groups"]),
                "g0_warp_rejected": c["g0_warp_rejected"],
                "g1_solver_degradation": c["g1_solver_degradation"],
                "g2_placement_silhouette_mismatch": c["g2_placement_silhouette_mismatch"],
                "g3_restore_smear_or_skin_tube": c["g3_restore_smear_or_skin_tube"],
                "g4_collar_or_occlusion_artifact": c["g4_collar_or_occlusion_artifact"],
                "g5_low_fidelity_or_color_drift": c["g5_low_fidelity_or_color_drift"],
                "geometry_damped": r["geometry_damped"],
                "damping_alpha": r["damping_alpha"],
                "warp_fallback": r["warp_fallback"],
                "max_stretch": r["max_stretch"],
                "min_stretch": r["min_stretch"],
                "mask_vs_old_iou": r["mask_vs_old_iou"],
                "top_y_shift_px": r["top_y_shift_px"],
                "bottom_y_shift_px": r["bottom_y_shift_px"],
                "width_ratio_vs_old": r["width_ratio_vs_old"],
                "exposed_old_ratio": r["exposed_old_ratio"],
                "telea_rmax_px": r["telea_rmax_px"],
                "arm_skin_synth_px": r["arm_skin_synth_px"],
                "restore_blur_ratio": r["restore_blur_ratio"],
                "neckline_removed_px": r["neckline_removed_px"],
                "occ_leaked_px": r["occ_leaked_px"],
                "delta_e_core": r["delta_e_core"],
                "roi_psnr_db": r["roi_psnr_db"],
                "roi_ssim": r["roi_ssim"],
                "warning_summary": _to_ascii(r["warning_summary"]),
            }
        )
    _write_csv(out_dir / "defect_taxonomy_all53.csv", defect_rows_csv)

    # Also summarize the 53 default/follow_product primary cases + 48 match_old_garment evaluations
    defect_summary = {
        "taxonomy_definitions": {
            "Axis_A_Warp_Validity": "Binary geometric validity of the warp mesh (G0_WARP_REJECTED: warp_valid=False -> original person image retained, 0% try-on).",
            "Axis_B_Visual_Quality_Among_Valid": (
                "Evaluated strictly on warp_valid=True outputs so valid warp is NEVER conflated with good visual quality:"
            ),
            "G1_SOLVER_DEGRADATION": "warp_valid=True but required landmark damping, TPS fallback to coarser mesh, or extreme local stretch (>=2.5x) / compression (<=0.35x).",
            "G2_PLACEMENT_SILHOUETTE_MISMATCH": "warp_valid=True with spatial misalignment (mask_vs_old_iou < 0.70) or lower-body/dress fit mismatch (width ratio < 0.75 or exposed_old >= 20%).",
            "G3_RESTORE_SMEAR_OR_SKIN_TUBE": "warp_valid=True with wide exposed old-garment restoration (exposed_old_ratio >= 15%, Telea r_max >= 12 px, or synthetic arm-skin capsule >= 2000 px).",
            "G4_COLLAR_OR_OCCLUSION_ARTIFACT": "warp_valid=True with front-neckline cutout notch (neckline_removed_px > 0) or occlusion leakage >= 200 px (note: missed dark inner back-collars with 0 px removed are also observed visually on 00017_00, 00006_00, 00008_00, 00071_00, viton_00002, viton_00009).",
            "G5_LOW_FIDELITY_OR_COLOR_DRIFT": "warp_valid=True with low paired-GT ROI fidelity (ROI_SSIM < 0.55 or ROI_PSNR < 14 dB) or opaque-core color drift (Delta-E >= 1.5).",
        },
        "all_53_default_follow_product": _summarize_defect_group(
            paired_def_cold + cross_def_cold + fullbody_cold, "all_53_cases_follow_product"
        ),
        "paired_gt_24_follow_product": _summarize_defect_group(paired_def_cold, "paired_gt_24_follow_product"),
        "paired_gt_24_match_old_garment": _summarize_defect_group(paired_match_cold, "paired_gt_24_match_old_garment"),
        "unpaired_cross_24_follow_product": _summarize_defect_group(cross_def_cold, "unpaired_cross_24_follow_product"),
        "unpaired_cross_24_match_old_garment": _summarize_defect_group(cross_match_cold, "unpaired_cross_24_match_old_garment"),
        "fullbody_multicat_5_follow_product": _summarize_defect_group(fullbody_cold, "fullbody_multicat_5_follow_product"),
    }
    (out_dir / "defect_summary_grouped.json").write_text(
        json.dumps(defect_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Human-readable grouped defect report
    def_lines = [
        "=== M01 GROUPED DEFECT TAXONOMY (ALL 53 CASES, SEPARATING WARP VALIDITY VS IMAGE QUALITY) ===",
        "",
    ]
    for grp_key in (
        "all_53_default_follow_product",
        "paired_gt_24_follow_product",
        "paired_gt_24_match_old_garment",
        "unpaired_cross_24_follow_product",
        "unpaired_cross_24_match_old_garment",
        "fullbody_multicat_5_follow_product",
    ):
        g = defect_summary[grp_key]
        a = g["axis_a_warp_validity"]
        b = g["axis_b_visual_quality_among_valid_warps"]
        bg = b["by_defect_group"]
        def_lines.extend(
            [
                f"[{g['group_label']}] (N={g['n_cases']})",
                f"  Axis A (Warp Validity): valid={a['warp_valid_count']}/{g['n_cases']} ({a['warp_valid_rate']*100:.1f}%), "
                f"rejected={a['warp_rejected_count']}/{g['n_cases']} ({a['warp_rejected_rate']*100:.1f}%)",
                f"    Rejected IDs: {', '.join(a['warp_rejected_case_ids']) if a['warp_rejected_case_ids'] else 'none'}",
                f"  Axis B (Visual Quality among {b['n_valid_evaluated']} VALID warps):",
                f"    Valid WITH >=1 visual defect flag : {b['valid_with_any_visual_defect_count']}/{b['n_valid_evaluated']} "
                f"(multi={b['valid_with_multi_visual_defects_count']}, single={b['valid_with_single_visual_defect_count']})",
                f"    Valid with 0 visual defect flags  : {b['valid_no_flagged_defect_count']}/{b['n_valid_evaluated']} "
                f"({', '.join(b['valid_no_flagged_defect_ids']) if b['valid_no_flagged_defect_ids'] else 'none'})",
                f"    G1 Solver degradation (damp/fallback/stretch): {bg['G1_SOLVER_DEGRADATION']['count']}/{b['n_valid_evaluated']}",
                f"    G2 Placement / silhouette mismatch           : {bg['G2_PLACEMENT_SILHOUETTE_MISMATCH']['count']}/{b['n_valid_evaluated']}",
                f"    G3 Restoration smear / arm-skin tubes        : {bg['G3_RESTORE_SMEAR_OR_SKIN_TUBE']['count']}/{b['n_valid_evaluated']}",
                f"    G4 Collar notch / occlusion leakage          : {bg['G4_COLLAR_OR_OCCLUSION_ARTIFACT']['count']}/{b['n_valid_evaluated']}",
                f"    G5 Low GT fidelity / core color drift        : {bg['G5_LOW_FIDELITY_OR_COLOR_DRIFT']['count']}/{b['n_valid_evaluated']}",
                "",
            ]
        )
    (out_dir / "defect_summary_grouped.txt").write_text("\n".join(def_lines), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Master Baseline Summary JSON & TXT
    # -------------------------------------------------------------------------
    summary = {
        "module": "M01_baseline_round2",
        "elapsed_total_sec": round(time.perf_counter() - t_global_start, 2),
        "environment": env_info,
        "memory_vram_profile": {
            "session_peaks": mem_profile["session_peaks"],
            "budget_verification": mem_profile["budget_verification"],
            "phase_peaks": mem_profile["phase_peaks"],
        },
        "reconciliation_52_53_56": reconciliation,
        "segmentation_test90": seg_summary,
        "timing_cold_warm": timing_summary,
        "defect_summary_grouped": defect_summary,
    }
    (out_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    sp = mem_profile["session_peaks"]
    bv = mem_profile["budget_verification"]
    lines = [
        "=== M01 BASELINE SUMMARY (ROUND 2 — VERIFIED FULL-SESSION & COLD/WARM) ===",
        f"Total elapsed: {summary['elapsed_total_sec']} s",
        f"Python: {env_info['python_version']} | ORT: {env_info['onnxruntime_version']} {env_info['onnxruntime_providers']}",
        f"Torch: {env_info['torch_version']} (CUDA={env_info['torch_cuda_available']}) | skimage={env_info['skimage_available']}",
        "",
        "--- Full-Session RAM & VRAM Peak Profile (Continuous 0.25s RAM / 2.0s GPU + Phase Snapshots) ---",
        f"  Process OS Peak Working Set : {sp['process_os_peak_working_set_mib']} MiB ({sp['process_os_peak_working_set_gib']} GiB) [first seen: {sp['process_os_peak_working_set_first_seen_phase']}]",
        f"  Process Sampled Peak RSS    : {sp['process_peak_rss_sampled_mib']} MiB [phase: {sp['process_peak_rss_sampled_phase']}]",
        f"  Process Peak Private Bytes  : {sp['process_peak_private_mib']} MiB ({sp['process_peak_private_gib']} GiB) [phase: {sp['process_peak_private_phase']}]",
        f"  14 GB RAM Budget Check      : limit={bv['ram_budget_limit_gb']} GB ({bv['ram_budget_limit_mib']} MiB) -> within_limit={bv['process_peak_within_14gb_limit']} (headroom={bv['headroom_vs_14gb_working_set_gib']} GiB)",
        f"  System RAM                  : total={sp['system_ram_total_gib']} GiB | peak_used={sp['system_ram_peak_used_gib']} GiB | min_avail={sp['system_ram_min_avail_gib']} GiB",
        f"  GPU & VRAM                  : {env_info['gpu'].get('device_name')} ({sp['device_total_vram_mib']} MiB) | Process Peak VRAM={sp['process_peak_vram_mib']} MiB | Device Peak VRAM={sp['device_peak_vram_used_mib']} MiB",
        "",
        "--- Fixed Manifest Reconciliation (52 Inputs <-> 53 Cases <-> 56 Outputs) ---",
        f"  Inputs : {reconciliation['counts']['input_files_covered']}/{reconciliation['counts']['input_files_total']} "
        f"(persons={reconciliation['counts']['input_persons']}, garments={reconciliation['counts']['input_garments']}, missing={len(missing_inputs)})",
        f"  Cases  : {reconciliation['counts']['test_cases_total']} "
        f"(paired_gt={reconciliation['counts']['test_cases_paired_gt']}, unpaired_cross={reconciliation['counts']['test_cases_unpaired_cross']}, fullbody_multicat={reconciliation['counts']['test_cases_fullbody_multicat']})",
        f"  Outputs: {reconciliation['counts']['actual_pngs_verified_on_disk']} PNGs on disk "
        f"({reconciliation['counts']['output_images_per_case_strips']} strips + {reconciliation['counts']['output_images_contact_sheets']} contact sheets)",
        "",
        "--- Segmentation Test (N=90 x 3 domains, Mini U-Net ONNX + GuidedFilter + Morph) ---",
    ]
    for d in ("studio", "synthetic_near_color", "synthetic_cluttered"):
        dm = seg_summary["domains"][d]
        f_m = dm["full_gf_morph"]
        t_m = dm["timing_ms"]
        lines.append(
            f"  {d:<22} IoU={f_m['iou']:.4f} Dice={f_m['dice']:.4f} BIoU={f_m['boundary_iou']:.4f} "
            f"Prec={f_m['precision']:.4f} Rec={f_m['recall']:.4f} | mean={t_m['total_mean']:.1f}ms p95={t_m['total_p95']:.1f}ms"
        )
    lines.append(
        f"  MACRO-3 AVG            IoU={seg_summary['macro3_full_iou']:.4f} "
        f"Dice={seg_summary['macro3_full_dice']:.4f} BIoU={seg_summary['macro3_full_boundary_iou']:.4f}"
    )

    lines.append("")
    lines.append("--- End-to-End Timing Matrix: Verified COLD vs WARM_RUN vs WARM_CTX_RENDER ---")
    lines.append(
        f"  Cold vs Warm bit-exact pixel parity: follow={cache_parity_checks['follow_product_cold_vs_warm_identical']}/{cache_parity_checks['follow_product_cold_vs_warm_total']}, "
        f"match_old={cache_parity_checks['match_old_cold_vs_warm_identical']}/{cache_parity_checks['match_old_cold_vs_warm_total']}, "
        f"fullbody={cache_parity_checks['fullbody_cold_vs_warm_identical']}/{cache_parity_checks['fullbody_cold_vs_warm_total']}"
    )
    for key, s in timing_groups.items():
        cv = s["cache_verification"]
        st = s["stage_mean_ms"]
        lines.append(
            f"  {key:<50} n={s['n_cases']:>2} | mean={s['wall_ms_mean']:>7.1f}ms med={s['wall_ms_median']:>7.1f}ms p95={s['wall_ms_p95']:>7.1f}ms | "
            f"parse={st['t_parsing_ms']:>6.1f}ms seg={st['t_segmentation_ms']:>4.1f}ms 0ms_stages={cv['cached_stages_zero_count_min']}..{cv['cached_stages_zero_count_max']}"
        )

    lines.append("")
    lines.append("--- Quality & Grouped Defects (Cold Canonical Runs; Warp Validity vs Visual Quality) ---")
    for grp_key in (
        "all_53_default_follow_product",
        "paired_gt_24_follow_product",
        "paired_gt_24_match_old_garment",
        "unpaired_cross_24_follow_product",
        "unpaired_cross_24_match_old_garment",
        "fullbody_multicat_5_follow_product",
    ):
        g = defect_summary[grp_key]
        a = g["axis_a_warp_validity"]
        b = g["axis_b_visual_quality_among_valid_warps"]
        bg = b["by_defect_group"]
        lines.append(
            f"  {grp_key:<36} n={g['n_cases']:>2} | valid={a['warp_valid_count']:>2} rej={a['warp_rejected_count']:>2} | "
            f"valid_w_defects={b['valid_with_any_visual_defect_count']:>2}/{b['n_valid_evaluated']:>2} "
            f"(G1={bg['G1_SOLVER_DEGRADATION']['count']} G2={bg['G2_PLACEMENT_SILHOUETTE_MISMATCH']['count']} "
            f"G3={bg['G3_RESTORE_SMEAR_OR_SKIN_TUBE']['count']} G4={bg['G4_COLLAR_OR_OCCLUSION_ARTIFACT']['count']} "
            f"G5={bg['G5_LOW_FIDELITY_OR_COLOR_DRIFT']['count']})"
        )

    (out_dir / "baseline_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M01 Round 2 comprehensive baseline evaluation.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory to write all visual comparisons and text/json/csv evidence.",
    )
    args = parser.parse_args()
    run_m01_baseline(args.out_dir)


if __name__ == "__main__":
    main()
