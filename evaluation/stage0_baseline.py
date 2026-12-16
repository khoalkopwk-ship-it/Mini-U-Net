"""Stage 0 baseline reproduction and collar/shoulder leakage diagnosis.

Reproduces the pink shirt -> red shirt case (`00013_00.jpg` person +
`00017_00.jpg` garment) using the unmodified default baseline pipeline and
saves all intermediate artifacts + quantitative breakdown of why old-garment
pixels remain visible at the collar, shoulders, sleeves, and hem.

Usage:
    python -m evaluation.stage0_baseline
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import psutil

from config import DEFAULT_PROCESSING_CONFIG, OUTPUT_DIR, SAMPLES_DIR
from processing.blending import _refine_effective_alpha
from processing.pipeline import VirtualTryOnPipeline


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _save_gray(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.dtype != np.uint8:
        arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr
    cv2.imwrite(str(path), arr_u8)


def _detect_pink_shirt_pixels(rgb: np.ndarray) -> np.ndarray:
    """Color-based detector strictly for diagnosing the pink adidas shirt in 00013_00.jpg."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Pink/rose hue wraps around 155..179 or 0..8, moderate-high saturation, mid-high value
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    pink_hue = (h >= 155) | (h <= 6)
    pink_sv = (s >= 55) & (s <= 175) & (v >= 100) & (v <= 240)
    # Also require R > B > G*0.95 (rose-pink distinct from brown skin where G > B)
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    pink_rgb = (r - g > 30) & (b >= g - 5) & (r > 130)
    mask = (pink_hue & pink_sv & pink_rgb).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask > 127


def _get_gpu_info() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out
    except Exception as exc:
        return f"unavailable ({exc})"


def run_stage0_baseline() -> Dict[str, object]:
    out_dir = OUTPUT_DIR / "upgrade_v3_stage0_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    person_path = SAMPLES_DIR / "persons" / "00013_00.jpg"
    garment_path = SAMPLES_DIR / "garments" / "00017_00.jpg"

    pipe = VirtualTryOnPipeline(DEFAULT_PROCESSING_CONFIG)
    # Warm-up 1 run, then measure
    _ = pipe.run(person_path, garment_path)
    res = pipe.run(person_path, garment_path)

    occ = res.occlusion_masks
    assert occ is not None

    # Recompute exact warped_alpha & effective_alpha via same blending logic
    from processing.geometric_transform import warp_garment

    garment_for_warp = res.garment_rgb
    warp_res = warp_garment(
        garment_for_warp,
        res.refined_mask,
        res.soft_alpha,
        res.matched_landmarks,
        target_hw=res.person_rgb.shape[:2],
        method=DEFAULT_PROCESSING_CONFIG.warp_method,
    )
    eff_alpha_no_occ = _refine_effective_alpha(
        warp_res.warped_alpha,
        warp_res.warped_mask,
        occlusion_mask=None,
        feather_radius=DEFAULT_PROCESSING_CONFIG.feather_radius,
    )
    eff_alpha = _refine_effective_alpha(
        warp_res.warped_alpha,
        warp_res.warped_mask,
        occlusion_mask=occ.combined_mask,
        feather_radius=DEFAULT_PROCESSING_CONFIG.feather_radius,
    )

    # Save all required intermediate artifacts
    _save_rgb(out_dir / "before.png", res.person_rgb)
    _save_rgb(out_dir / "after.png", res.result_rgb)
    _save_rgb(out_dir / "comparison.png", res.comparison_rgb)
    _save_rgb(out_dir / "garment_input.png", res.garment_rgb)
    _save_gray(out_dir / "garment_mask_raw.png", res.raw_mask)
    _save_gray(out_dir / "garment_mask_refined.png", res.refined_mask)
    _save_gray(out_dir / "garment_soft_alpha.png", res.soft_alpha)
    _save_rgb(out_dir / "garment_landmarks.png", res.garment_landmarks_vis)
    _save_rgb(out_dir / "body_landmarks.png", res.body_targets_vis)
    _save_rgb(out_dir / "warped_garment.png", res.warped_garment_rgb)
    _save_gray(out_dir / "warped_mask.png", warp_res.warped_mask)
    _save_gray(out_dir / "warped_alpha.png", warp_res.warped_alpha)
    _save_rgb(out_dir / "occlusion_vis.png", res.occlusion_vis)
    _save_gray(out_dir / "occlusion_combined.png", occ.combined_mask)
    _save_gray(out_dir / "occlusion_face.png", occ.face_mask)
    _save_gray(out_dir / "occlusion_hair_neck.png", occ.hair_neck_mask)
    _save_gray(out_dir / "occlusion_arm_hand.png", occ.arm_hand_mask)
    _save_gray(out_dir / "effective_alpha_no_occ.png", eff_alpha_no_occ)
    _save_gray(out_dir / "effective_alpha.png", eff_alpha)

    # Diagnose pink-shirt pixels in input vs result
    old_pink = _detect_pink_shirt_pixels(res.person_rgb)
    _save_gray(out_dir / "old_pink_shirt_est.png", (old_pink.astype(np.uint8) * 255))

    warped_bin = warp_res.warped_mask > 127
    # Define upper collar/shoulder band: rows above armpit_y
    armpit_y = int(
        round(
            0.5
            * (
                res.matched_landmarks.body_dict["armpit_left"][1]
                + res.matched_landmarks.body_dict["armpit_right"][1]
            )
        )
    )
    h, w = res.person_rgb.shape[:2]
    upper_band = np.zeros((h, w), dtype=bool)
    upper_band[:armpit_y, :] = True

    def _breakdown(region_mask: np.ndarray) -> Dict[str, object]:
        total = int(region_mask.sum())
        if total == 0:
            return {"total_px": 0}
        # 1. Completely outside warped garment mask
        outside_warp = region_mask & (~warped_bin)
        # 2. Inside warped mask, suppressed by occlusion mask (occ > 0.2 -> eff_alpha drops below 0.8)
        suppressed_by_occ = region_mask & warped_bin & (occ.combined_mask > 0.2)
        suppressed_by_hair_neck = region_mask & warped_bin & (occ.hair_neck_mask > 0.2)
        suppressed_by_face = region_mask & warped_bin & (occ.face_mask > 0.2)
        suppressed_by_arm = region_mask & warped_bin & (occ.arm_hand_mask > 0.2)
        # 3. Inside warped mask, NOT occluded, but soft alpha < 0.95 (showing through soft border)
        soft_alpha_leak = (
            region_mask
            & warped_bin
            & (occ.combined_mask <= 0.2)
            & (eff_alpha < 0.95)
        )
        # 4. Fully covered (eff_alpha >= 0.95)
        fully_covered = region_mask & (eff_alpha >= 0.95)
        # Still visibly exposed (eff_alpha < 0.5)
        exposed_lt50 = region_mask & (eff_alpha < 0.5)
        return {
            "total_px": total,
            "exposed_eff_alpha_lt_0_5_px": int(exposed_lt50.sum()),
            "exposed_ratio": round(float(exposed_lt50.sum()) / total, 4),
            "outside_warped_mask_px": int(outside_warp.sum()),
            "outside_warped_mask_ratio": round(float(outside_warp.sum()) / total, 4),
            "inside_warp_suppressed_by_occ_px": int(suppressed_by_occ.sum()),
            "inside_warp_suppressed_by_occ_ratio": round(float(suppressed_by_occ.sum()) / total, 4),
            "suppressed_by_hair_neck_px": int(suppressed_by_hair_neck.sum()),
            "suppressed_by_face_px": int(suppressed_by_face.sum()),
            "suppressed_by_arm_px": int(suppressed_by_arm.sum()),
            "soft_alpha_leak_px": int(soft_alpha_leak.sum()),
            "soft_alpha_leak_ratio": round(float(soft_alpha_leak.sum()) / total, 4),
            "fully_covered_px": int(fully_covered.sum()),
            "fully_covered_ratio": round(float(fully_covered.sum()) / total, 4),
        }

    full_diag = _breakdown(old_pink)
    upper_diag = _breakdown(old_pink & upper_band)

    # Color-coded diagnostic map on top of person_rgb:
    # Yellow = old pink outside warped mask
    # Red    = old pink inside warped mask BUT kept by occlusion mask!
    # Cyan   = old pink inside warped mask leaking through soft alpha
    # Green  = old pink cleanly covered by new garment
    diag_vis = res.person_rgb.copy()
    outside = old_pink & (~warped_bin)
    kept_occ = old_pink & warped_bin & (occ.combined_mask > 0.2)
    soft_lk = old_pink & warped_bin & (occ.combined_mask <= 0.2) & (eff_alpha < 0.95)
    covered = old_pink & (eff_alpha >= 0.95)

    overlay = diag_vis.astype(np.float32)
    overlay[covered] = 0.65 * overlay[covered] + 0.35 * np.array([40, 220, 80])
    overlay[outside] = 0.30 * overlay[outside] + 0.70 * np.array([255, 220, 0])
    overlay[kept_occ] = 0.25 * overlay[kept_occ] + 0.75 * np.array([255, 30, 30])
    overlay[soft_lk] = 0.30 * overlay[soft_lk] + 0.70 * np.array([0, 230, 255])
    diag_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    cv2.line(diag_u8, (0, armpit_y), (w - 1, armpit_y), (255, 255, 255), 1)
    cv2.putText(diag_u8, "RED: kept by occlusion | YEL: outside warp | CYN: soft alpha", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(diag_u8, "RED: kept by occlusion | YEL: outside warp | CYN: soft alpha", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    _save_rgb(out_dir / "collar_shoulder_diagnosis.png", diag_u8)

    import onnxruntime as ort
    import mediapipe as mp
    import gradio as gr

    report = {
        "pair": {
            "person": str(person_path.relative_to(Path(__file__).resolve().parent.parent)),
            "garment": str(garment_path.relative_to(Path(__file__).resolve().parent.parent)),
            "description": "Pink adidas short-sleeve T-shirt -> Red short-sleeve T-shirt (VITON-HD unseen demo pair)",
        },
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "gpu_nvidia_smi": _get_gpu_info(),
            "python": sys.version.split()[0],
            "onnxruntime": ort.__version__,
            "ort_providers": ort.get_available_providers(),
            "mediapipe": mp.__version__,
            "cv2": cv2.__version__,
            "gradio": gr.__version__,
            "process_rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2),
        },
        "default_config": {
            "segmentation_method": DEFAULT_PROCESSING_CONFIG.segmentation_method,
            "actual_seg_method": res.segmentation_info.method_used,
            "enable_guided_filter": DEFAULT_PROCESSING_CONFIG.enable_guided_filter,
            "guided_filter_radius": DEFAULT_PROCESSING_CONFIG.guided_filter_radius,
            "guided_filter_eps": DEFAULT_PROCESSING_CONFIG.guided_filter_eps,
            "warp_method": DEFAULT_PROCESSING_CONFIG.warp_method,
            "enable_occlusion": DEFAULT_PROCESSING_CONFIG.enable_occlusion,
            "blending_method": DEFAULT_PROCESSING_CONFIG.blending_method,
            "color_correction_method": DEFAULT_PROCESSING_CONFIG.color_correction_method,
        },
        "timings_ms": {k: round(v, 2) for k, v in res.timings_ms.items()},
        "total_ms": round(res.total_ms, 2),
        "diagnosis_full_old_pink_shirt": full_diag,
        "diagnosis_upper_collar_shoulder_band": upper_diag,
        "armpit_y_px": armpit_y,
        "reproduce_command": ".\\.venv\\Scripts\\python.exe -m evaluation.stage0_baseline",
    }

    report_path = out_dir / "stage0_baseline_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    run_stage0_baseline()
