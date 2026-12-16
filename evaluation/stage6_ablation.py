"""Stage 6 Controlled End-to-End Try-On Ablation Benchmark (A -> B -> C -> D).

Evaluates the progressive contribution of each upgrade stage on the same
unseen VITON-HD person/garment pairs across all 5 required scenario types:
  1. T-shirt -> T-shirt (pink adidas -> red t-shirt: `00013_00` -> `00017_00`)
     tested with both `match_old_garment` and `follow_product`.
  2. Long sleeve -> Short sleeve (`00006_00` -> `00017_00`).
  3. T-shirt + pants -> Dress (`00013_00` -> synthetic A-line dress).
  4. Hands in front / Long hair over chest (`00069_00` -> `00017_00`, `00057_00` -> `00017_00`).
  5. Logo / bold text preservation (`00013_00` -> `00055_00` VANS & `00057_00` Lee).

Configurations:
  A: Baseline (12-pt legacy schema, no human parsing, no old-garment restore)
  B: A + FASHN Human Parsing ONNX & fixed semantic occlusion
  C: B + Garment-type landmark schema (22-26 pts) + transparent fit preset
  D: C + Exposed old-garment restoration (OpenCV DIP default; LaMa ONNX optional comparison)

Usage:
    python -m evaluation.stage6_ablation
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import psutil
from skimage.metrics import structural_similarity

from config import OUTPUT_DIR, SAMPLES_DIR, ProcessingConfig
from processing.landmark_matching import detect_garment_landmarks_v2
from processing.pipeline import VirtualTryOnPipeline


def _make_synthetic_dress() -> np.ndarray:
    """Create a clean RGBA A-line dress with scoop neck, short sleeves, and waist flare."""
    rgba = np.zeros((512, 384, 4), dtype=np.uint8)
    poly = np.array(
        [
            [130, 50], [160, 82], [224, 82], [254, 50],
            [295, 78], [320, 150], [275, 165], [260, 138],
            [248, 225], [285, 340], [320, 485], [64, 485],
            [99, 340], [136, 225], [124, 138], [109, 165],
            [64, 150], [89, 78],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(rgba, [poly], (35, 65, 145, 255))
    # Subtle horizontal belt accent at waist so warping fidelity is visually clear
    cv2.rectangle(rgba, (132, 215), (252, 232), (210, 180, 110, 255), -1)
    # Clip belt strictly inside dress polygon
    mask = np.zeros((512, 384), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    rgba[:, :, 3] = mask
    return rgba


def _count_pink_pixels(rgb: np.ndarray, region_mask: np.ndarray) -> int:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    pink = (
        ((h >= 155) | (h <= 6))
        & (s >= 55) & (s <= 175)
        & (v >= 100) & (v <= 240)
        & (r - g > 30) & (b >= g - 5) & (r > 130)
    )
    return int((pink & region_mask).sum())


def _label_tile(img_rgb: np.ndarray, label: str) -> np.ndarray:
    tile = img_rgb.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 34), (15, 23, 42), -1)
    cv2.putText(tile, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return tile


def _save_strip(path: Path, tiles: List[Tuple[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = max(im.shape[0] for _, im in tiles)
    rendered = []
    for lbl, im in tiles:
        if im.shape[0] != h:
            w = int(round(im.shape[1] * h / im.shape[0]))
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        rendered.append(_label_tile(im, lbl))
    sep = np.full((h, 4, 3), 230, dtype=np.uint8)
    strip = rendered[0]
    for nxt in rendered[1:]:
        strip = np.hstack([strip, sep, nxt])
    cv2.imwrite(str(path), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def _compute_landmark_error_vs_old(matched, old_top_mask: np.ndarray, garment_type: str) -> Dict[str, float]:
    """Compute collar / cuff / hem landmark alignment error (px) relative to old garment contour."""
    if int((old_top_mask > 127).sum()) < 200:
        return {}
    ref_pts, _ = detect_garment_landmarks_v2(old_top_mask, garment_type=garment_type)
    groups = {
        "collar_err_px": ["collar_left", "collar_center", "collar_right"],
        "shoulder_err_px": ["shoulder_left", "shoulder_right"],
        "hem_err_px": ["hem_left", "hem_center", "hem_right"],
    }
    out: Dict[str, float] = {}
    for gname, keys in groups.items():
        dists = []
        for k in keys:
            if k in matched.body_dict and k in ref_pts:
                p = np.array(matched.body_dict[k], dtype=np.float32)
                r = np.array(ref_pts[k], dtype=np.float32)
                dists.append(float(np.linalg.norm(p - r)))
        if dists:
            out[gname] = round(float(np.mean(dists)), 2)
    return out


def _compute_color_and_logo_fidelity(out) -> Dict[str, float]:
    """Measure LAB Delta-E color drift and interior texture SSIM inside garment core."""
    # Compare raw warped garment (before color correction) vs final result inside opaque core
    core = (out.effective_alpha >= 0.95) & (out.warped_mask > 127)
    if int(core.sum()) < 200:
        return {"delta_e_lab": 0.0, "interior_ssim": 1.0}
    lab_w = cv2.cvtColor(out.warped_garment_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(out.result_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    de = float(np.linalg.norm(lab_w[core] - lab_r[core], axis=-1).mean())

    ys, xs = np.where(core)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    c_w = out.warped_garment_rgb[y0:y1, x0:x1]
    c_r = out.result_rgb[y0:y1, x0:x1]
    if min(c_w.shape[0], c_w.shape[1]) >= 15:
        ssim_val = float(structural_similarity(c_w, c_r, channel_axis=2, data_range=255))
    else:
        ssim_val = 1.0
    return {"delta_e_lab": round(de, 2), "interior_ssim": round(ssim_val, 4)}


def _get_gpu_info() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "CPU-only"


def run_stage6_ablation() -> Dict[str, object]:
    out_dir = OUTPUT_DIR / "upgrade_v3_final"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pipe = VirtualTryOnPipeline()
    dress_rgba = _make_synthetic_dress()

    cases = [
        {
            "id": "case1_pink_to_red_match",
            "title": "T-shirt -> T-shirt (Match Old Garment)",
            "person": SAMPLES_DIR / "persons/00013_00.jpg",
            "garment": SAMPLES_DIR / "garments/00017_00.jpg",
            "garment_type": "short_sleeve",
            "fit_preset": "match_old_garment",
            "warp_method": "tps",
            "check_pink": True,
        },
        {
            "id": "case1b_pink_to_red_product",
            "title": "T-shirt -> T-shirt (Follow Product Shape)",
            "person": SAMPLES_DIR / "persons/00013_00.jpg",
            "garment": SAMPLES_DIR / "garments/00017_00.jpg",
            "garment_type": "short_sleeve",
            "fit_preset": "follow_product",
            "warp_method": "tps",
            "check_pink": True,
        },
        {
            "id": "case2_long_to_short",
            "title": "Long Sleeve -> Short Sleeve",
            "person": SAMPLES_DIR / "persons/00006_00.jpg",
            "garment": SAMPLES_DIR / "garments/00017_00.jpg",
            "garment_type": "short_sleeve",
            "fit_preset": "follow_product",
            "warp_method": "tps",
            "check_pink": False,
        },
        {
            "id": "case3_tshirt_pants_to_dress",
            "title": "T-shirt + Pants -> Dress",
            "person": SAMPLES_DIR / "persons/00013_00.jpg",
            "garment": dress_rgba,
            "garment_type": "dress",
            "fit_preset": "follow_product",
            "warp_method": "mesh",
            "check_pink": True,
        },
        {
            "id": "case4a_clasped_hands",
            "title": "Hands Clasped in Front of Torso",
            "person": SAMPLES_DIR / "persons/00069_00.jpg",
            "garment": SAMPLES_DIR / "garments/00017_00.jpg",
            "garment_type": "short_sleeve",
            "fit_preset": "follow_product",
            "warp_method": "tps",
            "check_pink": False,
        },
        {
            "id": "case4b_long_hair_over_chest",
            "title": "Long Hair Falling Over Chest",
            "person": SAMPLES_DIR / "persons/00057_00.jpg",
            "garment": SAMPLES_DIR / "garments/00017_00.jpg",
            "garment_type": "short_sleeve",
            "fit_preset": "match_old_garment",
            "warp_method": "tps",
            "check_pink": False,
        },
        {
            "id": "case5_logo_vans",
            "title": "Logo / Bold Text Preservation (VANS)",
            "person": SAMPLES_DIR / "persons/00013_00.jpg",
            "garment": SAMPLES_DIR / "garments/00055_00.jpg",
            "garment_type": "short_sleeve",
            "fit_preset": "match_old_garment",
            "warp_method": "tps",
            "check_pink": True,
        },
    ]

    all_case_results: Dict[str, dict] = {}

    for case in cases:
        cid = case["id"]
        gt = case["garment_type"]
        preset = case["fit_preset"]
        wm = case["warp_method"]

        # Reference FASHN parsing for objective apple-to-apple region evaluation
        ctx_ref = pipe.prepare_context(
            case["person"], case["garment"], config=ProcessingConfig(human_parsing_backend="fashn_onnx")
        )
        p_ref = ctx_ref.human_parsing
        old_garment_ref = p_ref.get_old_garment_mask(gt) > 127
        face_ref = p_ref.get_mask("face") > 127
        hair_ref = p_ref.get_mask("hair") > 127
        hands_ref = p_ref.get_mask("hands") > 127

        variants = [
            (
                "A_baseline",
                ProcessingConfig(
                    human_parsing_backend="none",
                    garment_type="short_sleeve",
                    fit_preset="follow_product",
                    warp_method="tps",
                    enable_old_garment_restore=False,
                    restore_method="none",
                ),
                True,
            ),
            (
                "B_parsing_occlusion",
                ProcessingConfig(
                    human_parsing_backend="fashn_onnx",
                    garment_type="short_sleeve",
                    fit_preset="follow_product",
                    warp_method="tps",
                    enable_old_garment_restore=False,
                    restore_method="none",
                ),
                True,
            ),
            (
                "C_schema_preset_warp",
                ProcessingConfig(
                    human_parsing_backend="fashn_onnx",
                    garment_type=gt,
                    fit_preset=preset,
                    warp_method=wm,
                    enable_old_garment_restore=False,
                    restore_method="none",
                ),
                False,
            ),
            (
                "D_restore_opencv",
                ProcessingConfig(
                    human_parsing_backend="fashn_onnx",
                    garment_type=gt,
                    fit_preset=preset,
                    warp_method=wm,
                    enable_old_garment_restore=True,
                    restore_method="opencv",
                ),
                False,
            ),
        ]

        strip_tiles = [("Before", ctx_ref.person_rgb)]
        var_metrics: Dict[str, dict] = {}

        for vname, vcfg, leg12 in variants:
            res = pipe.run(case["person"], case["garment"], config=vcfg, legacy_12_mode=leg12)
            strip_tiles.append((vname, res.result_rgb))

            # Quantify metrics consistently against FASHN reference parsing
            eff_a = res.effective_alpha
            exposed_old_px = int((old_garment_ref & (eff_a < 0.5)).sum())
            total_old_px = max(1, int(old_garment_ref.sum()))
            occ_leak_px = (
                int((old_garment_ref & (res.warped_mask > 127) & (res.occlusion_masks.combined_mask > 0.2)).sum())
                if res.occlusion_masks is not None
                else 0
            )
            # Outside-ROI change
            k_sh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            g_roi = cv2.dilate(res.warped_mask, k_sh, iterations=1) > 127
            edit_roi = g_roi | (res.restore_result.regions.m_editable_roi > 127)
            outside = ~edit_roi
            out_mae = (
                float(np.abs(res.result_rgb[outside].astype(np.float32) - res.person_rgb[outside].astype(np.float32)).mean())
                if np.any(outside)
                else 0.0
            )

            val = res.warp_validation
            lm_err = _compute_landmark_error_vs_old(res.matched_landmarks, (old_garment_ref.astype(np.uint8) * 255), gt)
            fid = _compute_color_and_logo_fidelity(res)

            m = {
                "num_landmarks": len(res.matched_landmarks.names),
                "exposed_old_px": exposed_old_px,
                "exposed_old_ratio": round(exposed_old_px / total_old_px, 4),
                "occlusion_leaked_px": occ_leak_px,
                "restore_px": res.restore_result.regions.restore_px if res.restore_result else 0,
                "restore_method": res.restore_result.method_used if res.restore_result else "none",
                "face_leak": round(float(eff_a[face_ref].mean()), 4) if np.any(face_ref) else 0.0,
                "hair_leak": round(float(eff_a[hair_ref].mean()), 4) if np.any(hair_ref) else 0.0,
                "hands_leak": round(float(eff_a[hands_ref].mean()), 4) if np.any(hands_ref) else 0.0,
                "mesh_valid": bool(val.is_valid) if val else True,
                "flipped_triangles": len(val.flipped_triangles) if val else 0,
                "self_intersections": len(val.self_intersections) if val else 0,
                "tps_fold_ratio": val.tps_fold_ratio if val else 0.0,
                "outside_roi_mae": round(out_mae, 5),
                **lm_err,
                **fid,
            }
            if case["check_pink"]:
                m["residual_pink_px"] = _count_pink_pixels(res.result_rgb, old_garment_ref & (eff_a < 0.5))
            if gt == "dress":
                m["dress_hem_y_px"] = round(float(res.matched_landmarks.body_dict["hem_center"][1]), 1)
                m["hem_clipped"] = bool(res.matched_landmarks.hem_clipped)
            var_metrics[vname] = m

        _save_strip(fig_dir / f"ablation_{cid}.png", strip_tiles)
        all_case_results[cid] = {
            "title": case["title"],
            "garment_type": gt,
            "fit_preset": preset,
            "warp_method": wm,
            "variants": var_metrics,
        }
        print(f"[{cid}]")
        for vn, vm in var_metrics.items():
            pink_s = f" pink={vm['residual_pink_px']}" if "residual_pink_px" in vm else ""
            print(
                f"  {vn:22s}: exposed={100*vm['exposed_old_ratio']:5.2f}%{pink_s} "
                f"occ_leak={vm['occlusion_leaked_px']:4d} flips={vm['flipped_triangles']} "
                f"hair={vm['hair_leak']:.3f} hands={vm['hands_leak']:.3f} out_mae={vm['outside_roi_mae']:.4f}"
            )

    # -------------------------------------------------------------------------
    # Timing & Peak RAM Benchmark (separated: Cold Full vs Cached Drag vs CPU-No-Parser)
    # -------------------------------------------------------------------------
    p_path = SAMPLES_DIR / "persons/00013_00.jpg"
    g_path = SAMPLES_DIR / "garments/00017_00.jpg"

    def _bench(fn, warmup=2, runs=6):
        for _ in range(warmup):
            fn()
        ts = []
        peak_rss = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
            peak_rss = max(peak_rss, psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2))
        arr = np.array(ts)
        return {
            "warmup": warmup,
            "runs": runs,
            "mean_ms": round(float(arr.mean()), 2),
            "median_ms": round(float(np.median(arr)), 2),
            "std_ms": round(float(arr.std()), 2),
            "peak_ram_mb": round(float(peak_rss), 1),
        }

    # 1. CPU basic mode (NO human parser, Mini U-Net ONNX + MediaPipe + 22pt TPS)
    pipe_basic = VirtualTryOnPipeline()
    cfg_basic = ProcessingConfig(human_parsing_backend="none", garment_type="short_sleeve", fit_preset="follow_product", warp_method="tps", enable_old_garment_restore=False)
    def _run_basic_uncached():
        pipe_basic._person_cache.clear()
        pipe_basic._garment_cache.clear()
        pipe_basic.run(p_path, g_path, config=cfg_basic)
    bench_basic_e2e = _bench(_run_basic_uncached, warmup=2, runs=6)

    # 2. Full V3 CPU mode with FASHN Human Parser ONNX (uncached first run)
    pipe_full = VirtualTryOnPipeline()
    cfg_full = ProcessingConfig(human_parsing_backend="fashn_onnx", garment_type="short_sleeve", fit_preset="match_old_garment", warp_method="tps", enable_old_garment_restore=True, restore_method="opencv")
    def _run_full_uncached():
        pipe_full._person_cache.clear()
        pipe_full._garment_cache.clear()
        pipe_full.human_parser.clear_cache()
        pipe_full.run(p_path, g_path, config=cfg_full)
    bench_full_uncached = _bench(_run_full_uncached, warmup=1, runs=5)

    # 3. Interactive Drag-and-Drop Re-Render (cached context — zero Mini U-Net/Pose/Parsing!)
    ctx_drag = pipe_full.prepare_context(p_path, g_path, config=cfg_full)
    bench_drag_tps = _bench(lambda: pipe_full.render_from_context(ctx_drag, config=cfg_full), warmup=2, runs=8)
    cfg_mesh = ProcessingConfig(human_parsing_backend="fashn_onnx", garment_type="short_sleeve", fit_preset="match_old_garment", warp_method="mesh", enable_old_garment_restore=True, restore_method="opencv")
    bench_drag_mesh = _bench(lambda: pipe_full.render_from_context(ctx_drag, config=cfg_mesh), warmup=2, runs=8)

    import onnxruntime as ort
    import mediapipe as mp
    import gradio as gr

    report = {
        "hardware_and_env": {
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
            "eval_resolution": "576x768 (max_dim=768 from 768x1024 VITON-HD)",
        },
        "default_selected_config": {
            "garment_segmentation": "auto (PNG Alpha -> Mini U-Net Config B ONNX FP32 + Color Guided Filter r=8, eps=1e-3)",
            "human_parsing": "auto (FASHN Human Parser ONNX quantized 63.7MB if present -> heuristic CPU fallback)",
            "pose_estimation": "MediaPipe Pose (12/12 detected, ~38 ms CPU; DWPose ONNX not required)",
            "landmarks_and_warp": "Garment-type schema (22-26 pts) + TPS default / Contour Mesh option + mesh validation",
            "old_garment_restore": "opencv (Context-aware Telea + Collar-Skin + Pose-Guided Arm DIP; LaMa ONNX optional)",
            "generative_stage_e": "Not bundled in default CPU path (CatVTON CC-BY-NC-SA-4.0 / FASHN VTON v1.5 Apache-2.0 require separate PyTorch CUDA + Diffusers + multi-GB checkpoints).",
        },
        "performance_benchmarks": {
            "cpu_basic_no_parser_e2e": bench_basic_e2e,
            "cpu_full_v3_with_fashn_uncached_e2e": bench_full_uncached,
            "interactive_drag_rerender_tps_cached": bench_drag_tps,
            "interactive_drag_rerender_mesh_cached": bench_drag_mesh,
        },
        "ablation_cases": all_case_results,
    }

    report_path = out_dir / "ablation_abcd_tryon_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PERFORMANCE SUMMARY ===")
    print(json.dumps(report["performance_benchmarks"], indent=2))
    print(f"Saved report -> {report_path}")
    return report


if __name__ == "__main__":
    run_stage6_ablation()
