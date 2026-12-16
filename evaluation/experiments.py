"""Comprehensive experimental evaluation suite (Section 14).

Executes all 7 required experiment groups and saves real measured metrics +
publication-ready matplotlib figures into `outputs/benchmarks/` and `outputs/figures/`:
  1. Segmentation comparison: Otsu vs HSV vs GrabCut vs Mini U-Net (clean studio
     test set AND synthetic cluttered-background test set!)
  2. Morphology ablation: Mini U-Net Raw vs Mini U-Net + Morphology
  3. Input resolution comparison: Mini U-Net 128x128 vs 256x256
  4. Geometric warping visual & latency comparison: Affine vs Perspective vs Piecewise Affine vs TPS
  5. Color correction ablation: Without vs With LAB+Histogram harmonization
  6. Occlusion protection ablation: Without vs With Face/Hair/Neck/Arm occlusion masks
  7. Optimization & hardware benchmark: PyTorch CPU vs ONNX FP32 vs ONNX INT8 + full E2E pipeline RAM/CPU

Usage:
    python -m evaluation.experiments
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

from config import (
    BEST_PT_128_CHECKPOINT,
    BEST_PT_CHECKPOINT,
    DATASET_DIR,
    ONNX_FP32_PATH,
    ONNX_INT8_PATH,
    OUTPUT_DIR,
    SAMPLES_DIR,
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
from processing.morphology import refine_garment_mask
from processing.pipeline import VirtualTryOnPipeline
from processing.preprocessing import load_image_rgb
from processing.segmentation import (
    GarmentSegmenter,
    MiniUNetONNXSegmenter,
    MiniUNetTorchSegmenter,
)
from training.augmentation import _generate_random_background
from training.dataset import load_splits


def _load_test_pairs(max_samples: int | None = None):
    splits = load_splits(DATASET_DIR / "splits.json")
    recs = splits["test"]
    if max_samples is not None:
        recs = recs[:max_samples]
    pairs = []
    for rec in recs:
        img = load_image_rgb(DATASET_DIR / rec["image"])
        gt = cv2.imread(str(DATASET_DIR / rec["mask"]), cv2.IMREAD_GRAYSCALE)
        if gt.shape[:2] != img.shape[:2]:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        pairs.append((rec["id"], img, gt))
    return pairs


def _make_cluttered_bg_copy(img_rgb: np.ndarray, gt_mask: np.ndarray, seed: int) -> np.ndarray:
    """Replace studio white background with a deterministic complex room-like background
    to test generalization outside white e-commerce backgrounds."""
    rng = np.random.default_rng(seed)
    h, w = img_rgb.shape[:2]
    bg = _generate_random_background(h, w, rng)
    fg = (gt_mask > 127).astype(np.float32)[:, :, None]
    return np.clip(img_rgb.astype(np.float32) * fg + bg.astype(np.float32) * (1.0 - fg), 0, 255).astype(np.uint8)


def exp1_and_2_segmentation_and_morphology(pairs) -> Dict[str, object]:
    """Compare Otsu, HSV, GrabCut, and Mini U-Net (Raw vs +Morphology) on:
    (A) Original VITON-HD test set (studio white backgrounds)
    (B) Cluttered-background test set (same garments composited on non-white scenes)
    """
    segmenter = GarmentSegmenter()
    morph_cfg = MorphologyConfig()
    methods = ["otsu", "hsv", "grabcut", "mini_unet_onnx"]

    clean_res: Dict[str, Dict[str, float]] = {}
    cluttered_res: Dict[str, Dict[str, float]] = {}

    for domain_name, store in (("studio_test", clean_res), ("cluttered_bg_test", cluttered_res)):
        print(f"\n[Exp 1-2] Evaluating segmentation on {domain_name} (n={len(pairs)})...")
        for m in methods:
            raw_list, morph_list, times = [], [], []
            for idx, (sid, img, gt) in enumerate(pairs):
                eval_img = img if domain_name == "studio_test" else _make_cluttered_bg_copy(img, gt, seed=1000 + idx)
                seg = segmenter.segment(eval_img, method=m)
                times.append(seg.elapsed_ms)

                raw_list.append(compute_binary_segmentation_metrics(seg.binary_mask, gt))
                ref_mask, _, _ = refine_garment_mask(seg.prob_map, config=morph_cfg)
                morph_list.append(compute_binary_segmentation_metrics(ref_mask, gt))

            r_agg = aggregate_metric_dicts(raw_list)
            m_agg = aggregate_metric_dicts(morph_list)
            r_agg["mean_ms"] = float(np.mean(times))
            m_agg["mean_ms"] = float(np.mean(times))

            store[f"{m}_raw"] = r_agg
            store[f"{m}_morphology"] = m_agg
            print(
                f"  {m:<15} | RAW IoU={r_agg['iou']:.4f} Dice={r_agg['dice']:.4f} "
                f"| +MORPH IoU={m_agg['iou']:.4f} Dice={m_agg['dice']:.4f} | {r_agg['mean_ms']:.1f} ms"
            )

    # Plot side-by-side Studio vs Cluttered Background comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0), dpi=130)
    short_labels = ["Otsu", "HSV", "GrabCut", "Mini U-Net\n(Raw)", "Mini U-Net\n(+Morph)"]
    keys_order = [
        "otsu_morphology",
        "hsv_morphology",
        "grabcut_morphology",
        "mini_unet_onnx_raw",
        "mini_unet_onnx_morphology",
    ]
    for ax, (title, store) in zip(
        axes,
        [
            ("VITON-HD Studio Test Set", clean_res),
            ("Complex/Cluttered Background Test Set", cluttered_res),
        ],
    ):
        ious = [store[k]["iou"] for k in keys_order]
        dices = [store[k]["dice"] for k in keys_order]
        x = np.arange(len(short_labels))
        w = 0.35
        b1 = ax.bar(x - w / 2, ious, w, label="IoU", color="#2563eb")
        b2 = ax.bar(x + w / 2, dices, w, label="Dice", color="#059669")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_ylim(0.0, 1.09)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "exp1_2_segmentation_benchmark.png")
    plt.close(fig)

    return {"studio_test": clean_res, "cluttered_bg_test": cluttered_res}


def exp3_input_resolution_comparison(pairs) -> Dict[str, object]:
    """Compare Mini U-Net trained at 128x128 vs 256x256 on accuracy & CPU speed."""
    out: Dict[str, object] = {}
    configs = [
        ("mini_unet_128", BEST_PT_128_CHECKPOINT, 128),
        ("mini_unet_256", BEST_PT_CHECKPOINT, 256),
    ]
    morph_cfg = MorphologyConfig()

    for label, ckpt_path, size in configs:
        if not ckpt_path.exists():
            out[label] = {"status": "checkpoint_missing"}
            continue
        seg = MiniUNetTorchSegmenter(checkpoint_path=ckpt_path, input_size=size, device="cpu")
        raw_m, morph_m, cluttered_m = [], [], []
        for idx, (_, img, gt) in enumerate(pairs):
            r = seg.segment(img)
            raw_m.append(compute_binary_segmentation_metrics(r.binary_mask, gt))
            ref, _, _ = refine_garment_mask(r.prob_map, config=morph_cfg)
            morph_m.append(compute_binary_segmentation_metrics(ref, gt))

            c_img = _make_cluttered_bg_copy(img, gt, seed=1000 + idx)
            rc = seg.segment(c_img)
            ref_c, _, _ = refine_garment_mask(rc.prob_map, config=morph_cfg)
            cluttered_m.append(compute_binary_segmentation_metrics(ref_c, gt))

        lat = benchmark_callable(lambda: seg.segment(pairs[0][1]), warmup=3, runs=20)
        out[label] = {
            "input_size": size,
            "checkpoint_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 4),
            "studio_raw": aggregate_metric_dicts(raw_m),
            "studio_morphology": aggregate_metric_dicts(morph_m),
            "cluttered_morphology": aggregate_metric_dicts(cluttered_m),
            "latency_cpu": lat,
        }
        print(
            f"[Exp 3] {label} ({size}x{size}) | Studio Dice={out[label]['studio_morphology']['dice']:.4f} "
            f"| Cluttered Dice={out[label]['cluttered_morphology']['dice']:.4f} | {lat['mean_ms']:.1f} ms"
        )

    return out


def exp4_5_6_tryon_visual_ablations() -> Dict[str, object]:
    """Generate real visual ablation grids on VITON-HD person + garment pairs:
    - Exp 4: Affine vs Perspective vs Piecewise Affine vs TPS
    - Exp 5: Color Correction Off vs On
    - Exp 6: Occlusion Protection Off vs On
    - Full E2E Pipeline CPU Latency & RAM Profile
    """
    persons = sorted((SAMPLES_DIR / "persons").glob("*.*"))
    garments = sorted((SAMPLES_DIR / "garments").glob("*.*"))
    if len(persons) < 2 or len(garments) < 2:
        return {"status": "no_demo_samples"}

    pipe = VirtualTryOnPipeline()
    # Use unpaired combination (person[0] trying on garment[1], person[2] trying on garment[3])
    p0, g0 = persons[0], garments[min(1, len(garments) - 1)]
    p1, g1 = persons[min(2, len(persons) - 1)], garments[min(3, len(garments) - 1)]

    # --- Exp 4: Warping comparison ---
    warp_methods = ["affine", "perspective", "piecewise_affine", "tps"]
    warp_timings: Dict[str, float] = {}
    fig, axes = plt.subplots(2, len(warp_methods) + 2, figsize=(17, 7.2), dpi=125)
    for row, (p_path, g_path) in enumerate([(p0, g0), (p1, g1)]):
        p_img = load_image_rgb(p_path)
        g_img = load_image_rgb(g_path)
        axes[row, 0].imshow(p_img)
        axes[row, 0].set_title("Person Input" if row == 0 else "")
        axes[row, 1].imshow(g_img)
        axes[row, 1].set_title("Garment Input" if row == 0 else "")
        for col, wm in enumerate(warp_methods, start=2):
            cfg = ProcessingConfig(segmentation_method="mini_unet_onnx", warp_method=wm)
            res = pipe.run(p_path, g_path, config=cfg)
            warp_timings[wm] = warp_timings.get(wm, 0.0) + res.timings_ms["warping"] / 2.0
            axes[row, col].imshow(res.result_rgb)
            if row == 0:
                axes[row, col].set_title(f"{wm.upper()}\n({res.timings_ms['warping']:.1f} ms)")
        for ax in axes[row]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "exp4_warping_comparison.png")
    plt.close(fig)

    # --- Exp 5: Color correction ablation ---
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), dpi=125)
    for row, (p_path, g_path) in enumerate([(p0, g0), (p1, g1)]):
        res_off = pipe.run(
            p_path, g_path,
            config=ProcessingConfig(segmentation_method="mini_unet_onnx", warp_method="tps", enable_color_correction=False),
        )
        res_on = pipe.run(
            p_path, g_path,
            config=ProcessingConfig(segmentation_method="mini_unet_onnx", warp_method="tps", enable_color_correction=True, color_correction_method="lab_hybrid", color_strength=0.55),
        )
        axes[row, 0].imshow(res_off.person_rgb)
        axes[row, 1].imshow(res_off.result_rgb)
        axes[row, 2].imshow(res_on.result_rgb)
        if row == 0:
            axes[row, 0].set_title("Original Person")
            axes[row, 1].set_title("Without Color Correction")
            axes[row, 2].set_title("With LAB + Histogram Correction")
        for ax in axes[row]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "exp5_color_correction_ablation.png")
    plt.close(fig)

    # --- Exp 6: Occlusion protection ablation ---
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8), dpi=125)
    for row, (p_path, g_path) in enumerate([(p0, g0), (p1, g1)]):
        res_no_occ = pipe.run(
            p_path, g_path,
            config=ProcessingConfig(segmentation_method="mini_unet_onnx", warp_method="tps", enable_occlusion=False),
        )
        res_occ = pipe.run(
            p_path, g_path,
            config=ProcessingConfig(segmentation_method="mini_unet_onnx", warp_method="tps", enable_occlusion=True),
        )
        axes[row, 0].imshow(res_occ.person_rgb)
        axes[row, 1].imshow(res_occ.occlusion_vis)
        axes[row, 2].imshow(res_no_occ.result_rgb)
        axes[row, 3].imshow(res_occ.result_rgb)
        if row == 0:
            axes[row, 0].set_title("Original Person")
            axes[row, 1].set_title("Occlusion Mask\n(R:Face G:Hair/Neck B:Arms)")
            axes[row, 2].set_title("Without Occlusion Mask")
            axes[row, 3].set_title("With Occlusion Mask")
        for ax in axes[row]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "exp6_occlusion_ablation.png")
    plt.close(fig)

    # --- Full E2E CPU Benchmark ---
    cfg_e2e = ProcessingConfig(segmentation_method="mini_unet_onnx", warp_method="tps")
    e2e_bench = benchmark_callable(lambda: pipe.run(p0, g0, config=cfg_e2e), warmup=2, runs=10)
    last_out = pipe.run(p0, g0, config=cfg_e2e)
    cv2.imwrite(
        str(OUTPUT_DIR / "tryon_results" / "sample_tryon_comparison.png"),
        cv2.cvtColor(last_out.comparison_rgb, cv2.COLOR_RGB2BGR),
    )

    print(
        f"[Exp 4-6] E2E CPU Pipeline: mean={e2e_bench['mean_ms']:.1f} ms | "
        f"RAM={e2e_bench['ram_mb']:.1f} MB | Warp timings={ {k: round(v, 2) for k, v in warp_timings.items()} }"
    )
    return {
        "warp_mean_ms": {k: round(v, 2) for k, v in warp_timings.items()},
        "e2e_pipeline_cpu": e2e_bench,
        "e2e_stage_breakdown_ms": {k: round(v, 2) for k, v in last_out.timings_ms.items()},
    }


def run_all_experiments() -> Dict[str, object]:
    ensure_directories()
    pairs = _load_test_pairs()
    print(f"[Experiments] Loaded {len(pairs)} held-out test samples.")

    exp12 = exp1_and_2_segmentation_and_morphology(pairs)
    exp3 = exp3_input_resolution_comparison(pairs)
    exp456 = exp4_5_6_tryon_visual_ablations()

    onnx_bench_path = OUTPUT_DIR / "benchmarks" / "onnx_optimization_benchmark.json"
    exp7 = json.loads(onnx_bench_path.read_text(encoding="utf-8")) if onnx_bench_path.exists() else {}

    summary = {
        "system_info": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "process_ram_mb": round(get_process_memory_mb(), 2),
        },
        "exp1_2_segmentation_and_morphology": exp12,
        "exp3_input_resolution": exp3,
        "exp4_5_6_tryon_and_e2e_cpu": exp456,
        "exp7_pytorch_vs_onnx": exp7,
    }

    out_path = OUTPUT_DIR / "benchmarks" / "all_experiments.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Experiments] All results saved -> {out_path}")
    return summary


if __name__ == "__main__":
    run_all_experiments()
