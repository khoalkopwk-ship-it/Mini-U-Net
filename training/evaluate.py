"""Standalone test-set evaluator comparing classical DIP baselines & Mini U-Net.

Evaluates on the exact same untouched `test` split (Section 8 & 14):
- Otsu Thresholding (raw & post-morphology)
- HSV Segmentation (raw & post-morphology)
- GrabCut (raw & post-morphology)
- Mini U-Net (raw vs post-morphology)

Usage:
    python -m training.evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import BEST_PT_CHECKPOINT, DATASET_DIR, ONNX_FP32_PATH, OUTPUT_DIR, MorphologyConfig
from evaluation.metrics import (
    aggregate_metric_dicts,
    compute_binary_segmentation_metrics,
)
from processing.morphology import refine_garment_mask
from processing.preprocessing import load_image_rgb
from processing.segmentation import GarmentSegmenter
from training.dataset import load_splits


def evaluate_methods_on_test(
    dataset_root: Path = DATASET_DIR,
    methods: List[str] | None = None,
    max_samples: int | None = None,
) -> Dict[str, Dict[str, float]]:
    """Run fair head-to-head segmentation comparison on the exact same test set."""
    splits = load_splits(dataset_root / "splits.json")
    test_records = splits["test"]
    if max_samples is not None:
        test_records = test_records[:max_samples]

    if methods is None:
        methods = ["otsu", "hsv", "grabcut", "mini_unet_onnx" if ONNX_FP32_PATH.exists() else "mini_unet_torch"]

    segmenter = GarmentSegmenter()
    morph_cfg = MorphologyConfig()
    results: Dict[str, Dict[str, float]] = {}

    for method in methods:
        raw_metrics = []
        morph_metrics = []
        times_ms = []

        for rec in test_records:
            img_rgb = load_image_rgb(dataset_root / rec["image"])
            gt_mask = cv2.imread(str(dataset_root / rec["mask"]), cv2.IMREAD_GRAYSCALE)
            if gt_mask.shape[:2] != img_rgb.shape[:2]:
                gt_mask = cv2.resize(
                    gt_mask, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST
                )

            seg = segmenter.segment(img_rgb, method=method)
            times_ms.append(seg.elapsed_ms)

            raw_m = compute_binary_segmentation_metrics(seg.binary_mask, gt_mask)
            raw_metrics.append(raw_m)

            refined_mask, _, _ = refine_garment_mask(seg.prob_map, config=morph_cfg)
            morph_m = compute_binary_segmentation_metrics(refined_mask, gt_mask)
            morph_metrics.append(morph_m)

        raw_agg = aggregate_metric_dicts(raw_metrics)
        morph_agg = aggregate_metric_dicts(morph_metrics)
        raw_agg["mean_ms"] = float(np.mean(times_ms))
        morph_agg["mean_ms"] = float(np.mean(times_ms))

        results[f"{method}_raw"] = raw_agg
        results[f"{method}_morphology"] = morph_agg

        print(
            f"[Eval] {method:<16} | RAW: IoU={raw_agg['iou']:.4f} Dice={raw_agg['dice']:.4f} "
            f"| +MORPH: IoU={morph_agg['iou']:.4f} Dice={morph_agg['dice']:.4f} "
            f"| {raw_agg['mean_ms']:.1f} ms/img"
        )

    out_json = OUTPUT_DIR / "benchmarks" / "segmentation_comparison.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    _plot_segmentation_comparison(results, OUTPUT_DIR / "figures" / "segmentation_comparison.png")
    return results


def _plot_segmentation_comparison(results: Dict[str, Dict[str, float]], save_path: Path) -> None:
    labels = list(results.keys())
    ious = [results[k]["iou"] for k in labels]
    dices = [results[k]["dice"] for k in labels]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=130)
    b1 = ax.bar(x - width / 2, ious, width, label="IoU", color="#3b82f6")
    b2 = ax.bar(x + width / 2, dices, width, label="Dice", color="#10b981")

    ax.set_ylabel("Score")
    ax.set_title("Garment Segmentation Comparison on Held-Out Test Set (Raw vs +Morphology)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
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
                va="bottom",
                fontsize=7.5,
            )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate segmentation methods on test set.")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    evaluate_methods_on_test(max_samples=args.max_samples)


if __name__ == "__main__":
    main()
