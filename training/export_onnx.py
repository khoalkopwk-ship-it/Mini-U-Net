"""Export trained Mini U-Net to ONNX (FP32 + optional INT8 Quantization) and benchmark.

Performs (Section 11):
1. Export PyTorch checkpoint (`checkpoints/mini_unet_best.pt`) -> `checkpoints/mini_unet.onnx`
2. Validate ONNX graph integrity (`onnx.checker.check_model`)
3. Verify numerical parity (max absolute logit diff PyTorch vs ONNX Runtime CPU)
4. Attempt dynamic INT8 quantization (`checkpoints/mini_unet_int8.onnx`)
5. Benchmark PyTorch CPU vs ONNX FP32 vs ONNX INT8 on:
   - Model file size (MB)
   - Parameter count
   - Wall-clock CPU latency (mean/median/p95 ms) & RAM (MB)
   - Held-out Test-set IoU & Dice accuracy before & after optimization!

Usage:
    python -m training.export_onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from config import (
    BEST_PT_CHECKPOINT,
    DATASET_DIR,
    ONNX_FP32_PATH,
    ONNX_INT8_PATH,
    OUTPUT_DIR,
)
from evaluation.metrics import (
    aggregate_metric_dicts,
    benchmark_callable,
    compute_binary_segmentation_metrics,
)
from models.mini_unet import MiniUNet, count_parameters
from processing.preprocessing import load_image_rgb
from processing.segmentation import MiniUNetONNXSegmenter, MiniUNetTorchSegmenter
from training.dataset import load_splits


def export_to_onnx(
    ckpt_path: Path = BEST_PT_CHECKPOINT,
    onnx_fp32_path: Path = ONNX_FP32_PATH,
    onnx_int8_path: Path = ONNX_INT8_PATH,
    quantize_int8: bool = True,
) -> Dict[str, object]:
    """Export FP32 ONNX, optionally quantize to INT8, and run accuracy/speed benchmarks."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Run `python -m training.train` first."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_config"]
    input_size = int(ckpt.get("input_size", 256))

    model = MiniUNet(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        encoder_channels=tuple(model_cfg["encoder_channels"]),
        bottleneck_channels=model_cfg["bottleneck_channels"],
        upsample_mode=model_cfg.get("upsample_mode", "bilinear"),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    params = count_parameters(model)

    dummy_input = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)

    # Export with legacy TorchScript exporter (dynamo=False) for clean single-file ONNX
    # compatible with onnxruntime quantization and zero external data files
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_fp32_path))
    onnx.checker.check_model(onnx_model)
    print(f"[Export] Validated FP32 ONNX model -> {onnx_fp32_path} ({onnx_fp32_path.stat().st_size / 1024:.1f} KB)")

    # Verify numerical parity between PyTorch and ONNX Runtime CPU
    with torch.no_grad():
        pt_out = model(dummy_input).numpy()
    sess_fp32 = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess_fp32.run(["logits"], {"image": dummy_input.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"[Export] Max abs logit diff (PyTorch vs ONNX FP32): {max_abs_diff:.6e}")

    # Optional INT8 dynamic quantization (conv/matmul weights)
    int8_exported = False
    int8_note = "Skipped"
    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(
                model_input=str(onnx_fp32_path),
                model_output=str(onnx_int8_path),
                weight_type=QuantType.QUInt8,
            )
            # Smoke-test quantized model on dummy input
            sess_int8 = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])
            _ = sess_int8.run(["logits"], {"image": dummy_input.numpy()})
            int8_exported = True
            int8_note = "Dynamic QUInt8 quantization succeeded."
            print(f"[Export] Quantized INT8 ONNX model -> {onnx_int8_path} ({onnx_int8_path.stat().st_size / 1024:.1f} KB)")
        except Exception as exc:
            int8_note = f"INT8 quantization failed/incompatible on CPU Conv ops: {exc}"
            print(f"[Export] Warning: {int8_note}")

    # -------------------------------------------------------------------------
    # Benchmark Latency, Memory, File Size, and Test-Set Accuracy
    # -------------------------------------------------------------------------
    pt_seg = MiniUNetTorchSegmenter(checkpoint_path=ckpt_path, input_size=input_size, device="cpu")
    fp32_seg = MiniUNetONNXSegmenter(onnx_path=onnx_fp32_path, input_size=input_size)
    int8_seg = (
        MiniUNetONNXSegmenter(onnx_path=onnx_int8_path, input_size=input_size)
        if int8_exported
        else None
    )

    sample_img = np.random.randint(0, 255, size=(512, 384, 3), dtype=np.uint8)
    bench_pt = benchmark_callable(lambda: pt_seg.segment(sample_img), warmup=5, runs=30)
    bench_fp32 = benchmark_callable(lambda: fp32_seg.segment(sample_img), warmup=5, runs=30)
    bench_int8 = (
        benchmark_callable(lambda: int8_seg.segment(sample_img), warmup=5, runs=30)
        if int8_seg is not None
        else None
    )

    # Evaluate test-set accuracy parity if splits.json exists
    accuracy_report: Dict[str, Dict[str, float]] = {}
    splits_path = DATASET_DIR / "splits.json"
    if splits_path.exists():
        test_records = load_splits(splits_path)["test"]
        for name, seg in (
            ("pytorch_cpu", pt_seg),
            ("onnx_fp32", fp32_seg),
            ("onnx_int8", int8_seg),
        ):
            if seg is None:
                continue
            metrics = []
            for rec in test_records:
                img = load_image_rgb(DATASET_DIR / rec["image"])
                gt = cv2.imread(str(DATASET_DIR / rec["mask"]), cv2.IMREAD_GRAYSCALE)
                if gt.shape[:2] != img.shape[:2]:
                    gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                res = seg.segment(img)
                metrics.append(compute_binary_segmentation_metrics(res.binary_mask, gt))
            accuracy_report[name] = aggregate_metric_dicts(metrics)

    report = {
        "input_size": input_size,
        "param_counts": params,
        "max_abs_diff_pt_vs_onnx_fp32": max_abs_diff,
        "file_sizes_mb": {
            "pytorch_pt": round(ckpt_path.stat().st_size / (1024 * 1024), 4),
            "onnx_fp32": round(onnx_fp32_path.stat().st_size / (1024 * 1024), 4),
            "onnx_int8": round(onnx_int8_path.stat().st_size / (1024 * 1024), 4)
            if int8_exported
            else None,
        },
        "latency_benchmark": {
            "pytorch_cpu": bench_pt,
            "onnx_fp32": bench_fp32,
            "onnx_int8": bench_int8,
        },
        "test_accuracy": accuracy_report,
        "int8_status": int8_note,
    }

    out_path = OUTPUT_DIR / "benchmarks" / "onnx_optimization_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Optimization Benchmark Summary ===")
    print(f"PyTorch CPU : {bench_pt['mean_ms']:.2f} ms | Size={report['file_sizes_mb']['pytorch_pt']:.3f} MB")
    print(f"ONNX FP32   : {bench_fp32['mean_ms']:.2f} ms | Size={report['file_sizes_mb']['onnx_fp32']:.3f} MB")
    if bench_int8 is not None:
        print(f"ONNX INT8   : {bench_int8['mean_ms']:.2f} ms | Size={report['file_sizes_mb']['onnx_int8']:.3f} MB")
    if accuracy_report:
        for k, v in accuracy_report.items():
            print(f"  Accuracy [{k:<11}] -> IoU={v['iou']:.4f}, Dice={v['dice']:.4f}")
    print(f"[Export] Saved full benchmark -> {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Mini U-Net to ONNX and benchmark CPU inference.")
    parser.add_argument("--checkpoint", type=Path, default=BEST_PT_CHECKPOINT)
    parser.add_argument("--output-fp32", type=Path, default=ONNX_FP32_PATH)
    parser.add_argument("--output-int8", type=Path, default=ONNX_INT8_PATH)
    parser.add_argument("--no-int8", action="store_true")
    args = parser.parse_args()

    export_to_onnx(
        ckpt_path=args.checkpoint,
        onnx_fp32_path=args.output_fp32,
        onnx_int8_path=args.output_int8,
        quantize_int8=not args.no_int8,
    )


if __name__ == "__main__":
    main()
