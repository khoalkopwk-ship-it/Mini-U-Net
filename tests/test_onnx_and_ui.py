"""Tests for ONNX Runtime CPU inference (torch-free runtime) and Gradio UI build."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from config import ONNX_FP32_PATH
from ui.interface import build_interface


def test_gradio_interface_builds_cleanly():
    demo = build_interface()
    assert demo is not None


def test_onnx_inference_requires_no_pytorch_import():
    if not ONNX_FP32_PATH.exists():
        return
    code = (
        "import sys, numpy as np; "
        "from processing.segmentation import MiniUNetONNXSegmenter; "
        "seg = MiniUNetONNXSegmenter(); "
        "img = np.full((320, 240, 3), 240, dtype=np.uint8); "
        "img[60:260, 60:180] = [50, 90, 170]; "
        "res = seg.segment(img); "
        "assert res.binary_mask.shape == (320, 240); "
        "assert 'torch' not in sys.modules, 'PyTorch must NOT be imported by ONNX runtime!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"
