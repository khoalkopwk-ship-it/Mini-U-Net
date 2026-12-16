"""Garment segmentation module supporting classical DIP baselines & Mini U-Net.

Provides:
1. Classical non-AI baselines / fallbacks:
   - Alpha channel extraction (for transparent PNGs)
   - Otsu automatic thresholding (with border-aware polarity detection)
   - HSV background-distance color segmentation
   - GrabCut iterative graph-cut segmentation
2. Deep Learning segmentation (Mini U-Net):
   - ONNX Runtime CPU backend (DEFAULT — zero PyTorch dependency at runtime!)
   - PyTorch CPU/GPU backend (optional, lazily imported for benchmarking)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import ONNX_FP32_PATH, ONNX_INT8_PATH, BEST_PT_CHECKPOINT
from processing.preprocessing import (
    apply_gaussian_denoise,
    preprocess_for_unet,
    unletterbox_prob_map,
)


@dataclass
class SegmentationResult:
    """Output container for any garment segmentation method."""

    prob_map: np.ndarray  # float32 [0, 1], shape (H, W)
    binary_mask: np.ndarray  # uint8 {0, 255}, shape (H, W)
    method_used: str
    elapsed_ms: float
    note: str = ""


def _border_pixels(image: np.ndarray, margin: int = 8) -> np.ndarray:
    """Sample pixels along all four image borders to estimate background statistics."""
    h, w = image.shape[:2]
    m = max(1, min(margin, h // 8, w // 8))
    top = image[:m, :, :].reshape(-1, image.shape[-1])
    bottom = image[-m:, :, :].reshape(-1, image.shape[-1])
    left = image[:, :m, :].reshape(-1, image.shape[-1])
    right = image[:, -m:, :].reshape(-1, image.shape[-1])
    return np.concatenate([top, bottom, left, right], axis=0)


def segment_alpha_channel(
    image_rgb: np.ndarray, alpha_channel: Optional[np.ndarray]
) -> SegmentationResult:
    """Use embedded PNG alpha channel directly when available."""
    t0 = time.perf_counter()
    if alpha_channel is not None and alpha_channel.min() < 250 and alpha_channel.max() > 5:
        prob = alpha_channel.astype(np.float32) / 255.0
        binary = ((prob >= 0.5).astype(np.uint8)) * 255
        return SegmentationResult(
            prob_map=prob,
            binary_mask=binary,
            method_used="alpha",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            note="Extracted from PNG alpha channel.",
        )
    # Fallback to Otsu when image has no transparency
    res = segment_otsu(image_rgb)
    res.note = "No transparent alpha channel found; fell back to Otsu thresholding."
    return res


def segment_otsu(image_rgb: np.ndarray) -> SegmentationResult:
    """Classical Otsu thresholding in perceptual color-distance + luminance space.

    Pure grayscale Otsu fails when a garment is very light (e.g. white shirt on
    light gray background) or dark on dark. We compute per-pixel Euclidean
    distance in CIELAB from the estimated border background color, blur lightly
    with a Gaussian filter, and apply Otsu's optimal between-class variance
    threshold.
    """
    t0 = time.perf_counter()
    denoised = apply_gaussian_denoise(image_rgb, kernel_size=5)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = _border_pixels(lab, margin=10)
    bg_median = np.median(border, axis=0)

    # Distance from background color in perceptual LAB space
    dist = np.linalg.norm(lab - bg_median[None, None, :], axis=2)
    max_dist = float(np.percentile(dist, 99.5))
    if max_dist < 1e-5:
        # Degenerate uniform image -> fallback to grayscale Otsu
        gray = cv2.cvtColor(denoised, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        prob = binary.astype(np.float32) / 255.0
    else:
        dist_u8 = np.clip((dist / max_dist) * 255.0, 0, 255).astype(np.uint8)
        thresh_val, binary = cv2.threshold(
            dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # Ensure foreground is not the border itself
        border_fg_ratio = float(
            np.mean(
                np.concatenate(
                    [binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]]
                )
                > 127
            )
        )
        if border_fg_ratio > 0.65:
            binary = cv2.bitwise_not(binary)
        prob = np.clip(dist_u8.astype(np.float32) / max(1.0, float(thresh_val) * 2.0), 0.0, 1.0)
        # Keep binary consistent with probability >= 0.5
        prob = np.where(binary > 127, np.maximum(prob, 0.55), np.minimum(prob, 0.45)).astype(np.float32)

    return SegmentationResult(
        prob_map=prob,
        binary_mask=binary,
        method_used="otsu",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        note="Border-aware LAB distance + Otsu thresholding.",
    )


def segment_hsv(image_rgb: np.ndarray) -> SegmentationResult:
    """Classical HSV color-space segmentation relative to border background statistics."""
    t0 = time.perf_counter()
    denoised = apply_gaussian_denoise(image_rgb, kernel_size=5)
    hsv = cv2.cvtColor(denoised, cv2.COLOR_RGB2HSV).astype(np.float32)
    border = _border_pixels(hsv, margin=10)

    bg_med = np.median(border, axis=0)
    bg_std = np.std(border, axis=0)

    # Circular Hue difference in [0, 90] (OpenCV Hue is [0, 179])
    dh = np.abs(hsv[:, :, 0] - bg_med[0])
    dh = np.minimum(dh, 180.0 - dh) / 90.0
    ds = np.abs(hsv[:, :, 1] - bg_med[1]) / 255.0
    dv = np.abs(hsv[:, :, 2] - bg_med[2]) / 255.0

    # Down-weight Hue when background is near-achromatic (low saturation, e.g. white/gray)
    hue_weight = float(np.clip(bg_med[1] / 60.0, 0.05, 1.0))
    score = hue_weight * dh + 0.9 * ds + 0.9 * dv

    # Adaptive threshold based on border background spread
    border_noise = float(
        hue_weight * (bg_std[0] / 90.0)
        + 0.9 * (bg_std[1] / 255.0)
        + 0.9 * (bg_std[2] / 255.0)
    )
    thresh = max(0.08, min(0.35, border_noise * 2.5 + 0.07))

    prob = np.clip(score / (thresh * 2.0), 0.0, 1.0).astype(np.float32)
    binary = ((score >= thresh).astype(np.uint8)) * 255

    return SegmentationResult(
        prob_map=prob,
        binary_mask=binary,
        method_used="hsv",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        note=f"Adaptive HSV border-distance segmentation (thresh={thresh:.3f}).",
    )


def segment_grabcut(
    image_rgb: np.ndarray,
    iterations: int = 5,
    max_work_dim: int = 384,
) -> SegmentationResult:
    """Classical GrabCut segmentation initialized with border-aware mask/rectangle.

    Runs on a scaled working copy (<= max_work_dim) for fast CPU latency and
    upsamples the foreground mask cleanly back to input resolution.
    """
    t0 = time.perf_counter()
    orig_h, orig_w = image_rgb.shape[:2]
    scale = min(1.0, max_work_dim / float(max(orig_h, orig_w)))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(32, int(round(orig_h * scale)))
    work_bgr = cv2.cvtColor(
        cv2.resize(image_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2BGR,
    )

    # Seed GrabCut with an inner rectangle (margins of 4% around border)
    mx = max(2, int(round(work_w * 0.04)))
    my = max(2, int(round(work_h * 0.04)))
    rect = (mx, my, max(4, work_w - 2 * mx), max(4, work_h - 2 * my))

    gc_mask = np.zeros((work_h, work_w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    try:
        cv2.grabCut(
            work_bgr,
            gc_mask,
            rect,
            bgd_model,
            fgd_model,
            iterations,
            cv2.GC_INIT_WITH_RECT,
        )
        fg = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
    except cv2.error:
        # Fallback cleanly to Otsu if GrabCut encounters degenerate color GMM
        res = segment_otsu(image_rgb)
        res.note = "GrabCut GMM degenerated; fell back to Otsu."
        return res

    if fg.shape[:2] != (orig_h, orig_w):
        fg = cv2.resize(fg, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    prob = (fg > 127).astype(np.float32)
    return SegmentationResult(
        prob_map=prob,
        binary_mask=fg,
        method_used="grabcut",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        note=f"GrabCut ({iterations} iters, work_size={work_w}x{work_h}).",
    )


class MiniUNetONNXSegmenter:
    """Pure ONNX Runtime CPU segmenter (NO PyTorch dependency required)."""

    def __init__(
        self,
        onnx_path: Path = ONNX_FP32_PATH,
        input_size: int = 256,
        prob_threshold: float = 0.5,
        intra_op_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = intra_op_threads

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Auto-detect fixed input spatial resolution if baked into the ONNX graph
        in_shape = self.session.get_inputs()[0].shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int):
            self.input_size = int(in_shape[2])
        else:
            self.input_size = int(input_size)
        self.prob_threshold = prob_threshold

    def segment(
        self, image_rgb: np.ndarray, threshold: Optional[float] = None
    ) -> SegmentationResult:
        t0 = time.perf_counter()
        thresh = self.prob_threshold if threshold is None else threshold
        tensor, meta = preprocess_for_unet(image_rgb, input_size=self.input_size)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        # Numerically stable sigmoid in NumPy
        logits_2d = np.clip(logits[0, 0].astype(np.float32), -30.0, 30.0)
        prob_small = 1.0 / (1.0 + np.exp(-logits_2d))
        prob_map = unletterbox_prob_map(prob_small, meta)
        binary = ((prob_map >= thresh).astype(np.uint8)) * 255
        elapsed = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            prob_map=prob_map,
            binary_mask=binary,
            method_used=f"mini_unet_onnx ({self.onnx_path.name})",
            elapsed_ms=elapsed,
            note=f"ONNX Runtime CPU ({self.input_size}x{self.input_size}).",
        )


class MiniUNetTorchSegmenter:
    """PyTorch Mini U-Net segmenter (lazy torch import for training/benchmarking)."""

    def __init__(
        self,
        checkpoint_path: Path = BEST_PT_CHECKPOINT,
        input_size: int = 256,
        prob_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        import torch
        from models.mini_unet import MiniUNet

        self.torch = torch
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"PyTorch checkpoint not found: {self.checkpoint_path}")

        ckpt = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
        model_cfg = ckpt.get("model_config", {})
        self.input_size = int(ckpt.get("input_size", input_size))
        self.prob_threshold = prob_threshold
        self.device = torch.device(device)

        self.model = MiniUNet(
            in_channels=model_cfg.get("in_channels", 3),
            out_channels=model_cfg.get("out_channels", 1),
            encoder_channels=tuple(model_cfg.get("encoder_channels", (16, 32, 64))),
            bottleneck_channels=model_cfg.get("bottleneck_channels", 128),
            upsample_mode=model_cfg.get("upsample_mode", "bilinear"),
        ).to(self.device)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()

    def segment(
        self, image_rgb: np.ndarray, threshold: Optional[float] = None
    ) -> SegmentationResult:
        t0 = time.perf_counter()
        thresh = self.prob_threshold if threshold is None else threshold
        tensor_np, meta = preprocess_for_unet(image_rgb, input_size=self.input_size)
        with self.torch.no_grad():
            inp = self.torch.from_numpy(tensor_np).to(self.device)
            prob_small = self.model.predict_proba(inp)[0, 0].cpu().numpy()
        prob_map = unletterbox_prob_map(prob_small, meta)
        binary = ((prob_map >= thresh).astype(np.uint8)) * 255
        elapsed = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            prob_map=prob_map,
            binary_mask=binary,
            method_used=f"mini_unet_torch ({self.checkpoint_path.name})",
            elapsed_ms=elapsed,
            note=f"PyTorch {self.device} ({self.input_size}x{self.input_size}).",
        )


class GarmentSegmenter:
    """Unified garment segmentation manager with cached neural sessions & fallbacks."""

    def __init__(
        self,
        onnx_fp32_path: Path = ONNX_FP32_PATH,
        onnx_int8_path: Path = ONNX_INT8_PATH,
        torch_ckpt_path: Path = BEST_PT_CHECKPOINT,
    ) -> None:
        self.onnx_fp32_path = Path(onnx_fp32_path)
        self.onnx_int8_path = Path(onnx_int8_path)
        self.torch_ckpt_path = Path(torch_ckpt_path)
        self._cache: Dict[str, object] = {}

    def _get_onnx(self, path: Path) -> Optional[MiniUNetONNXSegmenter]:
        key = f"onnx::{path}"
        if key not in self._cache:
            if not path.exists():
                return None
            self._cache[key] = MiniUNetONNXSegmenter(onnx_path=path)
        return self._cache[key]  # type: ignore[return-value]

    def _get_torch(self, path: Path) -> Optional[MiniUNetTorchSegmenter]:
        key = f"torch::{path}"
        if key not in self._cache:
            if not path.exists():
                return None
            self._cache[key] = MiniUNetTorchSegmenter(checkpoint_path=path)
        return self._cache[key]  # type: ignore[return-value]

    def segment(
        self,
        image_rgb: np.ndarray,
        method: str = "mini_unet_onnx",
        alpha_channel: Optional[np.ndarray] = None,
        threshold: float = 0.5,
    ) -> SegmentationResult:
        """Segment garment foreground using the selected method with safe fallback."""
        m = method.lower().strip()

        if m == "alpha":
            return segment_alpha_channel(image_rgb, alpha_channel)
        if m == "otsu":
            return segment_otsu(image_rgb)
        if m == "hsv":
            return segment_hsv(image_rgb)
        if m == "grabcut":
            return segment_grabcut(image_rgb)

        if m in ("mini_unet_onnx", "mini_unet", "onnx"):
            seg = self._get_onnx(self.onnx_fp32_path)
            if seg is not None:
                return seg.segment(image_rgb, threshold=threshold)
            # Try PyTorch checkpoint before falling back to GrabCut
            tseg = self._get_torch(self.torch_ckpt_path)
            if tseg is not None:
                res = tseg.segment(image_rgb, threshold=threshold)
                res.note = "ONNX not exported yet; used PyTorch Mini U-Net."
                return res
            res = segment_grabcut(image_rgb)
            res.note = "No trained Mini U-Net found; fell back to GrabCut."
            return res

        if m in ("mini_unet_int8", "onnx_int8"):
            seg = self._get_onnx(self.onnx_int8_path)
            if seg is not None:
                return seg.segment(image_rgb, threshold=threshold)
            seg_fp32 = self._get_onnx(self.onnx_fp32_path)
            if seg_fp32 is not None:
                res = seg_fp32.segment(image_rgb, threshold=threshold)
                res.note = "INT8 ONNX not found; used FP32 ONNX."
                return res
            res = segment_grabcut(image_rgb)
            res.note = "No ONNX checkpoint found; fell back to GrabCut."
            return res

        if m in ("mini_unet_torch", "pytorch"):
            tseg = self._get_torch(self.torch_ckpt_path)
            if tseg is not None:
                return tseg.segment(image_rgb, threshold=threshold)
            res = segment_grabcut(image_rgb)
            res.note = "No PyTorch checkpoint found; fell back to GrabCut."
            return res

        raise ValueError(
            f"Unknown segmentation method '{method}'. Choose from: "
            "mini_unet_onnx, mini_unet_int8, mini_unet_torch, otsu, hsv, grabcut, alpha."
        )
