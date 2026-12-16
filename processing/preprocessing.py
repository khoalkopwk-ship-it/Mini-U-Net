"""Image preprocessing utilities for Lightweight Virtual Try-On V3.

Handles RGB/RGBA loading, aspect-ratio preserving resizing, letterboxing for
square neural network inputs, Gaussian noise reduction, and nearest-neighbor
binary mask resizing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LetterboxMeta:
    """Metadata needed to invert letterbox padding back to original coordinates."""

    orig_h: int
    orig_w: int
    target_size: int
    scaled_h: int
    scaled_w: int
    pad_top: int
    pad_left: int


def load_image_rgb(source: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """Load an image into an RGB uint8 NumPy array of shape (H, W, 3)."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return np.ascontiguousarray(arr.astype(np.uint8))

    if isinstance(source, Image.Image):
        return np.ascontiguousarray(np.array(source.convert("RGB"), dtype=np.uint8))

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as img:
        return np.ascontiguousarray(np.array(img.convert("RGB"), dtype=np.uint8))


def load_image_with_alpha(
    source: Union[str, Path, np.ndarray, Image.Image],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load an RGB image plus its optional alpha channel (H, W) uint8 if present."""
    if isinstance(source, np.ndarray):
        if source.ndim == 3 and source.shape[2] == 4:
            return (
                np.ascontiguousarray(source[:, :, :3].astype(np.uint8)),
                np.ascontiguousarray(source[:, :, 3].astype(np.uint8)),
            )
        return load_image_rgb(source), None

    if isinstance(source, Image.Image):
        if "A" in source.getbands():
            rgba = np.array(source.convert("RGBA"), dtype=np.uint8)
            return np.ascontiguousarray(rgba[:, :, :3]), np.ascontiguousarray(
                rgba[:, :, 3]
            )
        return load_image_rgb(source), None

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as img:
        if "A" in img.getbands():
            rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
            return np.ascontiguousarray(rgba[:, :, :3]), np.ascontiguousarray(
                rgba[:, :, 3]
            )
        return np.ascontiguousarray(np.array(img.convert("RGB"), dtype=np.uint8)), None


def resize_max_dim(image: np.ndarray, max_dim: int = 768) -> np.ndarray:
    """Downscale an image so max(H, W) <= max_dim while preserving aspect ratio."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy()
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def apply_gaussian_denoise(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply light Gaussian smoothing to suppress high-frequency sensor noise.

    DIP Role: Convolving with a small isotropic Gaussian kernel attenuates
    pixel-level noise before thresholding, GrabCut, or edge detection without
    significantly blurring garment boundaries.
    """
    if kernel_size <= 1:
        return image.copy()
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)


def resize_binary_mask(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Resize a binary mask strictly using NEAREST-NEIGHBOR interpolation.

    Prevents intermediate gray artifacts (values between 0 and 255) on binary
    ground-truth or segmentation masks.
    """
    target_h, target_w = target_hw
    if mask.shape[:2] == (target_h, target_w):
        return ((mask > 127).astype(np.uint8)) * 255
    resized = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return ((resized > 127).astype(np.uint8)) * 255


def letterbox_image(
    image: np.ndarray,
    target_size: int = 256,
    pad_color: Optional[Tuple[int, int, int]] = None,
) -> Tuple[np.ndarray, LetterboxMeta]:
    """Resize image preserving aspect ratio and pad to (target_size, target_size).

    If pad_color is None, estimates the background color from the image border
    so padding blends naturally into the garment's background.
    """
    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    scaled_w = max(1, int(round(orig_w * scale)))
    scaled_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (scaled_w, scaled_h), interpolation=interp)

    if pad_color is None:
        # Median of the 4 image border edges approximates studio/background color
        border_pixels = np.concatenate(
            [image[0, :, :], image[-1, :, :], image[:, 0, :], image[:, -1, :]],
            axis=0,
        )
        med = np.median(border_pixels, axis=0).astype(np.uint8)
        pad_color = (int(med[0]), int(med[1]), int(med[2]))

    canvas = np.full((target_size, target_size, 3), pad_color, dtype=np.uint8)
    pad_top = (target_size - scaled_h) // 2
    pad_left = (target_size - scaled_w) // 2
    canvas[pad_top : pad_top + scaled_h, pad_left : pad_left + scaled_w] = resized

    meta = LetterboxMeta(
        orig_h=orig_h,
        orig_w=orig_w,
        target_size=target_size,
        scaled_h=scaled_h,
        scaled_w=scaled_w,
        pad_top=pad_top,
        pad_left=pad_left,
    )
    return canvas, meta


def unletterbox_prob_map(prob_map: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Crop letterbox padding and resize probability map back to original (H, W)."""
    cropped = prob_map[
        meta.pad_top : meta.pad_top + meta.scaled_h,
        meta.pad_left : meta.pad_left + meta.scaled_w,
    ]
    restored = cv2.resize(
        cropped.astype(np.float32),
        (meta.orig_w, meta.orig_h),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(restored, 0.0, 1.0)


def preprocess_for_unet(
    image_rgb: np.ndarray, input_size: int = 256
) -> Tuple[np.ndarray, LetterboxMeta]:
    """Prepare an RGB uint8 image as NCHW float32 tensor in [0, 1] for Mini U-Net."""
    canvas, meta = letterbox_image(image_rgb, target_size=input_size)
    tensor = canvas.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]  # (1, 3, S, S)
    return np.ascontiguousarray(tensor), meta
