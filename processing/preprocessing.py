"""Image preprocessing, PNG alpha inspection, and input validation utilities.

Handles:
- Safe RGB/RGBA loading (including palette PNGs `mode="P"` with transparency info)
- Alpha channel semantic analysis (`missing`, `all_transparent`, `all_opaque`, `informative`)
- Semi-transparent border RGB color-fringe decontamination before geometric warping
- Aspect-ratio preserving resize, letterboxing, Gaussian denoise, and strictly
  nearest-neighbor binary mask resizing
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


class InputValidationError(ValueError):
    """Actionable input error surfaced cleanly in CLI and Gradio UI."""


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


def _validate_array(arr: np.ndarray, label: str = "Image") -> np.ndarray:
    if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0:
        raise InputValidationError(f"{label} bị rỗng hoặc không hợp lệ.")
    if arr.ndim not in (2, 3):
        raise InputValidationError(
            f"{label} phải có 2 hoặc 3 chiều (nhận được shape={arr.shape})."
        )
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise InputValidationError(
            f"{label} quá nhỏ ({arr.shape[1]}x{arr.shape[0]} px; cần tối thiểu 8x8 px)."
        )
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise InputValidationError(f"{label} chứa giá trị NaN hoặc vô cực.")
        if float(arr.max()) <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _pil_has_transparency(img: Image.Image) -> bool:
    """Detect alpha or palette/keyed transparency on any PIL image (RGBA, LA, PA, P)."""
    if "A" in img.getbands():
        return True
    if getattr(img, "has_transparency_data", False):
        return True
    if "transparency" in img.info:
        return True
    return False


def analyze_alpha_channel(alpha: Optional[np.ndarray]) -> str:
    """Classify an optional uint8 alpha channel into four explicit states.

    Returns:
        - "missing":         no alpha channel present
        - "all_transparent": alpha == 0 everywhere (no visible garment pixels!)
        - "all_opaque":      alpha >= 250 everywhere (carries no foreground/background separation)
        - "informative":     meaningful transparency separating foreground from background
    """
    if alpha is None:
        return "missing"
    a_min = int(alpha.min())
    a_max = int(alpha.max())
    if a_max == 0:
        return "all_transparent"
    if a_min >= 250:
        return "all_opaque"
    # Require at least a tiny fraction of transparent pixels (< 250) and visible pixels (> 0)
    bg_ratio = float((alpha < 250).mean())
    fg_ratio = float((alpha > 10).mean())
    if fg_ratio < 0.002:
        return "all_transparent"
    if bg_ratio < 0.005:
        return "all_opaque"
    return "informative"


def decontaminate_alpha_fringe(
    rgb: np.ndarray,
    soft_alpha: np.ndarray,
    opaque_thresh: float = 0.85,
    dilate_radius: int = 3,
) -> np.ndarray:
    """Eliminate matte color halos on semi-transparent PNG edges prior to warping.

    Semi-transparent pixels (0 < alpha < opaque_thresh) in PNG cutouts often
    blend toward white or black background matte colors. Replacing their RGB
    values with the nearest opaque interior garment color (via small iterative
    dilation from `alpha >= opaque_thresh`) prevents white/dark border fringes
    during bilinear geometric warping while leaving opaque interior pixels
    completely untouched.
    """
    alpha = np.clip(soft_alpha.astype(np.float32), 0.0, 1.0)
    opaque = alpha >= opaque_thresh
    semi = (alpha > 0.01) & (~opaque)
    if not np.any(semi) or not np.any(opaque):
        return rgb.copy()

    work = rgb.copy()
    valid = opaque.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for _ in range(max(1, dilate_radius)):
        if not np.any(semi & (~valid)):
            break
        # Dilate valid mask and compute local average of valid RGB neighbors
        valid_f = valid.astype(np.float32)
        denom = cv2.blur(valid_f, (3, 3))
        num = cv2.blur(work.astype(np.float32) * valid_f[:, :, None], (3, 3))
        new_valid = cv2.dilate(valid.astype(np.uint8), kernel, iterations=1) > 0
        fill_zone = new_valid & (~valid) & (denom > 1e-5)
        if not np.any(fill_zone):
            break
        work[fill_zone] = np.clip(
            num[fill_zone] / denom[fill_zone, None], 0.0, 255.0
        ).astype(np.uint8)
        valid = valid | fill_zone

    out = rgb.copy()
    out[semi] = work[semi]
    return out


def load_image_rgb(
    source: Union[str, Path, np.ndarray, Image.Image], label: str = "Ảnh"
) -> np.ndarray:
    """Load an image into a validated RGB uint8 NumPy array of shape (H, W, 3)."""
    rgb, _ = load_image_with_alpha(source, label=label)
    return rgb


def load_image_with_alpha(
    source: Union[str, Path, np.ndarray, Image.Image], label: str = "Ảnh"
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load an RGB image plus its optional alpha channel (H, W) uint8 if present.

    Supports RGBA, LA, PA, and palette PNG (`mode="P"`) with transparency data.
    Raises `InputValidationError` with actionable messages on missing/corrupt inputs.
    """
    if source is None:
        raise InputValidationError(f"{label} chưa được cung cấp.")

    if isinstance(source, np.ndarray):
        arr = _validate_array(source, label=label)
        if arr.ndim == 2:
            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)), None
        channels = arr.shape[2]
        if channels == 3:
            return np.ascontiguousarray(arr), None
        if channels == 4:
            return (
                np.ascontiguousarray(arr[:, :, :3]),
                np.ascontiguousarray(arr[:, :, 3]),
            )
        if channels == 1:
            return np.ascontiguousarray(cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)), None
        raise InputValidationError(
            f"{label} có số kênh màu không hỗ trợ: {channels} (chỉ hỗ trợ 1, 3 hoặc 4 kênh)."
        )

    if isinstance(source, Image.Image):
        if source.width < 8 or source.height < 8:
            raise InputValidationError(
                f"{label} quá nhỏ ({source.width}x{source.height} px; cần tối thiểu 8x8 px)."
            )
        if _pil_has_transparency(source):
            rgba = np.array(source.convert("RGBA"), dtype=np.uint8)
            return np.ascontiguousarray(rgba[:, :, :3]), np.ascontiguousarray(rgba[:, :, 3])
        return np.ascontiguousarray(np.array(source.convert("RGB"), dtype=np.uint8)), None

    path = Path(source)
    if not path.exists():
        raise InputValidationError(f"Không tìm thấy tệp {label.lower()}: {path}")
    if not path.is_file():
        raise InputValidationError(f"Đường dẫn {label.lower()} không phải tệp hợp lệ: {path}")

    try:
        with Image.open(path) as img:
            img.load()
            if img.width < 8 or img.height < 8:
                raise InputValidationError(
                    f"{label} quá nhỏ ({img.width}x{img.height} px; cần tối thiểu 8x8 px)."
                )
            if _pil_has_transparency(img):
                rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
                return (
                    np.ascontiguousarray(rgba[:, :, :3]),
                    np.ascontiguousarray(rgba[:, :, 3]),
                )
            return (
                np.ascontiguousarray(np.array(img.convert("RGB"), dtype=np.uint8)),
                None,
            )
    except InputValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputValidationError(
            f"Không thể đọc {label.lower()} '{path.name}' (tệp bị hỏng hoặc sai định dạng ảnh): {exc}"
        ) from exc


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
    """Apply light Gaussian smoothing to suppress high-frequency sensor noise."""
    if kernel_size <= 1:
        return image.copy()
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)


def resize_binary_mask(mask: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Resize a binary mask strictly using NEAREST-NEIGHBOR interpolation."""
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
    """Resize image preserving aspect ratio and pad to (target_size, target_size)."""
    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    scaled_w = max(1, int(round(orig_w * scale)))
    scaled_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (scaled_w, scaled_h), interpolation=interp)

    if pad_color is None:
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
