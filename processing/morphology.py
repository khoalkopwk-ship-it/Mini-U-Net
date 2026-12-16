"""Morphological post-processing and boundary refinement for garment masks.

Implements classical Digital Image Processing operations:
- Probability thresholding
- Erosion & Dilation (elliptical structuring elements)
- Morphological Opening (removes external speckles/noise)
- Morphological Closing (bridges narrow gaps and smooths contour dents)
- Hole filling (prevents bright prints/logos inside a garment from turning into holes)
- Connected Components analysis (removes stray islands)
- Outer-band Gaussian feathering (softens only the perimeter while keeping
  the garment interior 100% opaque so original clothes never bleed through)
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from config import MorphologyConfig


def _make_ellipse_kernel(size: int) -> np.ndarray:
    """Create an odd-sized elliptical structuring element."""
    k = max(1, int(size))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def threshold_probability_map(prob_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert a [0, 1] probability map (or [0, 255] grayscale) to uint8 {0, 255}."""
    arr = prob_map.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return ((arr >= threshold).astype(np.uint8)) * 255


def apply_erosion(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """Shrink foreground boundaries to peel off thin background halo pixels."""
    if iterations <= 0 or kernel_size <= 1:
        return mask.copy()
    kernel = _make_ellipse_kernel(kernel_size)
    return cv2.erode(mask, kernel, iterations=iterations)


def apply_dilation(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    """Expand foreground boundaries to recover thin edges or sleeve cuffs."""
    if iterations <= 0 or kernel_size <= 1:
        return mask.copy()
    kernel = _make_ellipse_kernel(kernel_size)
    return cv2.dilate(mask, kernel, iterations=iterations)


def apply_opening(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Erosion followed by Dilation: removes small isolated foreground specks."""
    if kernel_size <= 1:
        return mask.copy()
    kernel = _make_ellipse_kernel(kernel_size)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def apply_closing(mask: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    """Dilation followed by Erosion: closes small interior gaps and contour notches."""
    if kernel_size <= 1:
        return mask.copy()
    kernel = _make_ellipse_kernel(kernel_size)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes inside the garment mask via border flood-fill."""
    binary = ((mask > 127).astype(np.uint8)) * 255
    h, w = binary.shape[:2]
    # Pad by 1 pixel so border-touching garments still allow external flood-fill
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = binary
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(binary, holes)


def filter_connected_components(
    mask: np.ndarray,
    min_area_ratio: float = 0.02,
    keep_largest_only: bool = True,
) -> Tuple[np.ndarray, int]:
    """Filter disconnected foreground islands using 8-connected component labeling.

    Returns:
        (cleaned_mask_uint8, num_components_before)
    """
    binary = (mask > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary * 255, 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    total_pixels = binary.shape[0] * binary.shape[1]
    min_area = max(16, int(round(total_pixels * min_area_ratio)))

    cleaned = np.zeros_like(binary)
    if keep_largest_only:
        largest_idx = int(np.argmax(areas)) + 1
        cleaned[labels == largest_idx] = 255
    else:
        for idx, area in enumerate(areas, start=1):
            if area >= min_area:
                cleaned[labels == idx] = 255
        if cleaned.max() == 0:
            largest_idx = int(np.argmax(areas)) + 1
            cleaned[labels == largest_idx] = 255

    return cleaned, int(num_labels - 1)


def feather_mask_boundary(
    binary_mask: np.ndarray,
    sigma: float = 2.0,
) -> np.ndarray:
    """Create a soft alpha matte [0, 1] with Gaussian feathering ONLY along the border.

    Crucial design property:
    The interior core of the garment remains strictly 1.0 (completely opaque)
    so the person's original shirt never leaks through, while a narrow boundary
    band transitions smoothly to 0.0 to eliminate jagged aliasing edges.
    """
    binary = ((binary_mask > 127).astype(np.float32))
    if sigma <= 0.1 or binary.max() == 0.0:
        return binary

    ksize = max(3, int(round(sigma * 4)) | 1)
    blurred = cv2.GaussianBlur(binary, (ksize, ksize), sigmaX=sigma)

    # Erode binary mask slightly to lock the interior core at alpha = 1.0
    erode_k = max(3, int(round(sigma * 2)) | 1)
    core = cv2.erode(
        (binary * 255).astype(np.uint8),
        _make_ellipse_kernel(erode_k),
        iterations=1,
    ).astype(np.float32) / 255.0

    # Keep blurred ramp outside core, force core strictly to 1.0, and clip to mask
    soft_alpha = np.maximum(blurred * binary, core)
    return np.clip(soft_alpha, 0.0, 1.0).astype(np.float32)


def refine_garment_mask(
    prob_or_mask: np.ndarray,
    config: MorphologyConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Full morphological post-processing pipeline on a predicted mask.

    Steps:
        1. Probability thresholding
        2. Opening (remove isolated background speckles)
        3. Closing (bridge small contour breaks)
        4. Optional fine Erosion / Dilation
        5. Connected Components filtering
        6. Interior hole filling
        7. Boundary-only Gaussian feathering

    Returns:
        binary_mask: uint8 {0, 255}
        soft_alpha:  float32 [0.0, 1.0]
        stats:       diagnostic dictionary (area ratio, components removed, etc.)
    """
    cfg = config or MorphologyConfig()
    raw_bin = threshold_probability_map(prob_or_mask, threshold=cfg.prob_threshold)
    raw_area = int((raw_bin > 127).sum())

    mask = apply_opening(raw_bin, cfg.open_kernel_size)
    mask = apply_closing(mask, cfg.close_kernel_size)

    if cfg.erode_iterations > 0:
        mask = apply_erosion(mask, kernel_size=3, iterations=cfg.erode_iterations)
    if cfg.dilate_iterations > 0:
        mask = apply_dilation(mask, kernel_size=3, iterations=cfg.dilate_iterations)

    mask, num_components = filter_connected_components(
        mask,
        min_area_ratio=cfg.min_component_area_ratio,
        keep_largest_only=cfg.keep_largest_only,
    )

    if cfg.fill_holes:
        mask = fill_mask_holes(mask)

    soft_alpha = feather_mask_boundary(mask, sigma=cfg.feather_sigma)
    refined_area = int((mask > 127).sum())
    total_px = mask.shape[0] * mask.shape[1]

    stats = {
        "raw_area_ratio": round(raw_area / float(max(1, total_px)), 4),
        "refined_area_ratio": round(refined_area / float(max(1, total_px)), 4),
        "components_before_filter": float(num_components),
    }
    return mask, soft_alpha, stats
