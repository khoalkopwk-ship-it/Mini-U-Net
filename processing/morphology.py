"""Morphological post-processing and boundary refinement for garment masks.

Implements classical Digital Image Processing operations in explicit order:
1. Probability thresholding -> binary mask {0, 255}
2. Morphological Opening (elliptical kernel — removes isolated speckles)
3. Morphological Closing (elliptical kernel — seals small contour notches)
4. Optional fine Erosion / Dilation
5. Connected Components filtering (keeps primary garment, removes stray islands)
6. Area-bounded Hole Filling (fills small interior print/logo dropouts WITHOUT
   filling legitimate large openings such as deep collars, sleeve loops, or cutouts!)
7. Outer-band Gaussian Feathering (preserves strictly opaque core alpha = 1.0)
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


def apply_opening(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Erosion followed by Dilation: removes small isolated foreground specks."""
    if kernel_size <= 1:
        return mask.copy()
    kernel = _make_ellipse_kernel(kernel_size)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def apply_closing(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Dilation followed by Erosion: closes small interior gaps and contour notches."""
    if kernel_size <= 1:
        return mask.copy()
    kernel = _make_ellipse_kernel(kernel_size)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def fill_mask_holes(
    mask: np.ndarray,
    max_hole_area_ratio: float = 1.0,
) -> np.ndarray:
    """Fill enclosed background holes inside the garment mask via border flood-fill.

    When `max_hole_area_ratio < 1.0`, only enclosed holes whose area is <=
    `max_hole_area_ratio * total_image_area` are filled — protecting valid large
    gaps (e.g., arms-akimbo sleeve loops or large decorative cutouts) from being
    incorrectly sealed!
    """
    binary = ((mask > 127).astype(np.uint8)) * 255
    if binary.max() == 0:
        return binary

    h, w = binary.shape[:2]
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = binary
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]

    if holes.max() == 0:
        return binary

    if max_hole_area_ratio >= 1.0:
        return cv2.bitwise_or(binary, holes)

    # Filter individual enclosed holes by area so large valid gaps stay open
    max_hole_px = max(16, int(round(h * w * float(max_hole_area_ratio))))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (holes > 127).astype(np.uint8), connectivity=8
    )
    filtered_holes = np.zeros_like(binary)
    for idx in range(1, num_labels):
        if int(stats[idx, cv2.CC_STAT_AREA]) <= max_hole_px:
            filtered_holes[labels == idx] = 255

    return cv2.bitwise_or(binary, filtered_holes)


def filter_connected_components(
    mask: np.ndarray,
    min_area_ratio: float = 0.015,
    keep_largest_only: bool = True,
) -> Tuple[np.ndarray, int]:
    """Filter disconnected foreground islands using 8-connected component labeling."""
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
    sigma: float = 1.8,
) -> np.ndarray:
    """Create a soft alpha matte [0, 1] with Gaussian feathering ONLY along the border.

    The interior core stays strictly 1.0 (completely opaque) so original clothes
    never bleed through.
    """
    binary = (binary_mask > 127).astype(np.float32)
    if sigma <= 0.1 or binary.max() == 0.0:
        return binary

    ksize = max(3, int(round(sigma * 4)) | 1)
    blurred = cv2.GaussianBlur(binary, (ksize, ksize), sigmaX=sigma)

    erode_k = max(3, int(round(sigma * 2)) | 1)
    core = (
        cv2.erode(
            (binary * 255).astype(np.uint8),
            _make_ellipse_kernel(erode_k),
            iterations=1,
        ).astype(np.float32)
        / 255.0
    )

    soft_alpha = np.maximum(blurred * binary, core)
    return np.clip(soft_alpha, 0.0, 1.0).astype(np.float32)


def refine_garment_mask(
    prob_or_mask: np.ndarray,
    config: MorphologyConfig | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Full morphological post-processing pipeline on a predicted mask/prob map.

    Order:
        Threshold -> Opening -> Closing -> Optional Erode/Dilate
        -> Connected Components -> Bounded Hole Filling -> Boundary Feathering
    """
    cfg = config or MorphologyConfig()
    raw_bin = threshold_probability_map(prob_or_mask, threshold=cfg.prob_threshold)
    raw_area = int((raw_bin > 127).sum())

    if raw_area == 0:
        empty = np.zeros_like(raw_bin)
        return empty, empty.astype(np.float32), {
            "raw_area_ratio": 0.0,
            "refined_area_ratio": 0.0,
            "components_before_filter": 0.0,
        }

    mask = apply_opening(raw_bin, cfg.open_kernel_size)
    # Guard: if aggressive opening wiped out a tiny garment, keep raw_bin
    if int((mask > 127).sum()) < max(16, int(raw_area * 0.1)):
        mask = raw_bin.copy()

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
        mask = fill_mask_holes(mask, max_hole_area_ratio=cfg.max_hole_area_ratio)

    soft_alpha = feather_mask_boundary(mask, sigma=cfg.feather_sigma)
    refined_area = int((mask > 127).sum())
    total_px = mask.shape[0] * mask.shape[1]

    stats = {
        "raw_area_ratio": round(raw_area / float(max(1, total_px)), 4),
        "refined_area_ratio": round(refined_area / float(max(1, total_px)), 4),
        "components_before_filter": float(num_components),
    }
    return mask, soft_alpha, stats
