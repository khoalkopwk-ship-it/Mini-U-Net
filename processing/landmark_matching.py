"""Semantic garment landmark detection, garment-type schemas, and body matching.

Upgraded V3 landmark system:
- Stable, garment-type-aware landmark schemas (`short_sleeve`: 22 pts,
  `long_sleeve`: 26 pts, `dress`: 26 pts) with region tags, left/right pairs,
  and visibility flags, while retaining 100% backward compatibility with the
  legacy 12-point schema (`LANDMARK_ORDER` and legacy `point_overrides`).
- Unified image-coordinate left/right convention (`*_left` = smaller image-X,
  `*_right` = larger image-X) robust to rotated or horizontally flipped poses.
- Two transparent fit presets:
  1. `match_old_garment` ("Khớp dáng áo cũ"): anchors collar, shoulders,
     armpits, sleeve cuffs, sides, and hem to the person's existing garment
     contour (from human parsing) regularized by MediaPipe Pose.
  2. `follow_product` ("Theo phom sản phẩm"): uses MediaPipe Pose plus the
     product's aspect ratios (sleeve length, body length, skirt flare) so
     longer shirts, long sleeves, and dresses keep their true silhouette;
     explicitly warns when a dress hem extends past the cropped image bottom
     instead of collapsing to an old t-shirt hem.
- Separates global transform `T_global` from per-node `delta_local`:
      p_display = T_global(p_auto + delta_local)
  with exact analytic inverse `T_global^{-1}` for two-way drag <-> slider sync.
"""

from __future__ import annotations
from processing.adaptive_fit import refine_auto_fit

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from processing.human_parsing import HumanParsingResult
from processing.pose_detection import PoseResult


# =============================================================================
# Landmark Schemas (Backward-Compatible 12-pt + Rich V3 Garment-Type Schemas)
# =============================================================================
GARMENT_TYPES: Tuple[str, ...] = (
    "sleeveless", "short_sleeve", "long_sleeve", "dress",
    "pants", "shorts", "skirt", "short_dress", "long_dress",
)
DRESS_TYPES = ("dress", "short_dress", "long_dress")
PANTS_TYPES = ("pants", "shorts")
FIT_PRESETS: Tuple[str, ...] = ("match_old_garment", "follow_product")

# Legacy 12 semantic landmarks (kept intact for backward compatibility & A-D baseline)
LANDMARK_ORDER: List[str] = [
    "collar_left",
    "collar_center",
    "collar_right",
    "shoulder_left",
    "shoulder_right",
    "armpit_left",
    "armpit_right",
    "waist_left",
    "waist_right",
    "hem_left",
    "hem_center",
    "hem_right",
]


@dataclass(frozen=True)
class LandmarkSpec:
    """Stable metadata for a single semantic control point."""

    id: str
    region: str  # collar | shoulder | sleeve_left | sleeve_right | armpit | side_left | side_right | waist | hip | hem
    pair_id: Optional[str] = None
    visible: bool = True


_COMMON_UPPER_SPECS: Tuple[LandmarkSpec, ...] = (
    LandmarkSpec("collar_left_peak", "collar", "collar_right_peak"),
    LandmarkSpec("collar_left", "collar", "collar_right"),
    LandmarkSpec("collar_center", "collar", None),
    LandmarkSpec("collar_right", "collar", "collar_left"),
    LandmarkSpec("collar_right_peak", "collar", "collar_left_peak"),
    LandmarkSpec("shoulder_left", "shoulder", "shoulder_right"),
    LandmarkSpec("shoulder_right", "shoulder", "shoulder_left"),
)

_SHORT_SLEEVE_SPECS: Tuple[LandmarkSpec, ...] = (
    *_COMMON_UPPER_SPECS,
    LandmarkSpec("cuff_outer_left", "sleeve_left", "cuff_outer_right"),
    LandmarkSpec("cuff_inner_left", "sleeve_left", "cuff_inner_right"),
    LandmarkSpec("cuff_inner_right", "sleeve_right", "cuff_inner_left"),
    LandmarkSpec("cuff_outer_right", "sleeve_right", "cuff_outer_left"),
    LandmarkSpec("armpit_left", "armpit", "armpit_right"),
    LandmarkSpec("armpit_right", "armpit", "armpit_left"),
    LandmarkSpec("side_upper_left", "side_left", "side_upper_right"),
    LandmarkSpec("side_upper_right", "side_right", "side_upper_left"),
    LandmarkSpec("waist_left", "waist", "waist_right"),
    LandmarkSpec("waist_right", "waist", "waist_left"),
    LandmarkSpec("hem_left", "hem", "hem_right"),
    LandmarkSpec("hem_mid_left", "hem", "hem_mid_right"),
    LandmarkSpec("hem_center", "hem", None),
    LandmarkSpec("hem_mid_right", "hem", "hem_mid_left"),
    LandmarkSpec("hem_right", "hem", "hem_left"),
)

# Sleeveless garments have a true armhole perimeter.  No cuff/elbow control
# points are present in this schema, so neither detection nor fitting invents a sleeve.
_SLEEVELESS_SPECS: Tuple[LandmarkSpec, ...] = (
    *_COMMON_UPPER_SPECS,
    LandmarkSpec("armpit_left", "armpit", "armpit_right"),
    LandmarkSpec("armpit_right", "armpit", "armpit_left"),
    LandmarkSpec("side_upper_left", "side_left", "side_upper_right"),
    LandmarkSpec("side_upper_right", "side_right", "side_upper_left"),
    LandmarkSpec("waist_left", "waist", "waist_right"),
    LandmarkSpec("waist_right", "waist", "waist_left"),
    LandmarkSpec("hem_left", "hem", "hem_right"),
    LandmarkSpec("hem_mid_left", "hem", "hem_mid_right"),
    LandmarkSpec("hem_center", "hem", None),
    LandmarkSpec("hem_mid_right", "hem", "hem_mid_left"),
    LandmarkSpec("hem_right", "hem", "hem_left"),
)

_LONG_SLEEVE_SPECS: Tuple[LandmarkSpec, ...] = (
    *_COMMON_UPPER_SPECS,
    LandmarkSpec("elbow_outer_left", "sleeve_left", "elbow_outer_right"),
    LandmarkSpec("elbow_inner_left", "sleeve_left", "elbow_inner_right"),
    LandmarkSpec("elbow_inner_right", "sleeve_right", "elbow_inner_left"),
    LandmarkSpec("elbow_outer_right", "sleeve_right", "elbow_outer_left"),
    LandmarkSpec("cuff_outer_left", "sleeve_left", "cuff_outer_right"),
    LandmarkSpec("cuff_inner_left", "sleeve_left", "cuff_inner_right"),
    LandmarkSpec("cuff_inner_right", "sleeve_right", "cuff_inner_left"),
    LandmarkSpec("cuff_outer_right", "sleeve_right", "cuff_outer_left"),
    LandmarkSpec("armpit_left", "armpit", "armpit_right"),
    LandmarkSpec("armpit_right", "armpit", "armpit_left"),
    LandmarkSpec("side_upper_left", "side_left", "side_upper_right"),
    LandmarkSpec("side_upper_right", "side_right", "side_upper_left"),
    LandmarkSpec("waist_left", "waist", "waist_right"),
    LandmarkSpec("waist_right", "waist", "waist_left"),
    LandmarkSpec("hem_left", "hem", "hem_right"),
    LandmarkSpec("hem_mid_left", "hem", "hem_mid_right"),
    LandmarkSpec("hem_center", "hem", None),
    LandmarkSpec("hem_mid_right", "hem", "hem_mid_left"),
    LandmarkSpec("hem_right", "hem", "hem_left"),
)

_DRESS_SPECS: Tuple[LandmarkSpec, ...] = (
    *_COMMON_UPPER_SPECS,
    LandmarkSpec("cuff_outer_left", "sleeve_left", "cuff_outer_right"),
    LandmarkSpec("cuff_inner_left", "sleeve_left", "cuff_inner_right"),
    LandmarkSpec("cuff_inner_right", "sleeve_right", "cuff_inner_left"),
    LandmarkSpec("cuff_outer_right", "sleeve_right", "cuff_outer_left"),
    LandmarkSpec("armpit_left", "armpit", "armpit_right"),
    LandmarkSpec("armpit_right", "armpit", "armpit_left"),
    LandmarkSpec("side_upper_left", "side_left", "side_upper_right"),
    LandmarkSpec("side_upper_right", "side_right", "side_upper_left"),
    LandmarkSpec("waist_left", "waist", "waist_right"),
    LandmarkSpec("waist_right", "waist", "waist_left"),
    LandmarkSpec("hip_left", "hip", "hip_right"),
    LandmarkSpec("hip_right", "hip", "hip_left"),
    LandmarkSpec("skirt_mid_left", "side_left", "skirt_mid_right"),
    LandmarkSpec("skirt_mid_right", "side_right", "skirt_mid_left"),
    LandmarkSpec("hem_left", "hem", "hem_right"),
    LandmarkSpec("hem_mid_left", "hem", "hem_mid_right"),
    LandmarkSpec("hem_center", "hem", None),
    LandmarkSpec("hem_mid_right", "hem", "hem_mid_left"),
    LandmarkSpec("hem_right", "hem", "hem_left"),
)

_PANTS_SPECS: Tuple[LandmarkSpec, ...] = tuple(
    LandmarkSpec(name, "lower_body")
    for name in (
        "waist_outer_left", "waist_inner_left", "crotch_left",
        "knee_outer_left", "knee_inner_left", "hem_outer_left", "hem_inner_left",
        "hem_inner_right", "hem_outer_right", "knee_inner_right", "knee_outer_right",
        "crotch_right", "waist_inner_right", "waist_outer_right",
    )
)

_SHORTS_SPECS: Tuple[LandmarkSpec, ...] = tuple(
    LandmarkSpec(name, "lower_body")
    for name in (
        "waist_outer_left", "waist_inner_left", "crotch_left",
        "hem_outer_left", "hem_inner_left", "hem_inner_right", "hem_outer_right",
        "crotch_right", "waist_inner_right", "waist_outer_right",
    )
)

_SKIRT_SPECS: Tuple[LandmarkSpec, ...] = (
    LandmarkSpec("waist_left", "waist", "waist_right"),
    LandmarkSpec("waist_right", "waist", "waist_left"),
    LandmarkSpec("hip_left", "hip", "hip_right"),
    LandmarkSpec("hip_right", "hip", "hip_left"),
    LandmarkSpec("skirt_mid_left", "side_left", "skirt_mid_right"),
    LandmarkSpec("skirt_mid_right", "side_right", "skirt_mid_left"),
    LandmarkSpec("hem_left", "hem", "hem_right"),
    LandmarkSpec("hem_mid_left", "hem", "hem_mid_right"),
    LandmarkSpec("hem_center", "hem", None),
    LandmarkSpec("hem_mid_right", "hem", "hem_mid_left"),
    LandmarkSpec("hem_right", "hem", "hem_left"),
)

_LEGACY_12_SPECS: Tuple[LandmarkSpec, ...] = tuple(
    LandmarkSpec(
        id=name,
        region=(
            "collar" if "collar" in name
            else "shoulder" if "shoulder" in name
            else "armpit" if "armpit" in name
            else "waist" if "waist" in name
            else "hem"
        ),
        pair_id=(
            name.replace("_left", "_right") if "_left" in name
            else name.replace("_right", "_left") if "_right" in name
            else None
        ),
    )
    for name in LANDMARK_ORDER
)

SCHEMAS: Dict[str, Tuple[LandmarkSpec, ...]] = {
    "legacy_12": _LEGACY_12_SPECS,
    "sleeveless": _SLEEVELESS_SPECS,
    "short_sleeve": _SHORT_SLEEVE_SPECS,
    "long_sleeve": _LONG_SLEEVE_SPECS,
    "dress": _DRESS_SPECS,
    "short_dress": _DRESS_SPECS,
    "long_dress": _DRESS_SPECS,
    "pants": _PANTS_SPECS,
    "shorts": _SHORTS_SPECS,
    "skirt": _SKIRT_SPECS,
}

# Perimeter contour drawing order (closed polygon) for each schema
CONTOUR_ORDERS: Dict[str, List[str]] = {
    "legacy_12": [
        "collar_left", "collar_center", "collar_right",
        "shoulder_right", "armpit_right", "waist_right",
        "hem_right", "hem_center", "hem_left",
        "waist_left", "armpit_left", "shoulder_left",
    ],
    "short_sleeve": [
        "collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak",
        "shoulder_right", "cuff_outer_right", "cuff_inner_right", "armpit_right",
        "side_upper_right", "waist_right",
        "hem_right", "hem_mid_right", "hem_center", "hem_mid_left", "hem_left",
        "waist_left", "side_upper_left", "armpit_left",
        "cuff_inner_left", "cuff_outer_left", "shoulder_left",
    ],
    "sleeveless": [
        "collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak",
        "shoulder_right", "armpit_right", "side_upper_right", "waist_right",
        "hem_right", "hem_mid_right", "hem_center", "hem_mid_left", "hem_left",
        "waist_left", "side_upper_left", "armpit_left", "shoulder_left",
    ],
    "long_sleeve": [
        "collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak",
        "shoulder_right", "elbow_outer_right", "cuff_outer_right", "cuff_inner_right", "elbow_inner_right", "armpit_right",
        "side_upper_right", "waist_right",
        "hem_right", "hem_mid_right", "hem_center", "hem_mid_left", "hem_left",
        "waist_left", "side_upper_left", "armpit_left",
        "elbow_inner_left", "cuff_inner_left", "cuff_outer_left", "elbow_outer_left", "shoulder_left",
    ],
    "dress": [
        "collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak",
        "shoulder_right", "cuff_outer_right", "cuff_inner_right", "armpit_right",
        "side_upper_right", "waist_right", "hip_right", "skirt_mid_right",
        "hem_right", "hem_mid_right", "hem_center", "hem_mid_left", "hem_left",
        "skirt_mid_left", "hip_left", "waist_left", "side_upper_left", "armpit_left",
        "cuff_inner_left", "cuff_outer_left", "shoulder_left",
    ],
    "short_dress": [
        "collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak",
        "shoulder_right", "cuff_outer_right", "cuff_inner_right", "armpit_right",
        "side_upper_right", "waist_right", "hip_right", "skirt_mid_right",
        "hem_right", "hem_mid_right", "hem_center", "hem_mid_left", "hem_left",
        "skirt_mid_left", "hip_left", "waist_left", "side_upper_left", "armpit_left",
        "cuff_inner_left", "cuff_outer_left", "shoulder_left",
    ],
    "long_dress": [
        "collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak",
        "shoulder_right", "cuff_outer_right", "cuff_inner_right", "armpit_right",
        "side_upper_right", "waist_right", "hip_right", "skirt_mid_right",
        "hem_right", "hem_mid_right", "hem_center", "hem_mid_left", "hem_left",
        "skirt_mid_left", "hip_left", "waist_left", "side_upper_left", "armpit_left",
        "cuff_inner_left", "cuff_outer_left", "shoulder_left",
    ],
    "pants": [
        "waist_outer_left", "waist_inner_left", "crotch_left",
        "knee_outer_left", "knee_inner_left", "hem_outer_left", "hem_inner_left",
        "hem_inner_right", "hem_outer_right", "knee_inner_right", "knee_outer_right",
        "crotch_right", "waist_inner_right", "waist_outer_right",
    ],
    "shorts": [
        "waist_outer_left", "waist_inner_left", "crotch_left",
        "hem_outer_left", "hem_inner_left", "hem_inner_right", "hem_outer_right",
        "crotch_right", "waist_inner_right", "waist_outer_right",
    ],
    "skirt": [
        "waist_left", "waist_right", "hip_right", "skirt_mid_right",
        "hem_right", "hem_mid_right", "hem_center", "hem_mid_left", "hem_left",
        "skirt_mid_left", "hip_left",
    ],
}


def get_schema(garment_type: str = "short_sleeve") -> Tuple[LandmarkSpec, ...]:
    gt = (garment_type or "short_sleeve").lower().strip()
    return SCHEMAS.get(gt, _SHORT_SLEEVE_SPECS)


def get_landmark_order(garment_type: str = "short_sleeve") -> List[str]:
    return [s.id for s in get_schema(garment_type)]


def get_contour_order(garment_type: str = "short_sleeve") -> List[str]:
    gt = (garment_type or "short_sleeve").lower().strip()
    return list(CONTOUR_ORDERS.get(gt, CONTOUR_ORDERS["short_sleeve"]))


# =============================================================================
# Data Containers & Global <-> Local Transform Model
# =============================================================================
@dataclass
class ManualAdjustments:
    """Global transform + local per-node deltas / legacy absolute overrides.

    Display coordinates follow the invertible composition:
        p_display = T_global(p_auto + delta_local)
    so dragging a single node updates ONLY `point_deltas` (local delta) without
    mutating global sliders (`dx`, `dy`, `scale_x`, `scale_y`, `shoulder_lift`,
    `hem_extend`), while moving a global slider moves every node (including
    previously dragged nodes) predictably.
    """

    dx: float = 0.0
    dy: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    shoulder_lift: float = 0.0
    hem_extend: float = 0.0
    point_overrides: Optional[Dict[str, Tuple[float, float]]] = None  # Legacy absolute override
    point_deltas: Optional[Dict[str, Tuple[float, float]]] = None  # Local delta before T_global
    garment_point_overrides: Optional[Dict[str, Tuple[float, float]]] = None
    garment_point_deltas: Optional[Dict[str, Tuple[float, float]]] = None


@dataclass
class MatchedLandmarks:
    """Paired source (garment) and destination (person body) control points."""

    names: List[str]
    garment_points: np.ndarray  # (N, 2) float32 in garment image coordinates
    body_points: np.ndarray  # (N, 2) float32 in person image coordinates
    garment_dict: Dict[str, Tuple[float, float]]
    body_dict: Dict[str, Tuple[float, float]]
    garment_bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    garment_type: str = "short_sleeve"
    fit_preset: str = "follow_product"
    specs: Tuple[LandmarkSpec, ...] = field(default_factory=lambda: _SHORT_SLEEVE_SPECS)
    body_auto_dict: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    garment_auto_dict: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    transform_center: Tuple[float, float] = (0.0, 0.0)
    hem_clipped: bool = False
    warning: str = ""


def _region_vertical_offset(name: str, adj: ManualAdjustments) -> float:
    """Region-specific global vertical adjustment (invertible!)."""
    if name.startswith("collar") or name.startswith("shoulder"):
        return float(adj.shoulder_lift)
    if name.startswith("hem"):
        return float(adj.hem_extend)
    if name.startswith("skirt_mid"):
        return float(adj.hem_extend) * 0.55
    return 0.0


def apply_global_transform_point(
    pt: Tuple[float, float],
    name: str,
    center: Tuple[float, float],
    adj: ManualAdjustments,
) -> Tuple[float, float]:
    """Apply invertible global transform T_global(p) for landmark `name`."""
    cx, cy = float(center[0]), float(center[1])
    sx = max(0.25, float(adj.scale_x))
    sy = max(0.25, float(adj.scale_y))
    x = cx + (float(pt[0]) - cx) * sx + float(adj.dx)
    y = cy + (float(pt[1]) - cy) * sy + float(adj.dy) + _region_vertical_offset(name, adj)
    return (x, y)


def invert_global_transform_point(
    display_pt: Tuple[float, float],
    name: str,
    center: Tuple[float, float],
    adj: ManualAdjustments,
) -> Tuple[float, float]:
    """Exact analytic inverse T_global^{-1}(p_display) -> (p_auto + delta_local)."""
    cx, cy = float(center[0]), float(center[1])
    sx = max(0.25, float(adj.scale_x))
    sy = max(0.25, float(adj.scale_y))
    x = cx + (float(display_pt[0]) - float(adj.dx) - cx) / sx
    y = cy + (float(display_pt[1]) - float(adj.dy) - _region_vertical_offset(name, adj) - cy) / sy
    return (x, y)


def compute_local_delta_from_display(
    display_pt: Tuple[float, float],
    auto_pt: Tuple[float, float],
    name: str,
    center: Tuple[float, float],
    adj: ManualAdjustments,
) -> Tuple[float, float]:
    """Given a dragged display position, compute exact `delta_local` such that
    `T_global(p_auto + delta_local) == display_pt`."""
    pre_global = invert_global_transform_point(display_pt, name, center, adj)
    return (pre_global[0] - float(auto_pt[0]), pre_global[1] - float(auto_pt[1]))


# =============================================================================
# Contour Geometry Helpers
# =============================================================================
def _row_segments(binary_mask: np.ndarray, y: int) -> List[Tuple[int, int]]:
    """Return sorted list of contiguous foreground horizontal spans (x0, x1) on row y."""
    h = binary_mask.shape[0]
    y_c = int(np.clip(y, 0, h - 1))
    row = binary_mask[y_c] > 127
    if not np.any(row):
        return []
    padded = np.concatenate([[False], row, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e >= s]


def _row_span(binary_mask: np.ndarray, y: int) -> Optional[Tuple[int, int]]:
    segs = _row_segments(binary_mask, y)
    if not segs:
        return None
    return segs[0][0], segs[-1][1]


def _central_row_span(binary_mask: np.ndarray, y: int, cx: float) -> Optional[Tuple[int, int]]:
    """Return the contiguous foreground span on row y containing `cx` (or nearest to `cx`)."""
    segs = _row_segments(binary_mask, y)
    if not segs:
        return None
    for s, e in segs:
        if s <= cx <= e:
            return (s, e)
    # Nearest segment center to cx
    return min(segs, key=lambda se: abs(0.5 * (se[0] + se[1]) - cx))


def _col_top(binary_mask: np.ndarray, x: int, y_min: int, y_max: int) -> Optional[int]:
    w, h = binary_mask.shape[1], binary_mask.shape[0]
    x_c = int(np.clip(x, 0, w - 1))
    y0 = int(np.clip(y_min, 0, h - 1))
    y1 = int(np.clip(y_max, y0, h - 1))
    ys = np.where(binary_mask[y0 : y1 + 1, x_c] > 127)[0]
    if ys.size == 0:
        return None
    return int(y0 + ys[0])


def _col_bottom(binary_mask: np.ndarray, x: int, y_min: int, y_max: int) -> Optional[int]:
    w, h = binary_mask.shape[1], binary_mask.shape[0]
    x_c = int(np.clip(x, 0, w - 1))
    y0 = int(np.clip(y_min, 0, h - 1))
    y1 = int(np.clip(y_max, y0, h - 1))
    ys = np.where(binary_mask[y0 : y1 + 1, x_c] > 127)[0]
    if ys.size == 0:
        return None
    return int(y0 + ys[-1])


def _median_col_top(binary_mask: np.ndarray, x: float, y_min: int, y_max: int, half_w: int = 3) -> Optional[float]:
    vals = []
    xi = int(round(x))
    for dx in range(-half_w, half_w + 1):
        ty = _col_top(binary_mask, xi + dx, y_min, y_max)
        if ty is not None:
            vals.append(ty)
    return float(np.median(vals)) if vals else None


def _median_col_bottom(binary_mask: np.ndarray, x: float, y_min: int, y_max: int, half_w: int = 3) -> Optional[float]:
    vals = []
    xi = int(round(x))
    for dx in range(-half_w, half_w + 1):
        by = _col_bottom(binary_mask, xi + dx, y_min, y_max)
        if by is not None:
            vals.append(by)
    return float(np.median(vals)) if vals else None


def _find_collar_peaks(
    binary: np.ndarray, x0: int, y0: int, bw: int, bh: int, cx: float
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Accurately detect left/right collar top peaks and collar center from contour."""
    scan_y_max = y0 + int(bh * 0.36)
    cx_int = int(round(cx))

    # 1. Scan columns left & right of centerline for top-most garment pixels
    left_x_min = max(x0, int(round(cx - bw * 0.34)))
    left_x_max = max(left_x_min + 2, int(round(cx - bw * 0.05)))
    right_x_min = min(x0 + bw, int(round(cx + bw * 0.05)))
    right_x_max = min(x0 + bw, max(right_x_min + 2, int(round(cx + bw * 0.34))))

    left_tops = []
    for x in range(left_x_min, left_x_max + 1):
        ty = _col_top(binary, x, y0, scan_y_max)
        if ty is not None:
            left_tops.append((x, ty))

    right_tops = []
    for x in range(right_x_min, right_x_max + 1):
        ty = _col_top(binary, x, y0, scan_y_max)
        if ty is not None:
            right_tops.append((x, ty))

    if left_tops:
        min_ly = min(ty for _, ty in left_tops)
        # Pick innermost column within 3px of minimum y (sits cleanly at neckline peak!)
        near_l = [x for x, ty in left_tops if ty <= min_ly + 3]
        clp = (float(max(near_l)), float(min_ly))
    else:
        clp = (float(cx - bw * 0.16), float(y0 + bh * 0.03))

    if right_tops:
        min_ry = min(ty for _, ty in right_tops)
        near_r = [x for x, ty in right_tops if ty <= min_ry + 3]
        crp = (float(min(near_r)), float(min_ry))
    else:
        crp = (float(cx + bw * 0.16), float(y0 + bh * 0.03))

    # Enforce minimal symmetric span so peaks never collide
    if crp[0] - clp[0] < bw * 0.14:
        half = max(8.0, bw * 0.14)
        mid_x = 0.5 * (clp[0] + crp[0])
        clp = (mid_x - half, clp[1])
        crp = (mid_x + half, crp[1])

    mid_collar_x = 0.5 * (clp[0] + crp[0])
    cc_y = _median_col_top(binary, mid_collar_x, y0, scan_y_max, half_w=max(2, bw // 30))
    if cc_y is None:
        cc_y = float(max(clp[1], crp[1]) + bh * 0.06)
    cc = (float(mid_collar_x), float(max(cc_y, min(clp[1], crp[1]))))
    return clp, cc, crp


def _detect_torso_and_armpits(
    binary: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    cx: float,
    garment_type: str,
) -> Tuple[float, float, float, float, float]:
    """Detect central torso left/right bounds and true armpit (x, y) coordinates.

    Returns:
        (torso_lx, torso_rx, armpit_ly, armpit_ry, body_hem_y)
    """
    is_dress = garment_type in DRESS_TYPES
    is_sleeveless = garment_type == "sleeveless"

    if is_dress:
        waist_fracs = (0.34, 0.39, 0.44, 0.49)
    elif garment_type == "short_sleeve":
        # Sample lower-mid torso so wide relaxed short sleeves (hanging to ~50-55% H)
        # do not pollute the central ribcage width estimate.
        waist_fracs = (0.58, 0.64, 0.70, 0.76)
    else:
        waist_fracs = (0.50, 0.56, 0.62, 0.68)

    lefts, rights = [], []
    for f in waist_fracs:
        sp = _central_row_span(binary, y0 + int(round(bh * f)), cx)
        if sp is not None:
            lefts.append(sp[0])
            rights.append(sp[1])

    if lefts:
        torso_lx = float(np.median(lefts))
        torso_rx = float(np.median(rights))
    else:
        torso_lx = float(x0 + bw * 0.22)
        torso_rx = float(x0 + bw * 0.78)

    torso_w = max(12.0, torso_rx - torso_lx)
    body_cx = 0.5 * (torso_lx + torso_rx)

    # Detect actual central torso bottom hem y (ignoring hanging long sleeves below hem!)
    hem_ys = []
    for f in (-0.30, -0.15, 0.0, 0.15, 0.30):
        bx = int(round(body_cx + f * torso_w))
        by = _col_bottom(binary, bx, y0 + int(bh * 0.50), y0 + bh)
        if by is not None:
            hem_ys.append(by)
    body_hem_y = float(np.median(hem_ys)) if hem_ys else float(y0 + bh * 0.96)

    # Sleeveless / strap tops have NO sleeves: locate outer armhole bottom notches
    # without ever climbing into the neckline strap split (`len(segs) >= 2`).
    if is_sleeveless:
        y_ap_lo = y0 + int(round(bh * 0.24))
        y_ap_hi = y0 + int(round(bh * 0.50))
        armpit_ly = float(y0 + bh * 0.34)
        armpit_ry = armpit_ly
        armpit_lx = torso_lx
        armpit_rx = torso_rx
        inward_thresh = max(4.0, torso_w * 0.06)
        found_l = False
        found_r = False
        for y in range(y_ap_hi, max(y0 + 2, y_ap_lo), -1):
            sp = _row_span(binary, y)
            if sp is None:
                continue
            if not found_l:
                if sp[0] > torso_lx + inward_thresh:
                    armpit_ly = float(y + 1)
                    sp_below = _row_span(binary, min(y0 + bh - 1, y + 1))
                    armpit_lx = float(sp_below[0]) if sp_below is not None else torso_lx
                    found_l = True
                else:
                    armpit_lx = float(sp[0])
            if not found_r:
                if sp[1] < torso_rx - inward_thresh:
                    armpit_ry = float(y + 1)
                    sp_below = _row_span(binary, min(y0 + bh - 1, y + 1))
                    armpit_rx = float(sp_below[1]) if sp_below is not None else torso_rx
                    found_r = True
                else:
                    armpit_rx = float(sp[1])
            if found_l and found_r:
                break
        # Strictly keep left/right armpits on their respective sides of centerline
        armpit_lx = min(armpit_lx, body_cx - max(10.0, torso_w * 0.25))
        armpit_rx = max(armpit_rx, body_cx + max(10.0, torso_w * 0.25))
        return armpit_lx, armpit_rx, armpit_ly, armpit_ry, body_hem_y

    # Tucked/folded long-sleeve flat-lay check: when sleeves are pressed flush
    # against the torso with no background gap, the central span spans >72% of bbox width.
    # Estimate true inner torso crease from the lower hem/torso width so armpits
    # do not sit on the outer sleeve border.
    if garment_type == "long_sleeve" and torso_w > bw * 0.72:
        low_lefts, low_rights = [], []
        for f in (0.76, 0.82, 0.88):
            sp_low = _central_row_span(binary, y0 + int(round(bh * f)), body_cx)
            if sp_low is not None:
                low_lefts.append(sp_low[0])
                low_rights.append(sp_low[1])
        if low_lefts:
            low_w = float(np.median(low_rights) - np.median(low_lefts))
            inner_w = float(np.clip(low_w, bw * 0.44, bw * 0.62))
        else:
            inner_w = bw * 0.54
        inner_lx = max(float(x0) + bw * 0.14, body_cx - inner_w * 0.5)
        inner_rx = min(float(x0 + bw) - bw * 0.14, body_cx + inner_w * 0.5)
        ap_y = float(y0 + bh * 0.30)
        return inner_lx, inner_rx, ap_y, ap_y, body_hem_y

    # Scan upward from mid-torso toward top to locate the exact armpit notch on each side:
    # Armpit = highest row where the central segment edge stays near torso width before
    # jumping sharply outward into the sleeve (or where a background gap separates sleeve & body).
    if is_dress:
        y_start = y0 + int(round(bh * 0.40))
    elif garment_type == "short_sleeve":
        y_start = y0 + int(round(bh * 0.66))
    else:
        y_start = y0 + int(round(bh * 0.55))
    y_end = y0 + int(round(bh * 0.14))

    armpit_ly = float(y0 + bh * (0.34 if not is_dress else 0.24))
    armpit_ry = armpit_ly
    armpit_lx = torso_lx
    armpit_rx = torso_rx

    jump_thresh = max(8.0, torso_w * 0.11)
    prev_sp = _central_row_span(binary, y_start, body_cx)
    if prev_sp is None:
        prev_sp = (int(round(torso_lx)), int(round(torso_rx)))

    found_l = False
    found_r = False
    for y in range(y_start - 1, max(y0 + 1, y_end), -1):
        segs = _row_segments(binary, y)
        sp = _central_row_span(binary, y, body_cx)
        if sp is None:
            continue
        if not found_l:
            if (prev_sp[0] - sp[0]) > jump_thresh:
                # Anchor on junction row `y` (sleeve bottom), not `y + 1` below the sleeve,
                # so flat/boxy sleeve bottoms never create a 1-px concave flipped triangle.
                armpit_ly = float(y)
                armpit_lx = float(prev_sp[0])
                found_l = True
            elif len(segs) >= 2 and any(s1 < sp[0] - 2 for _, s1 in segs):
                armpit_ly = float(y)
                armpit_lx = float(sp[0])
        if not found_r:
            if (sp[1] - prev_sp[1]) > jump_thresh:
                armpit_ry = float(y)
                armpit_rx = float(prev_sp[1])
                found_r = True
            elif len(segs) >= 2 and any(s0 > sp[1] + 2 for s0, _ in segs):
                armpit_ry = float(y)
                armpit_rx = float(sp[1])
        prev_sp = sp
        if found_l and found_r:
            break

    return armpit_lx, armpit_rx, armpit_ly, armpit_ry, body_hem_y


def _detect_sleeve_landmarks(
    binary: np.ndarray,
    side: str,
    shoulder_pt: Tuple[float, float],
    armpit_pt: Tuple[float, float],
    garment_type: str,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
) -> Dict[str, Tuple[float, float]]:
    """Detect semantic cuff (and elbow for long sleeves) on the left or right sleeve."""
    ax, ay = armpit_pt
    sx, sy = shoulder_pt

    # Isolate ONLY the sleeve component strictly outside the armpit vertical line
    h, w = binary.shape[:2]
    sleeve_mask = np.zeros((h, w), dtype=np.uint8)
    y_min_sl = max(0, int(round(sy - 4)))
    if garment_type == "long_sleeve":
        y_max_sl = h
    else:
        # Short sleeves / dress sleeves end near or shortly below armpit (never at torso hem!)
        y_max_sl = min(h, int(round(ay + max(18.0, bh * (0.16 if garment_type in DRESS_TYPES else 0.22)))))

    if side == "left":
        x_cut = max(1, int(round(ax - 3)))
        sleeve_mask[y_min_sl:y_max_sl, :x_cut] = binary[y_min_sl:y_max_sl, :x_cut]
    else:
        x_cut = min(w - 1, int(round(ax + 3)))
        sleeve_mask[y_min_sl:y_max_sl, x_cut:] = binary[y_min_sl:y_max_sl, x_cut:]

    # Keep only the connected component closest to (shoulder, armpit) so stray hem flare is excluded
    num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (sleeve_mask > 127).astype(np.uint8), connectivity=8
    )
    xs_s = np.array([], dtype=np.int64)
    ys_s = np.array([], dtype=np.int64)
    if num_cc > 1:
        anchor_x = 0.5 * (sx + ax)
        anchor_y = 0.5 * (sy + ay)
        best_cc = max(
            range(1, num_cc),
            key=lambda i: float(stats[i, cv2.CC_STAT_AREA])
            / (1.0 + 0.02 * float(np.hypot(centroids[i][0] - anchor_x, centroids[i][1] - anchor_y))),
        )
        ys_s, xs_s = np.where(labels == best_cc)

    # Sleeveless / tucked-sleeve fallback: keep outer strictly outside inner and
    # monotonic downward (shoulder -> elbow -> cuff) so no sleeve quad self-intersects.
    has_sleeve = xs_s.size >= 40 and (
        (ax - float(xs_s.min()) if side == "left" else float(xs_s.max()) - ax) > max(8.0, bw * 0.05)
    )
    if not has_sleeve:
        sign = -1.0 if side == "left" else 1.0
        sl_w = max(12.0, bw * 0.08)
        inner_x = ax + sign * 6.0
        outer_x = inner_x + sign * sl_w
        if garment_type == "long_sleeve":
            cuff_y = min(float(y0 + bh * 0.88), max(ay + bh * 0.42, sy + bh * 0.55))
            elbow_y = 0.5 * (max(ay + 8.0, sy + bh * 0.18) + cuff_y)
            return {
                f"elbow_outer_{side}": (outer_x, elbow_y),
                f"elbow_inner_{side}": (inner_x, elbow_y),
                f"cuff_outer_{side}": (outer_x, cuff_y),
                f"cuff_inner_{side}": (inner_x, cuff_y),
            }
        cuff_y = max(ay + 4.0, sy + max(18.0, (ay - sy) * 0.85))
        return {
            f"cuff_outer_{side}": (outer_x, max(sy + 12.0, cuff_y - 4.0)),
            f"cuff_inner_{side}": (inner_x, cuff_y),
        }

    if garment_type == "long_sleeve":
        # Long sleeve extends far below armpit: trace bottom wrist cuff & midpoint elbow
        cuff_y = float(np.percentile(ys_s, 96.5))
        cuff_y = max(cuff_y, ay + max(24.0, bh * 0.16))
        cuff_band = np.abs(ys_s - cuff_y) <= max(6.0, bh * 0.025)
        cxs = xs_s[cuff_band]
        if cxs.size >= 2:
            c_min, c_max = float(cxs.min()), float(cxs.max())
        else:
            c_min = float(xs_s.min())
            c_max = float(xs_s.max())

        min_sl_w = max(10.0, bw * 0.04)
        if side == "left":
            cuff_inner_x = min(c_max, ax - 5.0)
            cuff_outer_x = min(c_min, cuff_inner_x - min_sl_w)
            cuff_outer = (cuff_outer_x, cuff_y)
            cuff_inner = (cuff_inner_x, cuff_y)
        else:
            cuff_inner_x = max(c_min, ax + 5.0)
            cuff_outer_x = max(c_max, cuff_inner_x + min_sl_w)
            cuff_outer = (cuff_outer_x, cuff_y)
            cuff_inner = (cuff_inner_x, cuff_y)

        # Elbow at halfway between armpit/shoulder and wrist cuff
        elbow_y = 0.5 * (max(ay + 6.0, sy + bh * 0.12) + cuff_y)
        eband = np.abs(ys_s - elbow_y) <= max(6.0, bh * 0.025)
        exs = xs_s[eband]
        if exs.size >= 2:
            e_min, e_max = float(exs.min()), float(exs.max())
        else:
            e_min = 0.5 * (sx + cuff_outer[0])
            e_max = 0.5 * (ax + cuff_inner[0])
        if side == "left":
            elbow_inner_x = min(e_max, ax - 5.0)
            elbow_outer_x = min(e_min, elbow_inner_x - min_sl_w)
            elbow_outer = (elbow_outer_x, elbow_y)
            elbow_inner = (elbow_inner_x, elbow_y)
        else:
            elbow_inner_x = max(e_min, ax + 5.0)
            elbow_outer_x = max(e_max, elbow_inner_x + min_sl_w)
            elbow_outer = (elbow_outer_x, elbow_y)
            elbow_inner = (elbow_inner_x, elbow_y)

        return {
            f"elbow_outer_{side}": elbow_outer,
            f"elbow_inner_{side}": elbow_inner,
            f"cuff_outer_{side}": cuff_outer,
            f"cuff_inner_{side}": cuff_inner,
        }

    # Short sleeve / dress sleeve:
    # `cuff_outer`: furthest outer-lower corner of sleeve
    # `cuff_inner`: bottom-inner corner of sleeve cleanly separated from armpit
    # (never bunched at `ax ± 4` and never concave above the `armpit -> cuff_outer` chord).
    if side == "left":
        outer_score = -xs_s.astype(np.float32) * 1.25 + ys_s.astype(np.float32) * 0.75
        idx_out = int(np.argmax(outer_score))
        cuff_outer = (float(xs_s[idx_out]), float(ys_s[idx_out]))
        sl_span = max(8.0, ax - cuff_outer[0])
        inner_lo = cuff_outer[0] + 0.25 * sl_span
        inner_hi = ax - max(6.0, 0.30 * sl_span)
        if inner_hi < inner_lo:
            inner_lo = cuff_outer[0] + 0.20 * sl_span
            inner_hi = ax - 4.0
        inner_sel = (xs_s >= inner_lo) & (xs_s <= inner_hi)
        if np.any(inner_sel):
            ixs, iys = xs_s[inner_sel], ys_s[inner_sel]
            idx_in = int(np.argmax(iys.astype(np.float32) + 0.15 * ixs.astype(np.float32)))
            cuff_inner = (float(ixs[idx_in]), float(iys[idx_in]))
        else:
            cuff_inner = (0.5 * (cuff_outer[0] + ax), max(cuff_outer[1], ay + 2.0))
        if cuff_outer[0] >= cuff_inner[0] - 4.0:
            cuff_outer = (cuff_inner[0] - 8.0, cuff_outer[1])
        # Keep sleeve quad convex on flat/horizontal boxy sleeves: `cuff_inner` must not
        # sit strictly above the `armpit -> cuff_outer` chord (which flips right/left sleeve tri).
        t_ch = float(np.clip((cuff_inner[0] - ax) / min(-1.0, cuff_outer[0] - ax), 0.0, 1.0))
        chord_y = ay + t_ch * (cuff_outer[1] - ay)
        if cuff_inner[1] <= chord_y + 1.5:
            # Lift cuff_outer slightly along the outer sleeve rim if sleeve bottom is flat
            rim_sel = (xs_s <= cuff_outer[0] + 3.0) & (ys_s >= sy + 0.45 * (ay - sy)) & (ys_s <= cuff_outer[1] - 3.0)
            if np.any(rim_sel):
                new_oy = float(np.percentile(ys_s[rim_sel], 85))
                cuff_outer = (cuff_outer[0], min(cuff_outer[1] - 3.0, new_oy))
            else:
                cuff_outer = (cuff_outer[0], max(sy + 8.0, cuff_outer[1] - 4.0))
    else:
        outer_score = xs_s.astype(np.float32) * 1.25 + ys_s.astype(np.float32) * 0.75
        idx_out = int(np.argmax(outer_score))
        cuff_outer = (float(xs_s[idx_out]), float(ys_s[idx_out]))
        sl_span = max(8.0, cuff_outer[0] - ax)
        inner_lo = ax + max(6.0, 0.30 * sl_span)
        inner_hi = cuff_outer[0] - 0.25 * sl_span
        if inner_lo > inner_hi:
            inner_lo = ax + 4.0
            inner_hi = cuff_outer[0] - 0.20 * sl_span
        inner_sel = (xs_s >= inner_lo) & (xs_s <= inner_hi)
        if np.any(inner_sel):
            ixs, iys = xs_s[inner_sel], ys_s[inner_sel]
            idx_in = int(np.argmax(iys.astype(np.float32) - 0.15 * ixs.astype(np.float32)))
            cuff_inner = (float(ixs[idx_in]), float(iys[idx_in]))
        else:
            cuff_inner = (0.5 * (cuff_outer[0] + ax), max(cuff_outer[1], ay + 2.0))
        if cuff_outer[0] <= cuff_inner[0] + 4.0:
            cuff_outer = (cuff_inner[0] + 8.0, cuff_outer[1])
        t_ch = float(np.clip((cuff_inner[0] - ax) / max(1.0, cuff_outer[0] - ax), 0.0, 1.0))
        chord_y = ay + t_ch * (cuff_outer[1] - ay)
        if cuff_inner[1] <= chord_y + 1.5:
            rim_sel = (xs_s >= cuff_outer[0] - 3.0) & (ys_s >= sy + 0.45 * (ay - sy)) & (ys_s <= cuff_outer[1] - 3.0)
            if np.any(rim_sel):
                new_oy = float(np.percentile(ys_s[rim_sel], 85))
                cuff_outer = (cuff_outer[0], min(cuff_outer[1] - 3.0, new_oy))
            else:
                cuff_outer = (cuff_outer[0], max(sy + 8.0, cuff_outer[1] - 4.0))

    return {
        f"cuff_outer_{side}": cuff_outer,
        f"cuff_inner_{side}": cuff_inner,
    }


def _detect_lower_garment_landmarks(
    binary: np.ndarray,
    garment_type: str,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
) -> Dict[str, Tuple[float, float]]:
    """Find waistband, leg panels, and hems for trousers or shorts."""
    h, w = binary.shape[:2]
    cx = x0 + bw * 0.5

    def row(y_fraction: float) -> Tuple[int, List[Tuple[int, int]]]:
        y = int(np.clip(round(y0 + bh * y_fraction), 0, h - 1))
        minimum_width = max(3, int(bw * 0.035))
        spans = [
            span
            for span in _row_segments(binary, y)
            if span[1] - span[0] + 1 >= minimum_width
        ]
        return y, spans

    def split_spans(y_fraction: float) -> Tuple[Tuple[int, int], Tuple[int, int], int]:
        y, spans = row(y_fraction)
        left = [span for span in spans if span[0] < cx]
        right = [span for span in spans if span[1] > cx]
        if left and right:
            left_span = max(left, key=lambda span: span[1])
            right_span = min(right, key=lambda span: span[0])
            if left_span[1] < right_span[0]:
                return left_span, right_span, y
        span = _row_span(binary, y) or (x0, min(w - 1, x0 + bw))
        split = int(round(cx))
        return (span[0], split - 2), (split + 2, span[1]), y

    waist_y, _ = row(0.04)
    waist_span = _row_span(binary, waist_y) or (x0, min(w - 1, x0 + bw))
    inner_gap = max(2, int(bw * 0.025))

    split_pair = None
    split_y = 0
    for fraction in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        y, spans = row(fraction)
        left = [span for span in spans if span[1] < cx]
        right = [span for span in spans if span[0] > cx]
        if left and right:
            split_pair = (max(left, key=lambda span: span[1]), min(right, key=lambda span: span[0]))
            split_y = y
            break
    if split_pair is None:
        left_crotch, right_crotch, split_y = split_spans(0.38)
    else:
        left_crotch, right_crotch = split_pair

    gap_mid = 0.5 * (left_crotch[1] + right_crotch[0])
    split_left_x = min(left_crotch[1], int(round(gap_mid - 2)))
    split_right_x = max(right_crotch[0], int(round(gap_mid + 2)))
    knee_fraction = 0.54 if garment_type == "shorts" else 0.68
    knee_left, knee_right, knee_y = split_spans(knee_fraction)
    hem_left, hem_right, hem_y = split_spans(0.98)

    return {
        "waist_outer_left": (float(waist_span[0]), float(waist_y)),
        "waist_inner_left": (float(cx - inner_gap), float(waist_y)),
        "crotch_left": (float(split_left_x), float(split_y)),
        "knee_outer_left": (float(knee_left[0]), float(knee_y)),
        "knee_inner_left": (float(knee_left[1]), float(knee_y)),
        "hem_outer_left": (float(hem_left[0]), float(hem_y)),
        "hem_inner_left": (float(hem_left[1]), float(hem_y)),
        "hem_inner_right": (float(hem_right[0]), float(hem_y)),
        "hem_outer_right": (float(hem_right[1]), float(hem_y)),
        "knee_inner_right": (float(knee_right[0]), float(knee_y)),
        "knee_outer_right": (float(knee_right[1]), float(knee_y)),
        "crotch_right": (float(split_right_x), float(split_y)),
        "waist_inner_right": (float(cx + inner_gap), float(waist_y)),
        "waist_outer_right": (float(waist_span[1]), float(waist_y)),
    }


def _detect_skirt_landmarks(
    binary: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
) -> Dict[str, Tuple[float, float]]:
    """Find waistband, hip, flare, and hem points for skirts."""
    h, w = binary.shape[:2]
    cx = x0 + bw * 0.5

    def pair_at(fraction: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        y = int(np.clip(round(y0 + bh * fraction), 0, h - 1))
        span = _central_row_span(binary, y, cx) or _row_span(binary, y)
        if span is None:
            span = (x0, min(w - 1, x0 + bw))
        return (float(span[0]), float(y)), (float(span[1]), float(y))

    waist_l, waist_r = pair_at(0.04)
    hip_l, hip_r = pair_at(0.25)
    mid_l, mid_r = pair_at(0.58)
    hem_l, hem_r = pair_at(0.98)
    center = (0.5 * (hem_l[0] + hem_r[0]), 0.5 * (hem_l[1] + hem_r[1]))
    return {
        "waist_left": waist_l,
        "waist_right": waist_r,
        "hip_left": hip_l,
        "hip_right": hip_r,
        "skirt_mid_left": mid_l,
        "skirt_mid_right": mid_r,
        "hem_left": hem_l,
        "hem_mid_left": (0.75 * hem_l[0] + 0.25 * hem_r[0], center[1]),
        "hem_center": center,
        "hem_mid_right": (0.25 * hem_l[0] + 0.75 * hem_r[0], center[1]),
        "hem_right": hem_r,
    }


def detect_garment_landmarks_v2(
    garment_mask: np.ndarray,
    garment_type: str = "short_sleeve",
) -> Tuple[Dict[str, Tuple[float, float]], Tuple[int, int, int, int]]:
    """Detect garment-type-aware semantic landmarks (22–26 pts) accurately from contour."""
    gt = (garment_type or "short_sleeve").lower().strip()
    binary = ((garment_mask > 127).astype(np.uint8)) * 255
    ys, xs = np.where(binary > 127)
    h, w = binary.shape[:2]

    if xs.size < 20:
        x0, y0, bw, bh = int(w * 0.15), int(h * 0.1), int(w * 0.7), int(h * 0.8)
    else:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw = max(12, x1 - x0)
        bh = max(12, y1 - y0)

    if gt in PANTS_TYPES:
        return _detect_lower_garment_landmarks(binary, gt, x0, y0, bw, bh), (x0, y0, bw, bh)
    if gt == "skirt":
        return _detect_skirt_landmarks(binary, x0, y0, bw, bh), (x0, y0, bw, bh)

    # Centerline estimated from median X of middle torso band (robust to asymmetric sleeves)
    mid_band = (ys >= y0 + int(bh * 0.35)) & (ys <= y0 + int(bh * 0.75))
    cx = float(np.median(xs[mid_band])) if np.any(mid_band) else float(x0 + bw * 0.5)

    # 1. 5 Collar points (peaks + intermediate curve + center)
    clp, cc, crp = _find_collar_peaks(binary, x0, y0, bw, bh, cx)
    cl_x = 0.5 * (clp[0] + cc[0])
    cr_x = 0.5 * (crp[0] + cc[0])
    cl_y = _median_col_top(binary, cl_x, y0, int(cc[1]) + 15, half_w=2)
    cr_y = _median_col_top(binary, cr_x, y0, int(cc[1]) + 15, half_w=2)
    collar_left = (float(cl_x), float(cl_y if cl_y is not None else 0.5 * (clp[1] + cc[1])))
    collar_right = (float(cr_x), float(cr_y if cr_y is not None else 0.5 * (crp[1] + cc[1])))

    # 2. Central torso bounds, true armpit notches, and body hem Y
    armpit_lx, armpit_rx, armpit_ly, armpit_ry, body_hem_y = _detect_torso_and_armpits(
        binary, x0, y0, bw, bh, cx, gt
    )
    # On deep-V sleeveless/camisole tops, ensure armpit chest line sits strictly below
    # the collar apex so the upper-chest neckline fan triangles never invert or cross.
    collar_max_y = max(collar_left[1], cc[1], collar_right[1])
    min_armpit_y = collar_max_y + max(8.0, bh * 0.03)
    if armpit_ly < min_armpit_y:
        armpit_ly = min_armpit_y
        sp_ap = _central_row_span(binary, int(round(armpit_ly)), cx)
        if sp_ap is not None and sp_ap[0] < cx - 8.0:
            armpit_lx = min(armpit_lx, float(sp_ap[0]))
    if armpit_ry < min_armpit_y:
        armpit_ry = min_armpit_y
        sp_ap = _central_row_span(binary, int(round(armpit_ry)), cx)
        if sp_ap is not None and sp_ap[1] > cx + 8.0:
            armpit_rx = max(armpit_rx, float(sp_ap[1]))
    armpit_left = (armpit_lx, armpit_ly)
    armpit_right = (armpit_rx, armpit_ry)

    # 3. Shoulders: sit along the upper outer shoulder crest between collar peak and outer sleeve
    sh_y_l = int(round(min(clp[1] + bh * 0.08, armpit_ly - 10)))
    sh_y_r = int(round(min(crp[1] + bh * 0.08, armpit_ry - 10)))
    sp_sl = _row_span(binary, sh_y_l)
    sp_sr = _row_span(binary, sh_y_r)
    if gt == "sleeveless":
        # For spaghetti/wide-strap sleeveless tops, shoulder outer corner sits just
        # outside the collar peak on the strap crest, strictly above the armpit.
        sh_lx_raw = float(sp_sl[0]) if sp_sl is not None else float(clp[0] - max(8.0, bw * 0.04))
        sh_rx_raw = float(sp_sr[1]) if sp_sr is not None else float(crp[0] + max(8.0, bw * 0.04))
        sh_lx = min(clp[0] - 6.0, max(sh_lx_raw, armpit_lx - bw * 0.08))
        sh_rx = max(crp[0] + 6.0, min(sh_rx_raw, armpit_rx + bw * 0.08))
        sh_ly_top = _median_col_top(binary, sh_lx, y0, int(armpit_ly) - 8, half_w=2)
        sh_ry_top = _median_col_top(binary, sh_rx, y0, int(armpit_ry) - 8, half_w=2)
        sh_ly = min(float(sh_ly_top if sh_ly_top is not None else sh_y_l), armpit_ly - 12.0)
        sh_ry = min(float(sh_ry_top if sh_ry_top is not None else sh_y_r), armpit_ry - 12.0)
        shoulder_left = (float(sh_lx), float(max(y0, sh_ly)))
        shoulder_right = (float(sh_rx), float(max(y0, sh_ry)))
    else:
        sh_lx_raw = float(sp_sl[0]) if sp_sl is not None else float(armpit_lx - bw * 0.08)
        sh_rx_raw = float(sp_sr[1]) if sp_sr is not None else float(armpit_rx + bw * 0.08)
        sh_lx = min(clp[0] - 6.0, max(sh_lx_raw, armpit_lx - bw * 0.16))
        sh_rx = max(crp[0] + 6.0, min(sh_rx_raw, armpit_rx + bw * 0.16))
        sh_ly_top = _median_col_top(binary, sh_lx, y0, int(armpit_ly), half_w=2)
        sh_ry_top = _median_col_top(binary, sh_rx, y0, int(armpit_ry), half_w=2)
        shoulder_left = (float(sh_lx), float(sh_ly_top if sh_ly_top is not None else sh_y_l))
        shoulder_right = (float(sh_rx), float(sh_ry_top if sh_ry_top is not None else sh_y_r))

    # 4. Sleeve landmarks. Sleeveless topology ends at the armhole and deliberately
    # does not infer cuffs or elbow points.
    if gt == "sleeveless":
        sleeve_l, sleeve_r = {}, {}
    else:
        sleeve_l = _detect_sleeve_landmarks(binary, "left", shoulder_left, armpit_left, gt, x0, y0, bw, bh)
        sleeve_r = _detect_sleeve_landmarks(binary, "right", shoulder_right, armpit_right, gt, x0, y0, bw, bh)

    # 5. Side seams along central body from armpit to body_hem_y
    armpit_mid_y = 0.5 * (armpit_ly + armpit_ry)
    body_span_h = max(20.0, body_hem_y - armpit_mid_y)
    body_cx = 0.5 * (armpit_lx + armpit_rx)

    def _side_pair(frac_from_armpit: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        ry = int(round(armpit_mid_y + body_span_h * frac_from_armpit))
        sp = _central_row_span(binary, ry, body_cx)
        if sp is not None:
            return (float(sp[0]), float(ry)), (float(sp[1]), float(ry))
        return (armpit_lx, float(ry)), (armpit_rx, float(ry))

    if gt in DRESS_TYPES:
        side_upper_left, side_upper_right = _side_pair(0.16)
        waist_left, waist_right = _side_pair(0.32)
        hip_left, hip_right = _side_pair(0.54)
        skirt_mid_left, skirt_mid_right = _side_pair(0.76)
    else:
        side_upper_left, side_upper_right = _side_pair(0.28)
        waist_left, waist_right = _side_pair(0.60)
        hip_left, hip_right = _side_pair(0.78)
        skirt_mid_left, skirt_mid_right = _side_pair(0.88)

    # Prevent wide/tucked sleeves touching the upper ribcage from pulling side_upper
    # or waist outward across the sleeve boundary.
    if gt in ("short_sleeve", "long_sleeve"):
        l_ref = min(armpit_lx, waist_left[0]) if gt == "short_sleeve" else armpit_lx
        r_ref = max(armpit_rx, waist_right[0]) if gt == "short_sleeve" else armpit_rx
        if gt == "short_sleeve":
            l_bound = min(armpit_lx, waist_left[0]) - max(6.0, bw * 0.03)
            r_bound = max(armpit_rx, waist_right[0]) + max(6.0, bw * 0.03)
            if side_upper_left[0] < l_bound:
                side_upper_left = (0.5 * (armpit_lx + waist_left[0]), side_upper_left[1])
            if side_upper_right[0] > r_bound:
                side_upper_right = (0.5 * (armpit_rx + waist_right[0]), side_upper_right[1])
        else:
            # For tucked long-sleeve flat-lays, keep side/waist within torso bounds
            if side_upper_left[0] < armpit_lx - max(10.0, bw * 0.06):
                side_upper_left = (armpit_lx, side_upper_left[1])
            if side_upper_right[0] > armpit_rx + max(10.0, bw * 0.06):
                side_upper_right = (armpit_rx, side_upper_right[1])
            if waist_left[0] < armpit_lx - max(12.0, bw * 0.08):
                waist_left = (armpit_lx, waist_left[1])
            if waist_right[0] > armpit_rx + max(12.0, bw * 0.08):
                waist_right = (armpit_rx, waist_right[1])

    # 6. 5 Hem points along the central torso bottom edge
    hem_row_y = int(round(body_hem_y - max(2.0, body_span_h * 0.03)))
    h_sp = _central_row_span(binary, hem_row_y, body_cx)
    waist_w = max(20.0, waist_right[0] - waist_left[0])
    if h_sp is None or (h_sp[1] - h_sp[0]) < waist_w * 0.45:
        alt_sp = _central_row_span(binary, int(round(body_hem_y - body_span_h * 0.09)), body_cx)
        if alt_sp is not None and (h_sp is None or (alt_sp[1] - alt_sp[0]) > (h_sp[1] - h_sp[0])):
            h_sp = alt_sp
    if h_sp is not None and (h_sp[1] - h_sp[0]) >= waist_w * 0.35:
        hl_x, hr_x = float(h_sp[0]), float(h_sp[1])
    else:
        hl_x, hr_x = waist_left[0], waist_right[0]
    if gt == "long_sleeve":
        # Guard against tucked sleeves widening the hem row span
        hl_x = max(hl_x, armpit_lx - max(12.0, bw * 0.08))
        hr_x = min(hr_x, armpit_rx + max(12.0, bw * 0.08))

    def _hem_pt(t: float) -> Tuple[float, float]:
        hx = hl_x + t * (hr_x - hl_x)
        hy = _median_col_bottom(binary, hx, int(armpit_mid_y), y0 + bh, half_w=2)
        return (float(hx), float(hy if hy is not None else body_hem_y))

    hem_left = (hl_x, float(_median_col_bottom(binary, hl_x + 2, int(armpit_mid_y), y0 + bh, half_w=2) or hem_row_y))
    hem_mid_left = _hem_pt(0.25)
    hem_center = _hem_pt(0.50)
    hem_mid_right = _hem_pt(0.75)
    hem_right = (hr_x, float(_median_col_bottom(binary, hr_x - 2, int(armpit_mid_y), y0 + bh, half_w=2) or hem_row_y))

    # Enforce non-overlapping sleeve vs torso geometry on long sleeves (keeping outer strictly outside inner!)
    if gt == "long_sleeve":
        min_l_torso_x = min(armpit_left[0], side_upper_left[0], waist_left[0], hem_left[0])
        max_r_torso_x = max(armpit_right[0], side_upper_right[0], waist_right[0], hem_right[0])
        min_sl_w = max(10.0, bw * 0.04)
        for in_k, out_k in (("elbow_inner_left", "elbow_outer_left"), ("cuff_inner_left", "cuff_outer_left")):
            if in_k in sleeve_l and out_k in sleeve_l:
                ix, iy = sleeve_l[in_k]
                ox, oy = sleeve_l[out_k]
                if ix > min_l_torso_x - 5.0:
                    shift = (min_l_torso_x - 5.0) - ix
                    ix += shift
                    ox += shift
                if ox > ix - min_sl_w:
                    ox = ix - min_sl_w
                sleeve_l[in_k] = (ix, iy)
                sleeve_l[out_k] = (ox, oy)
        for in_k, out_k in (("elbow_inner_right", "elbow_outer_right"), ("cuff_inner_right", "cuff_outer_right")):
            if in_k in sleeve_r and out_k in sleeve_r:
                ix, iy = sleeve_r[in_k]
                ox, oy = sleeve_r[out_k]
                if ix < max_r_torso_x + 5.0:
                    shift = (max_r_torso_x + 5.0) - ix
                    ix += shift
                    ox += shift
                if ox < ix + min_sl_w:
                    ox = ix + min_sl_w
                sleeve_r[in_k] = (ix, iy)
                sleeve_r[out_k] = (ox, oy)

    all_pts: Dict[str, Tuple[float, float]] = {
        "collar_left_peak": clp,
        "collar_left": collar_left,
        "collar_center": cc,
        "collar_right": collar_right,
        "collar_right_peak": crp,
        "shoulder_left": shoulder_left,
        "shoulder_right": shoulder_right,
        "armpit_left": armpit_left,
        "armpit_right": armpit_right,
        "side_upper_left": side_upper_left,
        "side_upper_right": side_upper_right,
        "waist_left": waist_left,
        "waist_right": waist_right,
        "hip_left": hip_left,
        "hip_right": hip_right,
        "skirt_mid_left": skirt_mid_left,
        "skirt_mid_right": skirt_mid_right,
        "hem_left": hem_left,
        "hem_mid_left": hem_mid_left,
        "hem_center": hem_center,
        "hem_mid_right": hem_mid_right,
        "hem_right": hem_right,
        **sleeve_l,
        **sleeve_r,
    }

    order = get_landmark_order(gt)
    filtered = {k: all_pts[k] for k in order}
    return filtered, (x0, y0, bw, bh)


def detect_garment_landmarks(
    garment_mask: np.ndarray,
) -> Tuple[Dict[str, Tuple[float, float]], Tuple[int, int, int, int]]:
    """Backward-compatible 12-point garment landmark detector (subset of V2 contour)."""
    pts_v2, bbox = detect_garment_landmarks_v2(garment_mask, garment_type="short_sleeve")
    # Preserve exact 12 legacy keys
    legacy = {k: pts_v2[k] for k in LANDMARK_ORDER}
    return legacy, bbox


# =============================================================================
# Target Body Landmark Placement (2 Transparent Presets)
# =============================================================================
def _ordered_pose_pair(pose: PoseResult, name: str) -> Tuple[np.ndarray, np.ndarray]:
    points = [
        np.array(pose.landmarks[f"left_{name}"], dtype=np.float32),
        np.array(pose.landmarks[f"right_{name}"], dtype=np.float32),
    ]
    points.sort(key=lambda point: float(point[0]))
    return points[0], points[1]


def _compute_bottom_body_points(
    garment_dict: Dict[str, Tuple[float, float]],
    pose: PoseResult,
    garment_type: str,
) -> Tuple[Dict[str, Tuple[float, float]], bool, str]:
    """Map bottom-garment landmarks to hips, knees, and ankles."""
    gt = garment_type
    h_l, h_r = _ordered_pose_pair(pose, "hip")
    k_l, k_r = _ordered_pose_pair(pose, "knee")
    a_l, a_r = _ordered_pose_pair(pose, "ankle")
    hip_mid = 0.5 * (h_l + h_r)
    knee_mid = 0.5 * (k_l + k_r)
    ankle_mid = 0.5 * (a_l + a_r)
    hip_width = max(20.0, float(np.linalg.norm(h_r - h_l)))
    lower_vec = ankle_mid - hip_mid
    lower_len = max(30.0, float(np.linalg.norm(lower_vec)))
    u_y = lower_vec / lower_len
    u_x = np.array([u_y[1], -u_y[0]], dtype=np.float32)
    if u_x[0] < 0:
        u_x = -u_x

    if gt == "skirt":
        g_waist = np.array(garment_dict["waist_right"]) - np.array(garment_dict["waist_left"])
        g_hem = np.array(garment_dict["hem_center"]) - 0.5 * (
            np.array(garment_dict["waist_left"]) + np.array(garment_dict["waist_right"])
        )
        scale = hip_width / max(20.0, float(np.linalg.norm(g_waist)))
        knee_len = float(np.linalg.norm(knee_mid - hip_mid))
        target_len = float(np.clip(np.linalg.norm(g_hem) * scale, knee_len * 0.55, lower_len))
        hem_center = hip_mid + u_y * target_len
        waist_half = max(hip_width * 0.48, 12.0)
        hip_half = max(hip_width * 0.55, 14.0)
        hem_ratio = float(
            np.clip(
                np.linalg.norm(np.array(garment_dict["hem_right"]) - np.array(garment_dict["hem_left"]))
                / max(20.0, float(np.linalg.norm(g_waist))),
                0.8,
                2.5,
            )
        )
        hem_half = max(hip_width * 0.55, waist_half * hem_ratio)
        mid_center = hip_mid + u_y * (target_len * 0.58)
        mid_half = 0.5 * (hip_half + hem_half)

        raw: Dict[str, np.ndarray] = {
            "waist_left": hip_mid - u_x * waist_half,
            "waist_right": hip_mid + u_x * waist_half,
            "hip_left": hip_mid - u_x * hip_half + u_y * (knee_len * 0.06),
            "hip_right": hip_mid + u_x * hip_half + u_y * (knee_len * 0.06),
            "skirt_mid_left": mid_center - u_x * mid_half,
            "skirt_mid_right": mid_center + u_x * mid_half,
            "hem_left": hem_center - u_x * hem_half,
            "hem_mid_left": hem_center - u_x * (hem_half * 0.5),
            "hem_center": hem_center,
            "hem_mid_right": hem_center + u_x * (hem_half * 0.5),
            "hem_right": hem_center + u_x * hem_half,
        }
        order = get_landmark_order(gt)
        return {name: (float(raw[name][0]), float(raw[name][1])) for name in order}, False, ""

    # Image-order labels keep the source left/right garment legs aligned even when
    # the person faces slightly away from the camera.
    knee_half = max(8.0, hip_width * 0.16)
    ankle_half = max(7.0, hip_width * 0.12)
    crotch_center = hip_mid + u_y * (float(np.linalg.norm(knee_mid - hip_mid)) * 0.24)
    crotch_half = max(3.0, hip_width * 0.035)
    if gt == "shorts":
        hem_center = hip_mid + u_y * (float(np.linalg.norm(knee_mid - hip_mid)) * 0.58)
        hem_half = max(10.0, hip_width * 0.30)
    else:
        hem_center = ankle_mid
        hem_half = ankle_half
    waist_half = max(hip_width * 0.55, 14.0)
    waist_inner_half = max(4.0, hip_width * 0.06)

    def point(center: np.ndarray, offset: float) -> Tuple[float, float]:
        value = center + u_x * offset
        return float(value[0]), float(value[1])

    raw: Dict[str, Tuple[float, float]] = {
        "waist_outer_left": point(hip_mid, -waist_half),
        "waist_inner_left": point(hip_mid, -waist_inner_half),
        "crotch_left": point(crotch_center, -crotch_half),
        "knee_outer_left": point(k_l, -knee_half),
        "knee_inner_left": point(k_l, knee_half),
        "hem_outer_left": point(hem_center, -hem_half),
        "hem_inner_left": point(hem_center, -max(4.0, hem_half * 0.35)),
        "hem_inner_right": point(hem_center, max(4.0, hem_half * 0.35)),
        "hem_outer_right": point(hem_center, hem_half),
        "knee_inner_right": point(k_r, -knee_half),
        "knee_outer_right": point(k_r, knee_half),
        "crotch_right": point(crotch_center, crotch_half),
        "waist_inner_right": point(hip_mid, waist_inner_half),
        "waist_outer_right": point(hip_mid, waist_half),
    }
    return {name: raw[name] for name in get_landmark_order(gt)}, False, ""


def _compute_follow_product_body_points(
    garment_dict: Dict[str, Tuple[float, float]],
    pose: PoseResult,
    garment_type: str,
) -> Tuple[Dict[str, Tuple[float, float]], bool, str]:
    """Preset `follow_product`: place garment from pose + product's true proportions."""
    gt = (garment_type or "short_sleeve").lower().strip()
    if gt in PANTS_TYPES or gt == "skirt":
        return _compute_bottom_body_points(garment_dict, pose, gt)
    img_h, img_w = pose.image_shape
    torso = pose.get_image_ordered_torso()

    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    h_l = np.array(torso["hip_left"], dtype=np.float32)
    h_r = np.array(torso["hip_right"], dtype=np.float32)
    e_l = np.array(torso["elbow_left"], dtype=np.float32)
    e_r = np.array(torso["elbow_right"], dtype=np.float32)
    w_l = np.array(torso["wrist_left"], dtype=np.float32)
    w_r = np.array(torso["wrist_right"], dtype=np.float32)

    shoulder_mid = 0.5 * (s_l + s_r)
    hip_mid = 0.5 * (h_l + h_r)

    vec_x = s_r - s_l
    shoulder_w = float(np.linalg.norm(vec_x))
    if shoulder_w < 10.0:
        shoulder_w = float(img_w) * 0.30
        u_x = np.array([1.0, 0.0], dtype=np.float32)
    else:
        u_x = vec_x / shoulder_w

    vec_y = hip_mid - shoulder_mid
    torso_h = float(np.linalg.norm(vec_y))
    if torso_h < 15.0:
        torso_h = shoulder_w * 1.45
        u_y = np.array([-u_x[1], u_x[0]], dtype=np.float32)
    else:
        u_y = vec_y / torso_h

    # Compute garment source geometry ratios (keeps product's silhouette & proportions!)
    g_sh_l = np.array(garment_dict["shoulder_left"], dtype=np.float32)
    g_sh_r = np.array(garment_dict["shoulder_right"], dtype=np.float32)
    g_ap_l = np.array(garment_dict["armpit_left"], dtype=np.float32)
    g_ap_r = np.array(garment_dict["armpit_right"], dtype=np.float32)
    g_wa_l = np.array(garment_dict["waist_left"], dtype=np.float32)
    g_wa_r = np.array(garment_dict["waist_right"], dtype=np.float32)
    g_hm_l = np.array(garment_dict["hem_left"], dtype=np.float32)
    g_hm_r = np.array(garment_dict["hem_right"], dtype=np.float32)
    g_hm_c = np.array(garment_dict["hem_center"], dtype=np.float32)
    g_clp = np.array(garment_dict.get("collar_left_peak", garment_dict["collar_left"]), dtype=np.float32)
    g_crp = np.array(garment_dict.get("collar_right_peak", garment_dict["collar_right"]), dtype=np.float32)
    g_cc = np.array(garment_dict["collar_center"], dtype=np.float32)

    g_sh_w = max(10.0, float(g_sh_r[0] - g_sh_l[0]))
    g_ap_w = max(10.0, float(g_ap_r[0] - g_ap_l[0]))
    g_wa_w = max(10.0, float(g_wa_r[0] - g_wa_l[0]))
    g_hm_w = max(10.0, float(g_hm_r[0] - g_hm_l[0]))
    g_top_y = 0.5 * (g_clp[1] + g_crp[1])
    g_total_h = max(20.0, float(g_hm_c[1] - g_top_y))
    g_collar_w_ratio = float(np.clip((g_crp[0] - g_clp[0]) / g_sh_w, 0.24, 0.62))
    g_collar_depth_ratio = float(np.clip((g_cc[1] - g_top_y) / g_total_h, 0.03, 0.26))
    g_sh_drop_ratio = float(np.clip((0.5 * (g_sh_l[1] + g_sh_r[1]) - g_top_y) / g_total_h, 0.02, 0.16))
    g_ap_y_ratio = float(np.clip((0.5 * (g_ap_l[1] + g_ap_r[1]) - g_top_y) / g_total_h, 0.16, 0.45))

    # Scale garment shoulder width slightly wider than skeletal shoulder joint distance
    target_sh_w = shoulder_w * 1.18
    px_scale = target_sh_w / g_sh_w

    # Determine target garment length from top shoulder to hem
    # Keep product length proportional while respecting anatomical body scale
    if gt in DRESS_TYPES:
        # Dress length: driven by product aspect ratio, anchored to waist/hip/knee!
        est_dress_h = g_total_h * px_scale
        min_dress_h = torso_h * (0.95 if gt == "short_dress" else 1.55)
        max_dress_h = torso_h * (1.65 if gt == "short_dress" else 2.85)
        target_total_h = float(np.clip(est_dress_h, min_dress_h, max_dress_h))
    else:
        est_top_h = g_total_h * px_scale
        target_total_h = float(np.clip(est_top_h, torso_h * 0.90, torso_h * 1.20))

    # Top collar peak sits at neck base / trapezius crest above MediaPipe skeletal shoulder joints
    top_y_offset = -torso_h * 0.21
    sh_y_offset = top_y_offset + target_total_h * g_sh_drop_ratio
    collar_center_y = top_y_offset + target_total_h * g_collar_depth_ratio
    ap_y = top_y_offset + target_total_h * g_ap_y_ratio
    hem_y = top_y_offset + target_total_h

    def center_at(y_dist: float) -> np.ndarray:
        t = float(np.clip(y_dist / max(1.0, torso_h), -0.25, 2.5))
        # Gently extrapolate torso axis downward for dresses
        return shoulder_mid + t * (hip_mid - shoulder_mid)

    if gt == "short_dress":
        knee_l, knee_r = _ordered_pose_pair(pose, "knee")
        knee_mid = 0.5 * (knee_l + knee_r)
        knee_distance = float(np.dot(knee_mid - shoulder_mid, u_y))
        hem_y = min(hem_y, max(torso_h * 0.85, knee_distance - torso_h * 0.06))

    # Check if dress hem extends past the visible bottom of the image
    hem_clipped = False
    warning = ""
    raw_hem_pt = center_at(hem_y)
    if gt in DRESS_TYPES and gt != "short_dress" and float(raw_hem_pt[1]) > img_h - 4.0:
        overflow_px = float(raw_hem_pt[1]) - (img_h - 4.0)
        hem_clipped = True
        warning = (
            f"Ảnh người bị cắt khung trước vị trí gấu váy dự kiến (vượt đáy ảnh +{overflow_px:.0f} px). "
            "Gấu váy được neo tại mép dưới nhìn thấy; không kéo co về gấu áo cũ — bạn có thể kéo chỉnh gấu trong vùng nhìn thấy."
        )
        # Recompute hem_y so hem sits cleanly at img_h - 4 along torso axis
        if abs(float(u_y[1])) > 0.2:
            hem_y = (img_h - 4.0 - float(shoulder_mid[1])) / float(u_y[1])

    # Widths preserving product silhouette ratios relative to shoulder width
    sh_half = target_sh_w * 0.5
    collar_half = sh_half * g_collar_w_ratio
    ap_half = float(np.clip(g_ap_w / g_sh_w, 0.65, 1.05)) * sh_half
    wa_half = float(np.clip(g_wa_w / g_sh_w, 0.58, 1.08)) * sh_half
    hip_w_pose = float(np.linalg.norm(h_r - h_l))
    hm_ratio = float(np.clip(g_hm_w / g_sh_w, 0.65, 1.65 if gt in DRESS_TYPES else 1.15))
    hm_half = max(hip_w_pose * (0.85 if gt in DRESS_TYPES else 0.68), sh_half * hm_ratio)

    # Collar 5 points
    clp = shoulder_mid - u_x * collar_half + u_y * top_y_offset
    crp = shoulder_mid + u_x * collar_half + u_y * top_y_offset
    cc = shoulder_mid + u_y * collar_center_y
    cl = shoulder_mid - u_x * (collar_half * 0.52) + u_y * (0.45 * top_y_offset + 0.55 * collar_center_y)
    cr = shoulder_mid + u_x * (collar_half * 0.52) + u_y * (0.45 * top_y_offset + 0.55 * collar_center_y)

    # Shoulders & Armpits
    sh_l = shoulder_mid - u_x * sh_half + u_y * sh_y_offset
    sh_r = shoulder_mid + u_x * sh_half + u_y * sh_y_offset
    ap_l = center_at(ap_y) - u_x * ap_half
    ap_r = center_at(ap_y) + u_x * ap_half

    # Sleeves follow pose shoulder -> elbow (-> wrist for long sleeve) vectors!
    def _arm_unit(p_start: np.ndarray, p_end: np.ndarray, default_dir: np.ndarray) -> Tuple[np.ndarray, float]:
        v = p_end - p_start
        ln = float(np.linalg.norm(v))
        if ln < 8.0:
            return default_dir / max(1e-6, float(np.linalg.norm(default_dir))), torso_h * 0.55
        return v / ln, ln

    u_arm_l, len_ua_l = _arm_unit(s_l, e_l, -0.35 * u_x + 0.94 * u_y)
    u_arm_r, len_ua_r = _arm_unit(s_r, e_r, 0.35 * u_x + 0.94 * u_y)
    u_fa_l, len_fa_l = _arm_unit(e_l, w_l, u_arm_l)
    u_fa_r, len_fa_r = _arm_unit(e_r, w_r, u_arm_r)

    # Outward normals perpendicular to arm vectors
    def _outward_normal(u_dir: np.ndarray, is_left: bool) -> np.ndarray:
        n1 = np.array([-u_dir[1], u_dir[0]], dtype=np.float32)
        n2 = -n1
        desired = -u_x if is_left else u_x
        return n1 if float(np.dot(n1, desired)) >= float(np.dot(n2, desired)) else n2

    n_ua_l = _outward_normal(u_arm_l, True)
    n_ua_r = _outward_normal(u_arm_r, False)
    n_fa_l = _outward_normal(u_fa_l, True)
    n_fa_r = _outward_normal(u_fa_r, False)

    sleeve_pts: Dict[str, np.ndarray] = {}
    if gt == "long_sleeve":
        elbow_half_w = max(12.0, shoulder_w * 0.17)
        cuff_half_w = max(10.0, shoulder_w * 0.13)
        n_el_l = _outward_normal(0.5 * (u_arm_l + u_fa_l), True)
        n_el_r = _outward_normal(0.5 * (u_arm_r + u_fa_r), False)
        sleeve_pts["elbow_outer_left"] = e_l + n_el_l * elbow_half_w
        sleeve_pts["elbow_inner_left"] = e_l - n_el_l * elbow_half_w
        sleeve_pts["elbow_inner_right"] = e_r - n_el_r * elbow_half_w
        sleeve_pts["elbow_outer_right"] = e_r + n_el_r * elbow_half_w
        sleeve_pts["cuff_outer_left"] = w_l + n_fa_l * cuff_half_w
        sleeve_pts["cuff_inner_left"] = w_l - n_fa_l * cuff_half_w
        sleeve_pts["cuff_inner_right"] = w_r - n_fa_r * cuff_half_w
        sleeve_pts["cuff_outer_right"] = w_r + n_fa_r * cuff_half_w
    elif gt == "sleeveless":
        sleeve_pts = {}
    else:
        # Short sleeve length proportional to product sleeve projection
        g_cl_out = np.array(garment_dict.get("cuff_outer_left", garment_dict["armpit_left"]), dtype=np.float32)
        g_cr_out = np.array(garment_dict.get("cuff_outer_right", garment_dict["armpit_right"]), dtype=np.float32)
        g_sl_len = 0.5 * (
            float(np.linalg.norm(g_cl_out - g_sh_l)) + float(np.linalg.norm(g_cr_out - g_sh_r))
        ) * px_scale
        sl_len_l = float(np.clip(g_sl_len, len_ua_l * 0.30, len_ua_l * 0.88))
        sl_len_r = float(np.clip(g_sl_len, len_ua_r * 0.30, len_ua_r * 0.88))
        cuff_w = max(12.0, shoulder_w * 0.22)
        cuff_mid_l = s_l + u_arm_l * sl_len_l
        cuff_mid_r = s_r + u_arm_r * sl_len_r
        sleeve_pts["cuff_outer_left"] = cuff_mid_l + n_ua_l * (cuff_w * 0.65)
        sleeve_pts["cuff_inner_left"] = cuff_mid_l - n_ua_l * (cuff_w * 0.45)
        sleeve_pts["cuff_inner_right"] = cuff_mid_r - n_ua_r * (cuff_w * 0.45)
        sleeve_pts["cuff_outer_right"] = cuff_mid_r + n_ua_r * (cuff_w * 0.65)

    # Torso sides & Dress waist/hip/skirt
    if gt in DRESS_TYPES:
        su_y = ap_y + (hem_y - ap_y) * 0.16
        wa_y = ap_y + (hem_y - ap_y) * 0.32
        hi_y = ap_y + (hem_y - ap_y) * 0.54
        sk_y = ap_y + (hem_y - ap_y) * 0.76
        su_half = 0.65 * ap_half + 0.35 * wa_half
        hi_half = max(hip_w_pose * 0.78, 0.55 * wa_half + 0.45 * hm_half)
        sk_half = 0.45 * hi_half + 0.55 * hm_half
    else:
        su_y = ap_y + (hem_y - ap_y) * 0.28
        wa_y = ap_y + (hem_y - ap_y) * 0.60
        hi_y = ap_y + (hem_y - ap_y) * 0.78
        sk_y = ap_y + (hem_y - ap_y) * 0.88
        su_half = 0.55 * ap_half + 0.45 * wa_half
        hi_half = 0.45 * wa_half + 0.55 * hm_half
        sk_half = 0.25 * wa_half + 0.75 * hm_half

    # Hem 5 points
    hem_c_base = center_at(hem_y)
    hem_l_pt = hem_c_base - u_x * hm_half
    hem_r_pt = hem_c_base + u_x * hm_half
    hem_ml_pt = hem_c_base - u_x * (hm_half * 0.5) + u_y * (torso_h * 0.01)
    hem_mr_pt = hem_c_base + u_x * (hm_half * 0.5) + u_y * (torso_h * 0.01)
    hem_c_pt = hem_c_base + u_y * (torso_h * 0.015)

    raw_body: Dict[str, np.ndarray] = {
        "collar_left_peak": clp,
        "collar_left": cl,
        "collar_center": cc,
        "collar_right": cr,
        "collar_right_peak": crp,
        "shoulder_left": sh_l,
        "shoulder_right": sh_r,
        "armpit_left": ap_l,
        "armpit_right": ap_r,
        "side_upper_left": center_at(su_y) - u_x * su_half,
        "side_upper_right": center_at(su_y) + u_x * su_half,
        "waist_left": center_at(wa_y) - u_x * wa_half,
        "waist_right": center_at(wa_y) + u_x * wa_half,
        "hip_left": center_at(hi_y) - u_x * hi_half,
        "hip_right": center_at(hi_y) + u_x * hi_half,
        "skirt_mid_left": center_at(sk_y) - u_x * sk_half,
        "skirt_mid_right": center_at(sk_y) + u_x * sk_half,
        "hem_left": hem_l_pt,
        "hem_mid_left": hem_ml_pt,
        "hem_center": hem_c_pt,
        "hem_mid_right": hem_mr_pt,
        "hem_right": hem_r_pt,
        **sleeve_pts,
    }

    order = get_landmark_order(gt)
    out = {k: (float(raw_body[k][0]), float(raw_body[k][1])) for k in order}
    out = _enforce_non_crossing_sleeves(out, gt)
    return out, hem_clipped, warning


def _enforce_non_crossing_sleeves(
    pts: Dict[str, Tuple[float, float]],
    garment_type: str,
) -> Dict[str, Tuple[float, float]]:
    """Keep sleeve inner/outer points cleanly separated from torso side edges so
    mesh triangles never invert or self-intersect when arms hang near the torso."""
    res = dict(pts)
    gt = (garment_type or "short_sleeve").lower().strip()
    if "armpit_left" not in res or "cuff_inner_left" not in res:
        return res

    # Left side boundary X near upper torso
    torso_l_x = min(
        res["armpit_left"][0],
        res.get("side_upper_left", res["armpit_left"])[0],
        res.get("waist_left", res["armpit_left"])[0] if gt == "long_sleeve" else res["armpit_left"][0],
    )
    torso_r_x = max(
        res["armpit_right"][0],
        res.get("side_upper_right", res["armpit_right"])[0],
        res.get("waist_right", res["armpit_right"])[0] if gt == "long_sleeve" else res["armpit_right"][0],
    )

    # Ensure cuff_inner sits strictly outside torso edge and cuff_outer strictly outside cuff_inner
    def _push_left(inner_k: str, outer_k: str, ref_x: float, min_w: float = 10.0):
        if inner_k not in res or outer_k not in res:
            return
        ix, iy = res[inner_k]
        ox, oy = res[outer_k]
        if ix > ref_x - 5.0:
            shift = (ref_x - 5.0) - ix
            ix += shift
            ox += shift
        if ox > ix - min_w:
            ox = ix - min_w
        res[inner_k] = (ix, iy)
        res[outer_k] = (ox, oy)

    def _push_right(inner_k: str, outer_k: str, ref_x: float, min_w: float = 10.0):
        if inner_k not in res or outer_k not in res:
            return
        ix, iy = res[inner_k]
        ox, oy = res[outer_k]
        if ix < ref_x + 5.0:
            shift = (ref_x + 5.0) - ix
            ix += shift
            ox += shift
        if ox < ix + min_w:
            ox = ix + min_w
        res[inner_k] = (ix, iy)
        res[outer_k] = (ox, oy)

    if gt == "long_sleeve":
        _push_left("elbow_inner_left", "elbow_outer_left", torso_l_x, min_w=12.0)
        _push_left("cuff_inner_left", "cuff_outer_left", torso_l_x, min_w=10.0)
        _push_right("elbow_inner_right", "elbow_outer_right", torso_r_x, min_w=12.0)
        _push_right("cuff_inner_right", "cuff_outer_right", torso_r_x, min_w=10.0)
    else:
        _push_left("cuff_inner_left", "cuff_outer_left", torso_l_x, min_w=12.0)
        _push_right("cuff_inner_right", "cuff_outer_right", torso_r_x, min_w=12.0)

    # Also ensure shoulder sits strictly above armpit and cuff sits below shoulder
    for side in ("left", "right"):
        sh_k = f"shoulder_{side}"
        ap_k = f"armpit_{side}"
        ci_k = f"cuff_inner_{side}"
        co_k = f"cuff_outer_{side}"
        if sh_k in res and ap_k in res:
            if res[ap_k][1] < res[sh_k][1] + 12.0:
                res[ap_k] = (res[ap_k][0], res[sh_k][1] + 12.0)
        if sh_k in res and co_k in res and ci_k in res:
            min_cuff_y = res[sh_k][1] + 16.0
            if res[co_k][1] < min_cuff_y:
                res[co_k] = (res[co_k][0], min_cuff_y)
            if res[ci_k][1] < min_cuff_y:
                res[ci_k] = (res[ci_k][0], min_cuff_y)

    # Keep side_upper strictly between armpit and waist vertically
    for side in ("left", "right"):
        ap_k, su_k, wa_k = f"armpit_{side}", f"side_upper_{side}", f"waist_{side}"
        if ap_k in res and su_k in res and wa_k in res:
            ay, sy, wy = res[ap_k][1], res[su_k][1], res[wa_k][1]
            if not (ay + 4.0 <= sy <= wy - 4.0):
                res[su_k] = (res[su_k][0], 0.5 * (ay + wy))

    return res


def _compute_match_old_garment_body_points(
    garment_dict: Dict[str, Tuple[float, float]],
    pose: PoseResult,
    parsing: Optional[HumanParsingResult],
    garment_type: str,
) -> Tuple[Dict[str, Tuple[float, float]], bool, str]:
    """Preset `match_old_garment`: anchor landmarks tightly to the old clothing contour."""
    gt = (garment_type or "short_sleeve").lower().strip()
    pose_pts, hem_clipped, warning = _compute_follow_product_body_points(garment_dict, pose, gt)

    if gt in PANTS_TYPES or gt == "skirt":
        return pose_pts, hem_clipped, warning

    if parsing is None or not parsing.available:
        return pose_pts, hem_clipped, (
            warning or "Không có human parsing; chế độ Khớp dáng áo cũ dùng ước lượng từ pose."
        )

    old_mask = parsing.get_old_garment_mask(gt)
    if int((old_mask > 127).sum()) < 200:
        return pose_pts, hem_clipped, warning

    # Detect semantic contour points directly on the person's existing garment mask!
    old_pts, (ox0, oy0, obw, obh) = detect_garment_landmarks_v2(old_mask, garment_type=gt)

    # On worn short-sleeve shirts, hanging sleeves often touch the ribcage so the upper
    # contour stays wide down to ~50% height. Refine worn armpit & cuff landmarks using
    # the lower torso width (62%-85% height) + pose shoulder line so sleeves & torso align cleanly.
    if gt == "short_sleeve":
        bin_old = ((old_mask > 127).astype(np.uint8)) * 255
        wa_lx = old_pts["waist_left"][0]
        wa_rx = old_pts["waist_right"][0]
        body_cx = 0.5 * (wa_lx + wa_rx)
        # Scan upward from waist (72% height) to find true ribcage-to-sleeve notch
        y_w = oy0 + int(round(obh * 0.72))
        y_top_scan = oy0 + int(round(obh * 0.28))
        rib_l_vals, rib_r_vals = [], []
        for f in (0.64, 0.70, 0.76, 0.82):
            sp = _central_row_span(bin_old, oy0 + int(round(obh * f)), body_cx)
            if sp is not None:
                rib_l_vals.append(sp[0])
                rib_r_vals.append(sp[1])
        if rib_l_vals:
            rib_lx = float(np.median(rib_l_vals))
            rib_rx = float(np.median(rib_r_vals))
            rib_w = max(20.0, rib_rx - rib_lx)
            # Armpit Y: highest row above waist where width jumps sharply outward into sleeves
            ap_ly = float(oy0 + obh * 0.50)
            ap_ry = float(oy0 + obh * 0.50)
            for y in range(y_w, y_top_scan, -1):
                sp = _row_span(bin_old, y)
                if sp is None:
                    continue
                if sp[0] < rib_lx - rib_w * 0.12:
                    ap_ly = float(y + 1)
                    break
            for y in range(y_w, y_top_scan, -1):
                sp = _row_span(bin_old, y)
                if sp is None:
                    continue
                if sp[1] > rib_rx + rib_w * 0.12:
                    ap_ry = float(y + 1)
                    break
            # Refine worn shoulder outer corners along upper 15-20% of old garment contour
            sh_row_old = oy0 + int(round(obh * 0.17))
            sh_sp_old = _row_span(bin_old, sh_row_old)
            if sh_sp_old is not None:
                old_pts["shoulder_left"] = (float(sh_sp_old[0]) - 2.0, float(sh_row_old) - 2.0)
                old_pts["shoulder_right"] = (float(sh_sp_old[1]) + 2.0, float(sh_row_old) - 2.0)
            old_pts["armpit_left"] = (rib_lx, ap_ly)
            old_pts["armpit_right"] = (rib_rx, ap_ry)
            # Re-place side_upper halfway between refined armpit and waist along rib edge
            su_ly = 0.5 * (ap_ly + old_pts["waist_left"][1])
            su_ry = 0.5 * (ap_ry + old_pts["waist_right"][1])
            sp_sul = _central_row_span(bin_old, int(round(su_ly)), body_cx)
            sp_sur = _central_row_span(bin_old, int(round(su_ry)), body_cx)
            old_pts["side_upper_left"] = (
                float(max(rib_lx - 4.0, sp_sul[0])) if sp_sul else rib_lx,
                su_ly,
            )
            old_pts["side_upper_right"] = (
                float(min(rib_rx + 4.0, sp_sur[1])) if sp_sur else rib_rx,
                su_ry,
            )
            # Re-detect short sleeve cuffs cleanly outside the refined armpits
            sl_l = _detect_sleeve_landmarks(
                bin_old, "left", old_pts["shoulder_left"], old_pts["armpit_left"], gt, ox0, oy0, obw, obh
            )
            sl_r = _detect_sleeve_landmarks(
                bin_old, "right", old_pts["shoulder_right"], old_pts["armpit_right"], gt, ox0, oy0, obw, obh
            )
            old_pts.update(sl_l)
            old_pts.update(sl_r)

    # Blend/anchor contour points with gentle safety check against extreme pose deviation
    torso = pose.get_image_ordered_torso()
    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    sh_w = max(25.0, float(np.linalg.norm(s_r - s_l)))
    max_dev = sh_w * 1.10

    blended: Dict[str, Tuple[float, float]] = {}
    for k in get_landmark_order(gt):
        p_pose = np.array(pose_pts[k], dtype=np.float32)
        p_old = np.array(old_pts[k], dtype=np.float32)
        dist = float(np.linalg.norm(p_old - p_pose))
        if dist <= max_dev:
            # Trust old garment contour strongly (0.90 contour + 0.10 pose stabilizer)
            # Slightly expand outer edges by 2px so new garment cleanly covers old seams
            pt = 0.92 * p_old + 0.08 * p_pose
        else:
            # Clamp far outlier (e.g. heavily occluded sleeve) partway toward pose
            pt = 0.45 * p_old + 0.55 * p_pose
        blended[k] = (float(pt[0]), float(pt[1]))

    # For collar/shoulders, expand slightly upward (-2 px) so old collar edge is completely covered
    for ck in ("collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak",
               "shoulder_left", "shoulder_right"):
        if ck in blended:
            blended[ck] = (blended[ck][0], blended[ck][1] - 2.0)

    blended = _enforce_non_crossing_sleeves(blended, gt)
    return blended, False, ""


def match_garment_to_body(
    garment_mask: np.ndarray,
    pose: PoseResult,
    adjustments: Optional[ManualAdjustments] = None,
    garment_type: str = "short_sleeve",
    fit_preset: str = "follow_product",
    parsing: Optional[HumanParsingResult] = None,
    legacy_12_mode: bool = False,
) -> MatchedLandmarks:
    """Compute paired garment -> body target coordinates with preset & global/local transforms.

    Default uses the rich garment-type schema (22–26 pts). Pass `legacy_12_mode=True`
    only for exact Stage 0 / A-baseline ablation comparisons.
    """
    adj = adjustments or ManualAdjustments()
    schema_key = "legacy_12" if legacy_12_mode else (garment_type or "short_sleeve").lower().strip()
    if schema_key not in SCHEMAS:
        schema_key = "short_sleeve"
    specs = get_schema(schema_key)
    order = [s.id for s in specs]

    if legacy_12_mode:
        garment_auto_dict, bbox = detect_garment_landmarks(garment_mask)
    else:
        garment_auto_dict, bbox = detect_garment_landmarks_v2(garment_mask, garment_type=schema_key)

    # Apply optional source garment node overrides/deltas
    gh, gw = garment_mask.shape[:2]
    garment_dict: Dict[str, Tuple[float, float]] = {}
    for name in order:
        gx, gy = garment_auto_dict[name]
        if adj.garment_point_deltas and name in adj.garment_point_deltas:
            dx_g, dy_g = adj.garment_point_deltas[name]
            if np.isfinite(dx_g) and np.isfinite(dy_g):
                gx += float(dx_g)
                gy += float(dy_g)
        if adj.garment_point_overrides and name in adj.garment_point_overrides:
            ox, oy = adj.garment_point_overrides[name]
            if np.isfinite(ox) and np.isfinite(oy):
                gx, gy = float(ox), float(oy)
        garment_dict[name] = (
            float(np.clip(gx, -0.2 * gw, 1.2 * gw)),
            float(np.clip(gy, -0.2 * gh, 1.2 * gh)),
        )

    # Compute automatic target body landmarks according to selected fit preset
    preset = (fit_preset or "follow_product").lower().strip()
    if preset == "match_old_garment" and not legacy_12_mode:
        body_auto_dict, hem_clipped, warning = _compute_match_old_garment_body_points(
            garment_dict, pose, parsing=parsing, garment_type=schema_key
        )
    else:
        body_auto_dict, hem_clipped, warning = _compute_follow_product_body_points(
            garment_dict, pose, garment_type=schema_key
        )

        if (
            preset == "match_old_garment"
            and not legacy_12_mode
            and schema_key == "short_sleeve"
            and parsing is not None
            and parsing.available
        ):
            body_auto_dict, fit_note = refine_auto_fit(
                garment_dict,
                body_auto_dict,
                bbox,
                pose,
                parsing
            )

            warning = " | ".join(
                x for x in (warning, fit_note) if x
            )

    # Compute stable transform center (centroid of auto body points)
    auto_arr = np.array([body_auto_dict[n] for n in order], dtype=np.float32)
    center = (float(auto_arr[:, 0].mean()), float(auto_arr[:, 1].mean()))

    img_h, img_w = pose.image_shape
    min_x, max_x = -0.35 * img_w, 1.35 * img_w
    min_y, max_y = -0.35 * img_h, 1.35 * img_h

    # Apply p_display = T_global(p_auto + delta_local), with legacy absolute override support
    body_dict: Dict[str, Tuple[float, float]] = {}
    for name in order:
        ax, ay = body_auto_dict[name]
        if adj.point_deltas and name in adj.point_deltas:
            dlx, dly = adj.point_deltas[name]
            if np.isfinite(dlx) and np.isfinite(dly):
                ax += float(dlx)
                ay += float(dly)

        tx, ty = apply_global_transform_point((ax, ay), name, center, adj)

        # Legacy absolute point_overrides take direct precedence when provided
        if adj.point_overrides and name in adj.point_overrides:
            ox, oy = adj.point_overrides[name]
            if np.isfinite(ox) and np.isfinite(oy):
                tx, ty = float(ox), float(oy)

        body_dict[name] = (
            float(np.clip(tx, min_x, max_x)),
            float(np.clip(ty, min_y, max_y)),
        )

    garment_arr = np.array([garment_dict[n] for n in order], dtype=np.float32)
    body_arr = np.array([body_dict[n] for n in order], dtype=np.float32)

    # Guard against degenerate collapsed target landmarks
    span_x = float(body_arr[:, 0].max() - body_arr[:, 0].min())
    span_y = float(body_arr[:, 1].max() - body_arr[:, 1].min())
    if span_x < 10.0 or span_y < 10.0:
        for name in order:
            ax, ay = body_auto_dict[name]
            body_dict[name] = (
                float(np.clip(ax, min_x, max_x)),
                float(np.clip(ay, min_y, max_y)),
            )
        body_arr = np.array([body_dict[n] for n in order], dtype=np.float32)

    return MatchedLandmarks(
        names=order,
        garment_points=garment_arr,
        body_points=body_arr,
        garment_dict=garment_dict,
        body_dict=body_dict,
        garment_bbox=bbox,
        garment_type=schema_key,
        fit_preset=preset,
        specs=specs,
        body_auto_dict=body_auto_dict,
        garment_auto_dict=garment_auto_dict,
        transform_center=center,
        hem_clipped=hem_clipped,
        warning=warning,
    )


# =============================================================================
# Visualization
# =============================================================================
_REGION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "collar": (255, 190, 0),
    "shoulder": (255, 80, 60),
    "sleeve_left": (60, 210, 255),
    "sleeve_right": (60, 210, 255),
    "armpit": (230, 80, 230),
    "side_left": (80, 230, 120),
    "side_right": (80, 230, 120),
    "waist": (100, 255, 100),
    "hip": (255, 140, 40),
    "hem": (255, 60, 140),
}


def draw_landmarks_overlay(
    image_rgb: np.ndarray,
    points_dict: Dict[str, Tuple[float, float]],
    title: str = "",
    garment_type: str = "short_sleeve",
    bad_points: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Visualize semantic landmarks, garment contour polygon, and any flagged bad nodes."""
    vis = image_rgb.copy()
    bad_set = set(bad_points or ())

    # Auto-infer schema if points_dict has only legacy 12 keys
    if len(points_dict) == 12 and set(points_dict.keys()) == set(LANDMARK_ORDER):
        schema_key = "legacy_12"
    else:
        schema_key = garment_type if garment_type in CONTOUR_ORDERS else "short_sleeve"

    contour_keys = [k for k in get_contour_order(schema_key) if k in points_dict]
    if len(contour_keys) >= 3:
        pts = np.array(
            [[int(round(points_dict[k][0])), int(round(points_dict[k][1]))] for k in contour_keys],
            dtype=np.int32,
        )
        cv2.polylines(vis, [pts], isClosed=True, color=(50, 180, 255), thickness=2, lineType=cv2.LINE_AA)

    spec_map = {s.id: s for s in get_schema(schema_key)}
    ordered_keys = [k for k in get_landmark_order(schema_key) if k in points_dict]
    for idx, name in enumerate(ordered_keys):
        x, y = int(round(points_dict[name][0])), int(round(points_dict[name][1]))
        spec = spec_map.get(name)
        color = (255, 0, 0) if name in bad_set else _REGION_COLORS.get(spec.region if spec else "", (255, 60, 60))
        radius = 7 if name in bad_set else 4
        cv2.circle(vis, (x, y), radius, color, -1, cv2.LINE_AA)
        cv2.circle(vis, (x, y), radius + 1, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(idx + 1),
            (x + 5, y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            str(idx + 1),
            (x + 5, y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )

    if title:
        cv2.putText(
            vis, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 3, cv2.LINE_AA
        )
        cv2.putText(
            vis, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 120, 255), 1, cv2.LINE_AA
        )
    return vis
