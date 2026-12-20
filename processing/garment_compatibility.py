"""M02.2 — Garment structure classification and same-category compatibility rules.

Pure geometry + color + existing-module analysis (Mini U-Net mask, FASHN Human
Parsing, MediaPipe Pose). Zero additional neural networks and zero PyTorch
imports so CPU/ONNX inference remains lightweight and fast.

Separates two distinct concepts:
  1. `same_category`: whether product and worn garment share the same broad
     category (`top`, `dress`, `bottom`).
  2. `structurally_compatible`: whether sleeve, shoulder/strap, collar, and
     torso/body structures are anatomically compatible for automatic
     same-category contour fitting.

Outputs a transparent 3-tier decision:
  - `auto_fit`: same category, structurally compatible, and sufficient confidence.
  - `manual_edit_required`: low confidence / occlusion ambiguity, or partial
    structural mismatch where blind auto-fitting is unsafe without manual
    landmark adjustment.
  - `reject`: cross-category or severe structural incompatibility (e.g.
    long-sleeve regular-shoulder top vs sleeveless spaghetti-strap camisole).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

import cv2
import numpy as np

from processing.body_validation import validate_person_coverage
from processing.human_parsing import HumanParsingResult
from processing.pose_detection import PoseResult
from processing.segmentation import SegmentationResult


# Canonical attribute vocabularies
GARMENT_CATEGORIES = ("top", "dress", "bottom", "unknown")
SLEEVE_TYPES = (
    "sleeveless",
    "short_sleeve",
    "three_quarter_sleeve",
    "long_sleeve",
    "none",
    "unknown",
)
SHOULDER_STRUCTURES = (
    "spaghetti_strap",
    "wide_strap",
    "regular_shoulder",
    "none",
    "unknown",
)
COLLAR_TYPES = (
    "high_neck",
    "shirt_collar",
    "round_neck",
    "scoop_neck",
    "v_neck",
    "none",
    "unknown",
)
BODY_STRUCTURES = (
    "standard_torso",
    "cropped_torso",
    "long_torso",
    "bodysuit",
    "dress_fitted",
    "dress_flared",
    "pants_full",
    "shorts",
    "skirt_flared",
    "unknown",
)

_SLEEVE_LEVEL: Dict[str, int] = {
    "sleeveless": 0,
    "short_sleeve": 1,
    "three_quarter_sleeve": 2,
    "long_sleeve": 3,
}

# Confidence & geometric safety thresholds for gating automatic fitting
MIN_OVERALL_CONFIDENCE = 0.65
MIN_CATEGORY_CONFIDENCE = 0.70
MIN_SLEEVE_CONFIDENCE = 0.60
MIN_SHOULDER_CONFIDENCE = 0.60
MIN_COLLAR_CONFIDENCE = 0.58
MAX_AUTO_FIT_COLLAR_DEPTH_DELTA = 0.12
MAX_PARTIAL_COLLAR_DEPTH_DELTA = 0.08
MIN_PARTIAL_COLLAR_CONFIDENCE = 0.70


@dataclass
class GarmentStructureProfile:
    """Structured geometric & semantic description of a garment."""

    source: str  # "product" | "person_worn"
    category: str  # "top" | "dress" | "bottom" | "unknown"
    garment_type: str  # Compatible with landmark_matching.GARMENT_TYPES or "unknown"
    sleeve_type: str
    collar_type: str
    shoulder_structure: str
    body_structure: str
    category_confidence: float
    sleeve_confidence: float
    collar_confidence: float
    shoulder_confidence: float
    body_confidence: float
    overall_confidence: float
    occlusion_flags: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AxisCompatibility:
    """Per-axis compatibility verdict between product and person worn garment."""

    axis: str  # "category" | "sleeve" | "shoulder" | "collar" | "body"
    product_value: str
    person_value: str
    status: str  # "compatible" | "partial" | "incompatible" | "uncertain"
    score: float  # [0.0, 1.0]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompatibilityDecision:
    """Decision output for M02.2 automatic same-category fitting gate."""

    same_category: bool
    structurally_compatible: bool
    auto_fit_allowed: bool
    decision: str  # "auto_fit" | "manual_edit_required" | "reject"
    recommended_garment_type: str
    confidence: float
    product_profile: GarmentStructureProfile
    person_profile: GarmentStructureProfile
    axes: Dict[str, AxisCompatibility]
    reasons: List[str] = field(default_factory=list)
    advisories: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "same_category": self.same_category,
            "structurally_compatible": self.structurally_compatible,
            "auto_fit_allowed": self.auto_fit_allowed,
            "decision": self.decision,
            "recommended_garment_type": self.recommended_garment_type,
            "confidence": round(float(self.confidence), 4),
            "product_profile": self.product_profile.to_dict(),
            "person_profile": self.person_profile.to_dict(),
            "axes": {k: v.to_dict() for k, v in self.axes.items()},
            "reasons": list(self.reasons),
            "advisories": list(self.advisories),
        }


# =============================================================================
# Shared Low-Level Geometry Helpers
# =============================================================================
def _row_runs(mask_bool: np.ndarray, y_idx: int) -> Tuple[List[Tuple[int, int, int]], int, int, int]:
    """Return contiguous foreground runs (x_start, x_end, length) on row `y_idx`."""
    row = mask_bool[y_idx]
    xs = np.flatnonzero(row)
    if xs.size == 0:
        return [], 0, 0, 0
    splits = np.where(np.diff(xs) > 1)[0] + 1
    runs = np.split(xs, splits)
    spans = [(int(r[0]), int(r[-1]), int(r.size)) for r in runs]
    return spans, int(xs[0]), int(xs[-1]), int(xs.size)


def _sample_row_fg_ratio(crop: np.ndarray, frac: float) -> float:
    bh, bw = crop.shape
    yy = int(np.clip(round(frac * (bh - 1)), 0, bh - 1))
    return float(crop[yy].sum()) / float(max(1, bw))


def _analyze_neckline_curve_shape(
    curve_y: np.ndarray,
    y_peak: float,
    ref_height: float,
    ref_width: float,
) -> Dict[str, float]:
    """Measure neckline opening depth, width, and V-vs-U bottom sharpness.

    To stay invariant to tall vertical spaghetti-strap gaps above a V-chest,
    shape fitting (V-triangle vs U-parabola) is evaluated both on the full
    curve and on the lower 70% depth band (`v >= 0.30` re-normalized to [0, 1]).
    """
    n = int(curve_y.size)
    if n < 5 or ref_height <= 1.0 or ref_width <= 1.0:
        return {
            "depth_norm": 0.0,
            "width_norm": 0.0,
            "auc": 0.0,
            "lower_auc": 0.0,
            "w80_over_w20": 1.0,
            "lower_w80_over_w20": 1.0,
            "lower_v_err": 0.0,
            "lower_u_err": 0.0,
        }

    depth_px = float(np.max(curve_y) - y_peak)
    depth_norm = max(0.0, depth_px / float(ref_height))
    width_norm = float(n) / float(ref_width)
    if depth_px < 4.0:
        return {
            "depth_norm": round(depth_norm, 4),
            "width_norm": round(width_norm, 4),
            "auc": 0.0,
            "lower_auc": 0.0,
            "w80_over_w20": 1.0,
            "lower_w80_over_w20": 1.0,
            "lower_v_err": 0.0,
            "lower_u_err": 0.0,
        }

    v = np.clip((curve_y.astype(np.float32) - float(y_peak)) / depth_px, 0.0, 1.0)
    # Remove tiny rectangular neck-label bumps while preserving broad V/U neckline apex
    k_med = max(5, int(round(v.size * 0.09)) | 1)
    if v.size >= k_med:
        pad_r = k_med // 2
        v_pad = np.pad(v, (pad_r, pad_r), mode="edge")
        v = np.array([float(np.median(v_pad[i:i + k_med])) for i in range(v.size)], dtype=np.float32)
        # Re-normalize peak to 1.0 after median smoothing
        vmax = float(v.max())
        if vmax > 1e-3:
            v = np.clip(v / vmax, 0.0, 1.0)

    auc = float(np.mean(v))
    w20 = float(np.mean(v >= 0.20))
    w80 = float(np.mean(v >= 0.80))
    w80_over_w20 = w80 / max(w20, 1e-3)

    # Isolate the lower neckline basin below vertical strap walls.
    # On spaghetti-strap camisoles, the curve drops sharply right inside the straps
    # to the chest-strap junction height `v_wall` before sloping to the V/U apex.
    edge_k = max(2, int(round(v.size * 0.12)))
    v_wall = min(float(np.percentile(v[:edge_k], 85)), float(np.percentile(v[-edge_k:], 85)))
    if v_wall >= 0.35 and v_wall < 0.88:
        cut_thresh = v_wall
    elif float(np.mean(v >= 0.45)) >= 0.72:
        cut_thresh = 0.48
    else:
        cut_thresh = 0.28
    lower_mask = v >= cut_thresh
    idx_nz = np.flatnonzero(lower_mask)
    if idx_nz.size >= 5:
        v_sub = v[int(idx_nz[0]):int(idx_nz[-1]) + 1]
        base = float(min(v_sub[0], v_sub[-1], cut_thresh))
        span = max(1e-3, float(v_sub.max()) - base)
        v_low = np.clip((v_sub - base) / span, 0.0, 1.0)
    else:
        v_low = v

    lower_auc = float(np.mean(v_low))
    lw20 = float(np.mean(v_low >= 0.20))
    lw80 = float(np.mean(v_low >= 0.80))
    lower_w80_over_w20 = lw80 / max(lw20, 1e-3)

    idx_max = int(np.argmax(v_low))
    xs = np.arange(v_low.size, dtype=np.float32)
    v_tri = np.zeros_like(v_low)
    u_coord = np.zeros_like(v_low)
    if idx_max > 0:
        v_tri[:idx_max + 1] = xs[:idx_max + 1] / float(idx_max)
        u_coord[:idx_max + 1] = (idx_max - xs[:idx_max + 1]) / float(idx_max)
    if idx_max < v_low.size - 1:
        denom = float(v_low.size - 1 - idx_max)
        v_tri[idx_max:] = (v_low.size - 1 - xs[idx_max:]) / denom
        u_coord[idx_max:] = (xs[idx_max:] - idx_max) / denom
    v_para = np.clip(1.0 - u_coord ** 2, 0.0, 1.0)

    lower_v_err = float(np.mean(np.abs(v_low - v_tri)))
    lower_u_err = float(np.mean(np.abs(v_low - v_para)))

    return {
        "depth_norm": round(depth_norm, 4),
        "width_norm": round(width_norm, 4),
        "auc": round(auc, 4),
        "lower_auc": round(lower_auc, 4),
        "w80_over_w20": round(w80_over_w20, 4),
        "lower_w80_over_w20": round(lower_w80_over_w20, 4),
        "lower_v_err": round(lower_v_err, 4),
        "lower_u_err": round(lower_u_err, 4),
    }


def _refine_product_collar_for_classification(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Conservatively remove sheer/lighter back-of-neck interior fabric for collar analysis.

    Never mutates the caller's mask. Only removes a connected interior patch
    that touches the top neckline boundary AND is closer to the background color
    (or substantially lighter/less saturated) than the chest fabric, avoiding
    false triggers on dark lace, collar embroidery, or chest prints.
    """
    b = garment_mask > 127
    ys, xs = np.where(b)
    if ys.size < 200 or garment_rgb.ndim != 3 or garment_rgb.shape[:2] != garment_mask.shape:
        return garment_mask.copy(), False

    h, w = garment_mask.shape
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh = max(1, y1 - y0 + 1)
    bw = max(1, x1 - x0 + 1)
    if bh < 48 or bw < 48:
        return garment_mask.copy(), False

    # Chest fabric reference in solid mid-chest [0.32..0.52]H x [0.36..0.64]W
    cx1, cx2 = int(x0 + bw * 0.36), int(x0 + bw * 0.64)
    cy1, cy2 = int(y0 + bh * 0.32), int(y0 + bh * 0.52)
    chest_b = b[max(0, cy1):min(h, cy2), max(0, cx1):min(w, cx2)]
    if int(chest_b.sum()) < 100:
        return garment_mask.copy(), False

    lab = cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    chest_lab = lab[max(0, cy1):min(h, cy2), max(0, cx1):min(w, cx2)][chest_b]
    ref_med = np.median(chest_lab, axis=0)
    chest_spread = float(np.percentile(np.linalg.norm(chest_lab - ref_med, axis=1), 75))

    # Background color reference from non-garment pixels around top border
    bg_b = ~b
    if int(bg_b.sum()) >= 100:
        bg_med = np.median(lab[bg_b], axis=0)
    else:
        bg_med = np.array([245.0, 128.0, 128.0], dtype=np.float32)

    # If the garment itself is already very close to background color (white shirt on white bg),
    # skip CIELAB inner cut to avoid shaving white fabric.
    if float(np.linalg.norm(ref_med - bg_med)) < 20.0:
        return garment_mask.copy(), False

    # Locate top collar peak span so we only inspect inside a genuinely open neckline.
    # Tight mock-neck / turtleneck stands (span < 22% of bbox width) must not be carved.
    crop = b[y0:y1 + 1, x0:x1 + 1]
    top_y = np.full(bw, bh, dtype=np.int32)
    for c in range(bw):
        nz = np.flatnonzero(crop[:, c])
        if nz.size > 0:
            top_y[c] = int(nz[0])

    l_lo, l_hi = max(0, int(bw * 0.10)), max(1, int(bw * 0.48))
    r_lo, r_hi = min(bw - 1, int(bw * 0.52)), min(bw, int(bw * 0.90))
    l_min = int(top_y[l_lo:l_hi].min())
    r_min = int(top_y[r_lo:r_hi].min())
    xl = int((np.flatnonzero(top_y[l_lo:l_hi] <= l_min + max(3, int(bh * 0.02))) + l_lo)[-1])
    xr = int((np.flatnonzero(top_y[r_lo:r_hi] <= r_min + max(3, int(bh * 0.02))) + r_lo)[0])
    if xr - xl < max(12, int(bw * 0.22)):
        return garment_mask.copy(), False

    # Check if there is a solid rim of chest fabric at the very top of the neck
    # (e.g. high/mock neck or embroidered closed collar) — in those cases there is no open front V!
    rx1 = x0 + xl
    rx2 = x0 + xr + 1
    ry1 = y0
    ry2 = min(h, int(y0 + bh * 0.34))
    roi_h, roi_w = ry2 - ry1, rx2 - rx1
    if roi_h < 10 or roi_w < 12:
        return garment_mask.copy(), False

    roi_lab = lab[ry1:ry2, rx1:rx2]
    roi_b = b[ry1:ry2, rx1:rx2]
    roi_gray = cv2.cvtColor(garment_rgb[ry1:ry2, rx1:rx2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    roi_lap = np.abs(cv2.Laplacian(roi_gray, cv2.CV_32F, ksize=3))
    dist_chest = np.linalg.norm(roi_lab - ref_med, axis=2)
    dist_bg = np.linalg.norm(roi_lab - bg_med, axis=2)

    # Inner back-of-neck fabric is typically lighter/closer to background than the outer chest fabric
    thresh = max(18.0, min(38.0, chest_spread * 1.55 + 10.0))
    brighter = (roi_lab[:, :, 0] - ref_med[0]) >= max(10.0, chest_spread * 0.55)
    closer_to_bg = dist_bg < dist_chest * 1.15
    cand = roi_b & (dist_chest >= thresh) & (brighter | closer_to_bg)

    cand_u8 = cv2.morphologyEx(
        cand.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    cand_b = (cand_u8 > 127) & roi_b

    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand_b.astype(np.uint8), connectivity=8)
    best_comp = None
    best_area = 0
    top_fg_y = np.where(roi_b.any(axis=0), roi_b.argmax(axis=0), roi_h)

    for lbl in range(1, n):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < max(30, int(roi_w * roi_h * 0.02)) or area > int(b.sum() * 0.12):
            continue
        comp = labels == lbl
        cols = np.flatnonzero(comp.any(axis=0))
        if cols.size < roi_w * 0.32:
            continue
        # Must sit right at the top neckline edge (allow <= 4 px collar binding rim)
        comp_top = np.where(comp.any(axis=0), comp.argmax(axis=0), roi_h)
        gap_from_top = comp_top[cols] - top_fg_y[cols]
        # Reject components buried below a thick solid collar band (median gap > 5 px)
        if float(np.median(gap_from_top)) > max(5.0, bh * 0.02):
            continue
        if int(np.sum(gap_from_top <= max(5, int(bh * 0.018)))) < cols.size * 0.45:
            continue
        # Must be centered inside neckline span
        c_mid = 0.5 * (cols[0] + cols[-1]) / float(roi_w)
        if not (0.28 <= c_mid <= 0.72):
            continue
        # Must be a compact interior opening patch (high bbox fill), NOT a thin C-shaped
        # white ribbed collar trim ring or stripe extending down the chest.
        c_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        c_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        bbox_fill = area / float(max(1, c_w * c_h))
        if bbox_fill < 0.44 or c_h > int(bh * 0.26):
            continue
        # Reject high-contrast dark lace panels (high luminance std + high Laplacian texture)
        comp_l_vals = roi_lab[:, :, 0][comp]
        comp_l = float(np.mean(comp_l_vals))
        comp_l_std = float(np.std(comp_l_vals))
        comp_lap = float(np.mean(roi_lap[comp]))
        if comp_l_std > 44.0 and comp_lap > 180.0:
            continue
        if comp_l < float(ref_med[0]) + 10.0 and float(np.mean(dist_bg[comp])) > float(np.mean(dist_chest[comp])):
            continue
        if area > best_area:
            best_area = area
            best_comp = comp

    if best_comp is None:
        return garment_mask.copy(), False

    out = garment_mask.copy()
    cols = np.flatnonzero(best_comp.any(axis=0))
    for c in cols:
        ys_c = np.flatnonzero(best_comp[:, c])
        if ys_c.size > 0:
            out[ry1:ry1 + int(ys_c.max()) + 1, rx1 + int(c)] = 0
    return out, True


def _analyze_low_contrast_neckline_edge(
    garment_rgb: np.ndarray,
    mask_bool: np.ndarray,
    top_y: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    xl: int,
    xr: int,
    torso_w: int,
    collar_bg_contrast: float,
    mask_neck_stats: Dict[str, float],
) -> Tuple[np.ndarray, Dict[str, float], bool, bool, Dict[str, Any]]:
    """Measure local neckline edge contrast and, for low-contrast open necklines
    on clean studio backgrounds (e.g. white-on-white camisoles where segmentation
    masks round off the V-apex or smear along straps), refine the neckline curve
    using direct RGB-vs-background separation.

    Returns:
      (curve_y, neck_stats, rgb_refined, unverified_low_contrast, diag_metrics)
    """
    mask_curve = top_y[xl:xr + 1]
    span = xr - xl
    h, w = mask_bool.shape
    diag: Dict[str, Any] = {
        "neck_edge_contrast_med": 100.0,
        "neck_edge_contrast_p25": 100.0,
        "neck_bg_mad": 0.0,
        "neck_rgb_curve_mae_norm": 0.0,
        "low_contrast_collar_rgb_refined": False,
    }

    if (
        garment_rgb.ndim != 3
        or garment_rgb.shape[:2] != mask_bool.shape
        or span < max(8, int(bw * 0.08))
        or int((~mask_bool).sum()) < 50
    ):
        return mask_curve, mask_neck_stats, False, False, diag

    # Measure local RGB contrast directly across the neckline edge (central 70% of span)
    c_start = xl + int(span * 0.15)
    c_end = xr - int(span * 0.15)
    edge_diffs: List[float] = []
    for c in range(c_start, c_end + 1):
        ay = y0 + int(top_y[c])
        ax = x0 + c
        if 8 <= ay < h - 8 and 0 <= ax < w:
            above = garment_rgb[ay - 7:ay - 2, ax].astype(np.float32).mean(axis=0)
            below = garment_rgb[ay + 2:ay + 8, ax].astype(np.float32).mean(axis=0)
            edge_diffs.append(float(np.linalg.norm(below - above)))

    if not edge_diffs:
        return mask_curve, mask_neck_stats, False, False, diag

    edge_med = float(np.median(edge_diffs))
    edge_p25 = float(np.percentile(edge_diffs, 25))
    diag["neck_edge_contrast_med"] = round(edge_med, 2)
    diag["neck_edge_contrast_p25"] = round(edge_p25, 2)

    # Background color uniformity check
    bg_pixels = garment_rgb[~mask_bool]
    bg_med = np.median(bg_pixels, axis=0).astype(np.float32)
    bg_mad = float(
        np.median(np.linalg.norm(bg_pixels.astype(np.float32) - bg_med[None, :], axis=1))
    )
    diag["neck_bg_mad"] = round(bg_mad, 3)

    # Only intervene when BOTH garment-vs-bg Lab contrast and local neckline edge contrast are low
    if not (collar_bg_contrast < 30.0 and edge_p25 < 15.0):
        return mask_curve, mask_neck_stats, False, False, diag

    # Attempt RGB-vs-background studio contour refinement for open necklines on clean studio bg
    mask_depth = float(mask_neck_stats.get("depth_norm", 0.0))
    max_search_rel = max(12, int(bh * 0.45))
    if bg_mad <= 2.5 and mask_depth >= 0.06:
        diff_bg = np.linalg.norm(
            garment_rgb.astype(np.float32) - bg_med[None, None, :], axis=2
        )
        thr = max(3.5, bg_mad * 4.0 + 2.5)
        fg_rgb = diff_bg >= thr
        fg_u8 = cv2.morphologyEx(
            fg_rgb.astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8),
        )
        fg_u8 = cv2.morphologyEx(
            fg_u8,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), np.uint8),
        )
        fg_clean = fg_u8 > 127

        rgb_curve = np.full(span + 1, max_search_rel, dtype=np.int32)
        detected_cols = 0
        for idx, c in enumerate(range(xl, xr + 1)):
            ax = x0 + c
            col_slice = fg_clean[y0:min(h, y0 + max_search_rel), ax]
            nz = np.flatnonzero(col_slice)
            if nz.size > 0:
                rgb_curve[idx] = int(nz[0])
                detected_cols += 1

        det_ratio = detected_cols / float(max(1, span + 1))
        y_peak_m = 0.5 * (float(top_y[xl]) + float(top_y[xr]))
        rgb_stats = _analyze_neckline_curve_shape(
            rgb_curve,
            y_peak=y_peak_m,
            ref_height=float(bh),
            ref_width=float(torso_w),
        )
        rgb_depth = float(rgb_stats["depth_norm"])
        curve_mae_norm = float(
            np.mean(np.abs(mask_curve.astype(np.float32) - rgb_curve.astype(np.float32)))
        ) / float(max(1, bh))
        diag["neck_rgb_curve_mae_norm"] = round(curve_mae_norm, 4)

        # Verify open-neckline agreement (prevents triggering when back-of-neck fabric sits at top)
        if (
            det_ratio >= 0.85
            and rgb_depth >= max(0.06, mask_depth * 0.70)
            and abs(rgb_depth - mask_depth) <= 0.05
            and curve_mae_norm <= 0.06
        ):
            diag["low_contrast_collar_rgb_refined"] = True
            return rgb_curve, rgb_stats, True, False, diag

    # Could not verify open neckline from RGB while local collar edge contrast is very low -> uncertain
    unverified_low_contrast = edge_p25 < 12.0
    return mask_curve, mask_neck_stats, False, unverified_low_contrast, diag


def _detect_tucked_sleeve_seam_score(garment_rgb: np.ndarray, crop: np.ndarray, x0: int, y0: int) -> float:
    """Estimate evidence of long sleeves hanging flush against the torso.

    Combines silhouette fullness/aspect with symmetric vertical inner-arm
    shadow/edge seams at x in [0.14..0.30] and [0.70..0.86] of bbox width.
    """
    bh, bw = crop.shape
    if bh < 64 or bw < 48:
        return 0.0

    aspect = bh / float(bw)
    fill = float(crop.sum()) / float(bh * bw)
    y20 = _sample_row_fg_ratio(crop, 0.20)
    y50 = _sample_row_fg_ratio(crop, 0.50)
    y85 = _sample_row_fg_ratio(crop, 0.85)

    # Tucked long-sleeve tops are wide rectangular silhouettes (sleeves add ~35-45% width all the way down)
    if aspect > 1.44 or fill < 0.72 or y50 < 0.80 or y85 < 0.76 or y20 < 0.74:
        return 0.0

    score = 0.35
    if aspect <= 1.36:
        score += 0.20
    if fill >= 0.78 and y50 >= 0.88 and y85 >= 0.84:
        score += 0.15

    # Check bottom cuff/hem slits (2+ runs near bottom)
    slit_rows = 0
    for f in np.linspace(0.72, 0.96, 10):
        yy = int(np.clip(round(f * (bh - 1)), 0, bh - 1))
        spans, _, _, _ = _row_runs(crop, yy)
        if len([s for s in spans if s[2] >= max(3, int(bw * 0.05))]) >= 2:
            slit_rows += 1
    if slit_rows >= 2:
        score += 0.20

    # Check symmetric vertical gradient seams inside garment RGB (sleeves touching torso)
    if garment_rgb.ndim == 3:
        sub = garment_rgb[y0:y0 + bh, x0:x0 + bw]
        gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        vert_edge = np.maximum(0.0, gx - 0.5 * gy)
        # Mask out outer garment silhouette boundary so only interior seams remain
        eroded = cv2.erode(
            crop.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            iterations=1,
        ) > 127
        vert_edge = vert_edge * eroded.astype(np.float32)
        y_lo, y_hi = int(bh * 0.32), int(bh * 0.88)
        left_band = vert_edge[y_lo:y_hi, int(bw * 0.13):int(bw * 0.32)]
        right_band = vert_edge[y_lo:y_hi, int(bw * 0.68):int(bw * 0.87)]
        mid_band = vert_edge[y_lo:y_hi, int(bw * 0.38):int(bw * 0.62)]
        if left_band.size > 0 and right_band.size > 0 and mid_band.size > 0:
            # Column-wise peak vertical seam response on left & right vs mid-chest baseline
            l_peak = float(np.max(left_band.mean(axis=0)))
            r_peak = float(np.max(right_band.mean(axis=0)))
            m_med = float(np.median(mid_band.mean(axis=0))) + 1.0
            seam_ratio = min(l_peak, r_peak) / m_med
            if seam_ratio >= 1.45 and min(l_peak, r_peak) >= 4.0:
                score += 0.20

    return float(min(1.0, score))


# =============================================================================
# 1. Product Garment Classifier
# =============================================================================
def classify_product_garment(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    soft_alpha: Optional[np.ndarray] = None,
    segmentation_info: Optional[SegmentationResult] = None,
) -> GarmentStructureProfile:
    """Classify a product garment image & mask into category, sleeve, collar,
    shoulder, and body structures with explicit per-axis confidences.
    """
    del soft_alpha, segmentation_info  # Reserved for future alpha-edge cues

    b = garment_mask > 127
    ys, xs = np.where(b)
    if ys.size < 100:
        return GarmentStructureProfile(
            source="product",
            category="unknown",
            garment_type="unknown",
            sleeve_type="unknown",
            collar_type="unknown",
            shoulder_structure="unknown",
            body_structure="unknown",
            category_confidence=0.0,
            sleeve_confidence=0.0,
            collar_confidence=0.0,
            shoulder_confidence=0.0,
            body_confidence=0.0,
            overall_confidence=0.0,
            occlusion_flags=["empty_product_mask"],
            metrics={},
        )

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh = max(1, y1 - y0 + 1)
    bw = max(1, x1 - x0 + 1)
    crop = b[y0:y1 + 1, x0:x1 + 1]
    area = int(crop.sum())
    fill = area / float(bh * bw)
    aspect = bh / float(bw)

    y05 = _sample_row_fg_ratio(crop, 0.05)
    y10 = _sample_row_fg_ratio(crop, 0.10)
    y20 = _sample_row_fg_ratio(crop, 0.20)
    y30 = _sample_row_fg_ratio(crop, 0.30)
    y50 = _sample_row_fg_ratio(crop, 0.50)
    y85 = _sample_row_fg_ratio(crop, 0.85)
    y92 = _sample_row_fg_ratio(crop, 0.92)
    hem_flare = y85 / max(y50, 1e-3)

    # Central torso x-band from lower-mid region [0.55..0.80]
    cx_mid = bw // 2
    torso_spans: List[Tuple[int, int]] = []
    for f in np.linspace(0.55, 0.80, 10):
        yy = int(np.clip(round(f * (bh - 1)), 0, bh - 1))
        spans, _, _, _ = _row_runs(crop, yy)
        c_spans = [s for s in spans if s[0] <= cx_mid <= s[1]]
        if c_spans:
            torso_spans.append((c_spans[0][0], c_spans[0][1]))
    if torso_spans:
        t_x0 = int(np.median([s[0] for s in torso_spans]))
        t_x1 = int(np.median([s[1] for s in torso_spans]))
    else:
        t_x0, t_x1 = int(bw * 0.25), int(bw * 0.75)
    torso_w = max(1, t_x1 - t_x0 + 1)

    # Count 3-run rows (left sleeve | torso | right sleeve) across y in [0.25..0.95]
    three_run_ys: List[float] = []
    for f in np.linspace(0.25, 0.95, 36):
        yy = int(np.clip(round(f * (bh - 1)), 0, bh - 1))
        spans, _, _, _ = _row_runs(crop, yy)
        sig = [s for s in spans if s[2] >= max(3, int(bw * 0.04))]
        if len(sig) >= 3:
            three_run_ys.append(float(f))
    three_run_count = len(three_run_ys)
    three_run_max_y = max(three_run_ys) if three_run_ys else 0.0

    # Bottom bifurcation check (strictly 2 substantial legs, NOT 3 sleeve+torso runs)
    bot_two_leg_rows = 0
    for f in np.linspace(0.55, 0.92, 12):
        yy = int(np.clip(round(f * (bh - 1)), 0, bh - 1))
        spans, _, _, _ = _row_runs(crop, yy)
        big = [s for s in spans if s[2] >= max(4, int(bw * 0.12))]
        if len(big) == 2 and (big[1][0] - big[0][1]) >= bw * 0.04:
            bot_two_leg_rows += 1

    # Top split / strap analysis on raw silhouette crop
    top_gap_depth = 0.0
    strap_rows = 0
    top_strap_widths: List[float] = []
    for f in np.linspace(0.02, 0.30, 29):
        yy = int(np.clip(round(f * (bh - 1)), 0, bh - 1))
        spans, _, _, _ = _row_runs(crop, yy)
        sig = [s for s in spans if s[2] >= max(2, int(bw * 0.012))]
        if len(sig) >= 2:
            gap = sig[-1][0] - sig[0][1]
            if gap >= bw * 0.08:
                top_gap_depth = max(top_gap_depth, float(f))
                strap_rows += 1
                if f <= 0.07:
                    top_strap_widths.append(0.5 * (sig[0][2] + sig[-1][2]) / float(bw))
    min_top_strap_w = float(np.median(top_strap_widths)) if top_strap_widths else 1.0

    # Raw neck dip at central band of torso
    cc0 = max(0, int(t_x0 + torso_w * 0.40))
    cc1 = min(bw, max(cc0 + 1, int(t_x0 + torso_w * 0.60)))
    cc_fg = np.where(crop[:, cc0:cc1])[0]
    raw_neck_dip = (int(cc_fg.min()) / float(bh)) if cc_fg.size > 0 else 0.0

    # Upper-body sleeve protrusion (max horizontal span in y in [0.15..0.48] vs torso_w)
    upper_max_span = 0
    for f in np.linspace(0.15, 0.48, 14):
        yy = int(np.clip(round(f * (bh - 1)), 0, bh - 1))
        _, lx, rx, fg = _row_runs(crop, yy)
        if fg > 0:
            upper_max_span = max(upper_max_span, rx - lx + 1)
    upper_protrusion = upper_max_span / float(torso_w)

    # Connected outer-sleeve downward reach (only components originating in y in [0.10..0.48])
    pad = max(2, int(round(torso_w * 0.07)))
    sleeve_reach_sides: List[float] = []
    for side_slice in (slice(0, max(1, t_x0 - pad)), slice(min(bw - 1, t_x1 + pad), bw)):
        side_crop = crop[:, side_slice]
        if side_crop.size == 0 or int(side_crop.sum()) < 25:
            sleeve_reach_sides.append(0.0)
            continue
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(
            side_crop.astype(np.uint8), connectivity=8
        )
        side_max_y = 0.0
        for lbl in range(1, n_cc):
            c_area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
            c_top = int(cc_stats[lbl, cv2.CC_STAT_TOP])
            c_h = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
            if c_area < max(20, int(area * 0.004)):
                continue
            # Must start in the upper arm/shoulder band, NOT a flared bottom hem
            if c_top / float(bh) <= 0.48:
                side_max_y = max(side_max_y, (c_top + c_h - 1) / float(bh))
        sleeve_reach_sides.append(side_max_y)
    sleeve_reach_y = float(max(sleeve_reach_sides)) if sleeve_reach_sides else 0.0

    occlusion_flags: List[str] = []

    # -------------------------------------------------------------------------
    # Step A: Category classification (bottom | dress | top)
    # -------------------------------------------------------------------------
    is_pants_or_shorts = (
        bot_two_leg_rows >= 5
        and three_run_count == 0
        and y05 >= 0.44
        and raw_neck_dip <= 0.06
        and strap_rows <= 4
    )
    is_skirt = (
        not is_pants_or_shorts
        and three_run_count == 0
        and raw_neck_dip <= 0.02
        and top_gap_depth <= 0.025
        and strap_rows == 0
        and (y10 / max(y05, 1e-3)) <= 1.24
        and (y20 / max(y05, 1e-3)) <= 1.48
        and (y85 / max(y20, 1e-3)) >= 1.40
        and hem_flare >= 1.15
    )
    waist_min_fg = min(y20, y30)
    is_dress = (
        not is_pants_or_shorts
        and not is_skirt
        and aspect >= 1.58
        and (y85 / max(waist_min_fg, 1e-3)) >= 1.65
        and hem_flare >= 1.22
    )

    if is_pants_or_shorts:
        is_long_pants = aspect >= 1.25
        gt = "pants" if is_long_pants else "shorts"
        body = "pants_full" if is_long_pants else "shorts"
        cat_conf = 0.92 if bot_two_leg_rows >= 8 else 0.78
        return GarmentStructureProfile(
            source="product",
            category="bottom",
            garment_type=gt,
            sleeve_type="none",
            collar_type="none",
            shoulder_structure="none",
            body_structure=body,
            category_confidence=round(cat_conf, 3),
            sleeve_confidence=1.0,
            collar_confidence=1.0,
            shoulder_confidence=1.0,
            body_confidence=round(cat_conf, 3),
            overall_confidence=round(cat_conf, 3),
            occlusion_flags=occlusion_flags,
            metrics={
                "aspect": round(aspect, 3),
                "fill": round(fill, 3),
                "bot_two_leg_rows": bot_two_leg_rows,
                "y05": round(y05, 3),
                "y85": round(y85, 3),
            },
        )

    if is_skirt:
        cat_conf = 0.90 if (y85 / max(y20, 1e-3)) >= 1.60 else 0.78
        return GarmentStructureProfile(
            source="product",
            category="bottom",
            garment_type="skirt",
            sleeve_type="none",
            collar_type="none",
            shoulder_structure="none",
            body_structure="skirt_flared",
            category_confidence=round(cat_conf, 3),
            sleeve_confidence=1.0,
            collar_confidence=1.0,
            shoulder_confidence=1.0,
            body_confidence=round(cat_conf, 3),
            overall_confidence=round(cat_conf, 3),
            occlusion_flags=occlusion_flags,
            metrics={
                "aspect": round(aspect, 3),
                "fill": round(fill, 3),
                "hem_flare": round(hem_flare, 3),
                "y05": round(y05, 3),
                "y20": round(y20, 3),
                "y85": round(y85, 3),
            },
        )

    category = "dress" if is_dress else "top"
    cat_conf = 0.90 if (not is_dress or (y85 / max(waist_min_fg, 1e-3)) >= 2.0) else 0.78

    # -------------------------------------------------------------------------
    # Step B: Sleeve classification (top & dress)
    # -------------------------------------------------------------------------
    tucked_score = 0.0 if is_dress else _detect_tucked_sleeve_seam_score(garment_rgb, crop, x0, y0)
    if three_run_count >= 12 or (three_run_count >= 7 and sleeve_reach_y >= 0.78):
        sleeve_type = "long_sleeve"
        sleeve_conf = 0.94
    elif three_run_count >= 6 and max(three_run_max_y, sleeve_reach_y) >= 0.58:
        sleeve_type = "three_quarter_sleeve"
        sleeve_conf = 0.88
    elif tucked_score >= 0.55 and upper_protrusion < 1.32:
        sleeve_type = "long_sleeve"
        sleeve_conf = round(float(np.clip(0.60 + 0.30 * tucked_score, 0.65, 0.86)), 3)
        occlusion_flags.append("tucked_sleeves_detected")
    elif upper_protrusion >= 1.44 and (min(sleeve_reach_sides) >= 0.18 or max(sleeve_reach_sides) >= 0.25):
        sleeve_type = "short_sleeve"
        margin = (upper_protrusion - 1.44) / 0.30
        sleeve_conf = round(float(np.clip(0.76 + 0.18 * margin, 0.72, 0.95)), 3)
    else:
        sleeve_type = "sleeveless"
        margin = (1.44 - upper_protrusion) / 0.32
        sleeve_conf = round(float(np.clip(0.76 + 0.18 * margin, 0.70, 0.95)), 3)

    # Map to canonical landmark_matching garment_type
    if category == "dress":
        garment_type = "long_dress" if aspect >= 1.85 else "short_dress"
    elif sleeve_type in ("long_sleeve", "three_quarter_sleeve"):
        garment_type = "long_sleeve"
    elif sleeve_type == "short_sleeve":
        garment_type = "short_sleeve"
    else:
        garment_type = "sleeveless"

    # -------------------------------------------------------------------------
    # Step C: Shoulder structure
    # -------------------------------------------------------------------------
    if sleeve_type in ("short_sleeve", "three_quarter_sleeve", "long_sleeve"):
        shoulder_structure = "regular_shoulder"
        shoulder_conf = round(min(0.95, sleeve_conf), 3)
    else:
        if y05 < 0.26 and min_top_strap_w < 0.115 and top_gap_depth >= 0.12:
            shoulder_structure = "spaghetti_strap"
            shoulder_conf = 0.93 if y05 < 0.14 else 0.83
        else:
            shoulder_structure = "wide_strap"
            shoulder_conf = 0.88 if y05 >= 0.32 else 0.76

    # -------------------------------------------------------------------------
    # Step D: Collar / Neckline classification (with conservative CIELAB inner-opening check)
    # -------------------------------------------------------------------------
    collar_mask, removed_inner = _refine_product_collar_for_classification(garment_rgb, garment_mask)
    if removed_inner:
        occlusion_flags.append("sheer_inner_collar_refined")

    c_crop = (collar_mask > 127)[y0:y1 + 1, x0:x1 + 1]
    top_y = np.full(bw, bh, dtype=np.int32)
    for c in range(bw):
        nz = np.flatnonzero(c_crop[:, c])
        if nz.size > 0:
            top_y[c] = int(nz[0])

    l_lo, l_hi = max(0, int(bw * 0.05)), max(1, int(bw * 0.48))
    r_lo, r_hi = min(bw - 1, int(bw * 0.52)), min(bw, int(bw * 0.95))
    l_min = int(top_y[l_lo:l_hi].min())
    r_min = int(top_y[r_lo:r_hi].min())
    xl = int((np.flatnonzero(top_y[l_lo:l_hi] <= l_min + max(3, int(bh * 0.015))) + l_lo)[-1])
    xr = int((np.flatnonzero(top_y[r_lo:r_hi] <= r_min + max(3, int(bh * 0.015))) + r_lo)[0])

    if xr - xl >= max(8, int(bw * 0.08)):
        active_neck_curve = top_y[xl:xr + 1]
        neck_stats = _analyze_neckline_curve_shape(
            active_neck_curve,
            y_peak=0.5 * (top_y[xl] + top_y[xr]),
            ref_height=float(bh),
            ref_width=float(torso_w),
        )
    else:
        active_neck_curve = np.array([], dtype=np.int32)
        neck_stats = _analyze_neckline_curve_shape(active_neck_curve, 0.0, float(bh), float(torso_w))

    # Estimate garment-vs-background Lab contrast (white-on-white reduces collar edge certainty)
    collar_bg_contrast = 100.0
    if garment_rgb.ndim == 3 and garment_rgb.shape[:2] == garment_mask.shape and int((~b).sum()) >= 50:
        lab_p = cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        cx1_c, cx2_c = int(x0 + bw * 0.36), int(x0 + bw * 0.64)
        cy1_c, cy2_c = int(y0 + bh * 0.32), int(y0 + bh * 0.52)
        chest_c = b[max(0, cy1_c):min(garment_mask.shape[0], cy2_c), max(0, cx1_c):min(garment_mask.shape[1], cx2_c)]
        if int(chest_c.sum()) >= 50:
            chest_med = np.median(
                lab_p[max(0, cy1_c):min(garment_mask.shape[0], cy2_c), max(0, cx1_c):min(garment_mask.shape[1], cx2_c)][chest_c],
                axis=0,
            )
            bg_med_p = np.median(lab_p[~b], axis=0)
            collar_bg_contrast = float(np.linalg.norm(chest_med - bg_med_p))
            if collar_bg_contrast < 30.0:
                occlusion_flags.append("low_contrast_collar_edge")

    # Local neckline edge contrast check + studio RGB-vs-bg refinement for low-contrast open necklines
    (
        active_neck_curve,
        neck_stats,
        low_contrast_rgb_refined,
        unverified_low_contrast_collar,
        neck_edge_diag,
    ) = _analyze_low_contrast_neckline_edge(
        garment_rgb=garment_rgb,
        mask_bool=b,
        top_y=top_y,
        x0=x0,
        y0=y0,
        bw=bw,
        bh=bh,
        xl=xl,
        xr=xr,
        torso_w=torso_w,
        collar_bg_contrast=collar_bg_contrast,
        mask_neck_stats=neck_stats,
    )
    if low_contrast_rgb_refined:
        occlusion_flags.append("low_contrast_collar_rgb_refined")
    if unverified_low_contrast_collar:
        occlusion_flags.append("uncertain_low_contrast_collar")

    if active_neck_curve.size > 0:
        apex_rel_i = int(np.argmax(active_neck_curve))
        neck_apex_xy = [int(x0 + xl + apex_rel_i), int(y0 + int(active_neck_curve[apex_rel_i]))]
    else:
        neck_apex_xy = None

    ndepth = neck_stats["depth_norm"]
    nwidth = neck_stats["width_norm"]
    l_w80_20 = neck_stats["lower_w80_over_w20"]
    l_v_err = neck_stats["lower_v_err"]
    l_u_err = neck_stats["lower_u_err"]
    l_auc = neck_stats["lower_auc"]

    is_prod_v_sharp = (
        l_v_err <= 0.165
        and 0.22 <= l_w80_20 <= 0.465
        and (ndepth >= 0.16 or l_v_err <= l_u_err + 0.035)
    )
    is_prod_v_better = l_v_err < l_u_err * 0.95 and l_auc < 0.62 and l_w80_20 >= 0.22

    is_raised_mock_stand = (
        nwidth < 0.30
        and ndepth < 0.085
        and y05 < 0.30
        and (y10 / max(y05, 1e-3)) >= 2.0
    )

    if ndepth < 0.055 or is_raised_mock_stand:
        # True button-down shirt collar has narrow top stand stepping abruptly to square sleeveless/shirt shoulders
        if ndepth < 0.055 and sleeve_type == "sleeveless" and y05 < 0.52 and (y10 / max(y05, 1e-3)) >= 1.80:
            collar_type = "shirt_collar"
            collar_conf = 0.84
        else:
            collar_type = "high_neck"
            if is_raised_mock_stand and ndepth >= 0.055:
                collar_conf = 0.76
            else:
                # Margin-calibrated confidence: drops near the 0.055 round_neck boundary
                collar_conf = round(float(np.clip(0.88 - max(0.0, (ndepth - 0.032) / 0.023) * 0.24, 0.62, 0.90)), 3)
                if ndepth >= 0.044:
                    occlusion_flags.append("borderline_collar_high_round")
    elif ndepth >= 0.086 and (is_prod_v_sharp or is_prod_v_better):
        collar_type = "v_neck"
        margin = max(0.0, (0.18 - l_v_err) * 1.4) + max(0.0, (0.48 - l_w80_20) * 0.8)
        collar_conf = round(float(np.clip(0.76 + margin, 0.74, 0.94)), 3)
    elif ndepth >= 0.15 or (ndepth >= 0.132 and nwidth >= 0.52):
        collar_type = "scoop_neck"
        collar_conf = 0.84 if ndepth >= 0.16 else 0.78
    else:
        collar_type = "round_neck"
        if ndepth < 0.065:
            occlusion_flags.append("borderline_collar_high_round")
            collar_conf = round(float(np.clip(0.64 + (ndepth - 0.055) / 0.010 * 0.14, 0.62, 0.78)), 3)
        else:
            collar_conf = 0.88 if l_u_err < l_v_err else 0.78

    if unverified_low_contrast_collar:
        collar_conf = round(
            min(max(0.45, collar_conf - 0.25), MIN_COLLAR_CONFIDENCE - 0.04),
            3,
        )
    elif collar_bg_contrast < 30.0:
        collar_conf = round(max(0.55, collar_conf - 0.08), 3)

    # -------------------------------------------------------------------------
    # Step E: Body / Torso structure
    # -------------------------------------------------------------------------
    # Measure torso height and bottom narrowing strictly inside the torso's own
    # vertical extent (so long sleeves hanging past the hem never trigger bodysuit!).
    torso_crop = crop[:, t_x0:t_x1 + 1]
    t_row_ratios = torso_crop.mean(axis=1)
    t_valid_rows = np.flatnonzero(t_row_ratios >= 0.15)
    t_bh = (int(t_valid_rows[-1]) - int(t_valid_rows[0]) + 1) if t_valid_rows.size >= 10 else bh
    t_crop_v = torso_crop[int(t_valid_rows[0]):int(t_valid_rows[-1]) + 1, :] if t_valid_rows.size >= 10 else torso_crop
    torso_aspect = t_bh / float(torso_w)
    t_y50 = _sample_row_fg_ratio(t_crop_v, 0.50)
    t_y85 = _sample_row_fg_ratio(t_crop_v, 0.85)
    t_y94 = _sample_row_fg_ratio(t_crop_v, 0.94)

    if category == "dress":
        body_structure = "dress_flared" if hem_flare >= 1.25 else "dress_fitted"
        body_conf = 0.88
    elif (t_y85 / max(t_y50, 1e-3)) < 0.62 and (t_y94 / max(t_y50, 1e-3)) < 0.42:
        body_structure = "bodysuit"
        body_conf = 0.90
    elif torso_aspect >= 2.25:
        body_structure = "long_torso"
        body_conf = 0.84
    elif torso_aspect < 1.15:
        body_structure = "cropped_torso"
        body_conf = 0.80
    else:
        body_structure = "standard_torso"
        body_conf = 0.90

    overall_conf = round(
        float(
            0.30 * cat_conf
            + 0.28 * sleeve_conf
            + 0.22 * shoulder_conf
            + 0.12 * collar_conf
            + 0.08 * body_conf
        ),
        3,
    )

    return GarmentStructureProfile(
        source="product",
        category=category,
        garment_type=garment_type,
        sleeve_type=sleeve_type,
        collar_type=collar_type,
        shoulder_structure=shoulder_structure,
        body_structure=body_structure,
        category_confidence=round(cat_conf, 3),
        sleeve_confidence=round(sleeve_conf, 3),
        collar_confidence=round(collar_conf, 3),
        shoulder_confidence=round(shoulder_conf, 3),
        body_confidence=round(body_conf, 3),
        overall_confidence=overall_conf,
        occlusion_flags=occlusion_flags,
        metrics={
            "aspect": round(aspect, 3),
            "fill": round(fill, 3),
            "torso_aspect": round(torso_aspect, 3),
            "upper_protrusion": round(upper_protrusion, 3),
            "three_run_count": three_run_count,
            "three_run_max_y": round(three_run_max_y, 3),
            "sleeve_reach_y": round(sleeve_reach_y, 3),
            "tucked_sleeve_score": round(tucked_score, 3),
            "top_gap_depth": round(top_gap_depth, 3),
            "min_top_strap_w": round(min_top_strap_w, 3),
            "y05": round(y05, 3),
            "y10": round(y10, 3),
            "y85": round(y85, 3),
            "hem_flare": round(hem_flare, 3),
            "neck_depth": neck_stats["depth_norm"],
            "neck_width": neck_stats["width_norm"],
            "neck_lower_w80_20": neck_stats["lower_w80_over_w20"],
            "neck_lower_v_err": neck_stats["lower_v_err"],
            "neck_lower_u_err": neck_stats["lower_u_err"],
            "collar_bg_contrast": round(collar_bg_contrast, 2),
            "neck_edge_contrast_med": neck_edge_diag["neck_edge_contrast_med"],
            "neck_edge_contrast_p25": neck_edge_diag["neck_edge_contrast_p25"],
            "neck_bg_mad": neck_edge_diag["neck_bg_mad"],
            "neck_rgb_curve_mae_norm": neck_edge_diag["neck_rgb_curve_mae_norm"],
            "low_contrast_collar_rgb_refined": low_contrast_rgb_refined,
            "neck_apex_xy": neck_apex_xy,
            "inner_collar_refined": removed_inner,
        },
    )


# =============================================================================
# 2. Person Worn-Garment Classifier (Human Parsing + MediaPipe Pose)
# =============================================================================
def _sample_patch_fraction(mask_b: np.ndarray, cx: float, cy: float, radius: int) -> float:
    h, w = mask_b.shape
    ix, iy = int(round(cx)), int(round(cy))
    if not (0 <= ix < w and 0 <= iy < h):
        return 0.0
    y0, y1 = max(0, iy - radius), min(h, iy + radius + 1)
    x0, x1 = max(0, ix - radius), min(w, ix + radius + 1)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(mask_b[y0:y1, x0:x1].mean())


def classify_worn_garment(
    person_rgb: np.ndarray,
    pose: PoseResult,
    parsing: Optional[HumanParsingResult],
    focus_category: Optional[str] = None,
) -> GarmentStructureProfile:
    """Classify the garment currently worn by the person using FASHN Human
    Parsing and MediaPipe Pose.

    When `focus_category` is provided (`"top"`, `"bottom"`, `"dress"`), selects
    the matching anatomical zone on a multi-piece outfit (e.g. `top + pants`)
    so same-category compatibility compares top-to-top or bottom-to-bottom.
    """
    del person_rgb  # Parsing & pose provide semantic/geometric signals cleanly
    flags: List[str] = []

    if parsing is None or not parsing.available:
        flags.append("parsing_unavailable")
    if not pose.detected:
        flags.append("pose_not_detected")

    if flags:
        return GarmentStructureProfile(
            source="person_worn",
            category="unknown",
            garment_type="unknown",
            sleeve_type="unknown",
            collar_type="unknown",
            shoulder_structure="unknown",
            body_structure="unknown",
            category_confidence=0.0,
            sleeve_confidence=0.0,
            collar_confidence=0.0,
            shoulder_confidence=0.0,
            body_confidence=0.0,
            overall_confidence=0.0,
            occlusion_flags=flags,
            metrics={},
        )

    assert parsing is not None
    h, w = parsing.orig_shape
    torso = pose.get_image_ordered_torso()
    sl = np.array(torso["shoulder_left"], dtype=np.float32)
    sr = np.array(torso["shoulder_right"], dtype=np.float32)
    el = np.array(torso["elbow_left"], dtype=np.float32)
    er = np.array(torso["elbow_right"], dtype=np.float32)
    wl = np.array(torso["wrist_left"], dtype=np.float32)
    wr = np.array(torso["wrist_right"], dtype=np.float32)
    hl = np.array(torso["hip_left"], dtype=np.float32)
    hr = np.array(torso["hip_right"], dtype=np.float32)

    sh_w = max(12.0, float(np.linalg.norm(sr - sl)))
    mid_s = 0.5 * (sl + sr)
    mid_h = 0.5 * (hl + hr)
    torso_h = max(20.0, float(mid_h[1] - mid_s[1]))

    top_m = parsing.get_mask("top") > 127
    dress_m = parsing.get_mask("dress") > 127
    skirt_m = parsing.get_mask("skirt") > 127
    pants_m = parsing.get_mask("pants") > 127
    arms_m = parsing.get_mask("arms") > 127
    legs_m = parsing.get_mask("legs") > 127
    torso_skin_m = parsing.get_mask("torso") > 127
    hair_m = parsing.get_mask("hair") > 127

    top_area = int(top_m.sum())
    dress_area = int(dress_m.sum())
    skirt_area = int(skirt_m.sum())
    pants_area = int(pants_m.sum())
    arms_area = int(arms_m.sum())
    legs_area = int(legs_m.sum())

    min_garment_px = max(250, int(h * w * 0.004))
    # FASHN sometimes splits long tunics into top + dress (e.g. viton_00010).
    # Treat as a true standalone dress only when dress clearly dominates top and
    # there is no major pants/skirt lower piece underneath.
    has_true_dress = (
        dress_area >= min_garment_px
        and dress_area > top_area * 1.45
        and pants_area < dress_area * 0.25
        and skirt_area < dress_area * 0.25
    )
    has_top = (top_area >= min_garment_px) or (dress_area >= min_garment_px and not has_true_dress)
    has_pants = pants_area >= min_garment_px
    has_skirt = skirt_area >= min_garment_px

    # -------------------------------------------------------------------------
    # Select worn category (focus-aware for multi-piece outfits)
    # -------------------------------------------------------------------------
    focus = (focus_category or "").lower().strip()
    if focus == "bottom":
        if has_pants or has_skirt:
            if pants_area >= skirt_area:
                # Distinguish pants vs shorts by lower-leg skin vs pants extent
                p_ys = np.where(pants_m)[0]
                p_h = (int(p_ys.max()) - int(p_ys.min()) + 1) if p_ys.size else 0
                is_shorts = legs_area > pants_area * 0.55 and p_h < torso_h * 1.15
                gt = "shorts" if is_shorts else "pants"
                body = "shorts" if is_shorts else "pants_full"
                conf = 0.90 if pants_area > skirt_area * 2.0 else 0.75
            else:
                gt = "skirt"
                body = "skirt_flared"
                conf = 0.90 if skirt_area > pants_area * 2.0 else 0.75
            return GarmentStructureProfile(
                source="person_worn",
                category="bottom",
                garment_type=gt,
                sleeve_type="none",
                collar_type="none",
                shoulder_structure="none",
                body_structure=body,
                category_confidence=round(conf, 3),
                sleeve_confidence=1.0,
                collar_confidence=1.0,
                shoulder_confidence=1.0,
                body_confidence=round(conf, 3),
                overall_confidence=round(conf, 3),
                occlusion_flags=flags,
                metrics={
                    "top_area": top_area,
                    "dress_area": dress_area,
                    "pants_area": pants_area,
                    "skirt_area": skirt_area,
                    "legs_area": legs_area,
                },
            )
        if has_true_dress:
            category = "dress"
        else:
            flags.append("no_lower_garment_detected")
            return GarmentStructureProfile(
                source="person_worn",
                category="unknown",
                garment_type="unknown",
                sleeve_type="none",
                collar_type="none",
                shoulder_structure="none",
                body_structure="unknown",
                category_confidence=0.25,
                sleeve_confidence=1.0,
                collar_confidence=1.0,
                shoulder_confidence=1.0,
                body_confidence=0.25,
                overall_confidence=0.25,
                occlusion_flags=flags,
                metrics={"pants_area": pants_area, "skirt_area": skirt_area, "dress_area": dress_area},
            )
    else:
        if has_true_dress:
            category = "dress"
        elif has_top:
            category = "top"
        elif has_pants or has_skirt:
            category = "bottom"
            gt = "pants" if pants_area >= skirt_area else "skirt"
            body = "pants_full" if gt == "pants" else "skirt_flared"
            return GarmentStructureProfile(
                source="person_worn",
                category="bottom",
                garment_type=gt,
                sleeve_type="none",
                collar_type="none",
                shoulder_structure="none",
                body_structure=body,
                category_confidence=0.85,
                sleeve_confidence=1.0,
                collar_confidence=1.0,
                shoulder_confidence=1.0,
                body_confidence=0.85,
                overall_confidence=0.85,
                occlusion_flags=flags,
                metrics={"top_area": top_area, "pants_area": pants_area, "skirt_area": skirt_area},
            )
        else:
            flags.append("no_upper_garment_detected")
            return GarmentStructureProfile(
                source="person_worn",
                category="unknown",
                garment_type="unknown",
                sleeve_type="unknown",
                collar_type="unknown",
                shoulder_structure="unknown",
                body_structure="unknown",
                category_confidence=0.2,
                sleeve_confidence=0.2,
                collar_confidence=0.2,
                shoulder_confidence=0.2,
                body_confidence=0.2,
                overall_confidence=0.2,
                occlusion_flags=flags,
                metrics={"top_area": top_area, "dress_area": dress_area},
            )

    upper_m = dress_m if category == "dress" else (top_m | dress_m)
    upper_area = max(1, int(upper_m.sum()))
    cat_conf = 0.94 if (category == "top" and dress_area < top_area * 0.4) else 0.84
    if category == "top" and dress_area >= top_area * 0.4:
        flags.append("tunic_split_top_dress")

    # -------------------------------------------------------------------------
    # Step B: Person Sleeve Classification (Arm-segment + Deltoid skin + Hair-aware)
    # -------------------------------------------------------------------------
    # Map image-left / image-right back to MediaPipe anatomical visibility keys
    raw_ls = pose.landmarks["left_shoulder"]
    raw_rs = pose.landmarks["right_shoulder"]
    swapped = raw_rs[0] <= raw_ls[0]
    vis_l_el = pose.visibility.get("right_elbow" if swapped else "left_elbow", 0.0)
    vis_r_el = pose.visibility.get("left_elbow" if swapped else "right_elbow", 0.0)
    vis_l_wr = pose.visibility.get("right_wrist" if swapped else "left_wrist", 0.0)
    vis_r_wr = pose.visibility.get("left_wrist" if swapped else "right_wrist", 0.0)

    r_probe = max(4, int(round(sh_w * 0.055)))

    def _probe_arm(
        sh: np.ndarray,
        el_pt: np.ndarray,
        wr_pt: np.ndarray,
        v_el: float,
        v_wr: float,
        outward_sign: float,
    ) -> Dict[str, float]:
        # Check whether elbow lies tucked inside torso x-band (arm overlapping torso)
        torso_half = 0.5 * sh_w
        el_dist_from_mid = abs(float(el_pt[0] - mid_s[0]))
        wr_dist_from_mid = abs(float(wr_pt[0] - mid_s[0]))
        arm_overlaps_torso = (el_dist_from_mid < torso_half * 0.88) or (
            wr_dist_from_mid < torso_half * 0.80 and wr_pt[1] < mid_h[1] + torso_h * 0.15
        )

        # Outward offset perpendicular/horizontal away from torso midline so we sample the arm, not the chest
        out_vec = np.array([outward_sign * sh_w * 0.05, 0.0], dtype=np.float32)

        u_top, u_skin, u_hair = [], [], []
        for a in np.linspace(0.08, 0.96, 18):
            pt = sh * (1.0 - a) + el_pt * a + out_vec
            u_top.append(_sample_patch_fraction(upper_m, pt[0], pt[1], r_probe))
            u_skin.append(_sample_patch_fraction(arms_m, pt[0], pt[1], r_probe))
            u_hair.append(_sample_patch_fraction(hair_m, pt[0], pt[1], r_probe))

        f_top, f_skin = [], []
        for a in np.linspace(0.10, 0.95, 16):
            pt = el_pt * (1.0 - a) + wr_pt * a + out_vec * 0.5
            f_top.append(_sample_patch_fraction(upper_m, pt[0], pt[1], r_probe))
            f_skin.append(_sample_patch_fraction(arms_m, pt[0], pt[1], r_probe))

        # Outer shoulder cap coverage (discounting hair occlusion)
        sh_top = _sample_patch_fraction(upper_m, sh[0], sh[1], r_probe)
        sh_skin = _sample_patch_fraction(arms_m | torso_skin_m, sh[0], sh[1], r_probe)
        sh_hair = _sample_patch_fraction(hair_m, sh[0], sh[1], r_probe)

        # Upper-deltoid bare skin (first 30% below shoulder)
        deltoid_skin = float(np.mean(u_skin[:5]))
        deltoid_top = float(np.mean(u_top[:5]))

        # Furthest reach along arm where upper_m > bare_skin
        reach = 0.0
        for idx, (tc, sc) in enumerate(zip(u_top, u_skin)):
            if tc >= 0.25 and tc >= sc:
                reach = (idx + 1) / float(len(u_top))
            elif sc >= 0.35 and tc < 0.15:
                break
        if reach >= 0.80 and v_wr >= 0.35:
            for idx, (tc, sc) in enumerate(zip(f_top, f_skin)):
                if tc >= 0.25 and tc >= sc:
                    reach = 1.0 + (idx + 1) / float(len(f_top))
                elif sc >= 0.35 and tc < 0.15:
                    break

        return {
            "v_el": float(v_el),
            "v_wr": float(v_wr),
            "overlaps_torso": 1.0 if arm_overlaps_torso else 0.0,
            "sh_top": sh_top,
            "sh_skin": sh_skin,
            "sh_hair": sh_hair,
            "deltoid_skin": deltoid_skin,
            "deltoid_top": deltoid_top,
            "u_top": float(np.mean(u_top)),
            "u_skin": float(np.mean(u_skin)),
            "f_top": float(np.mean(f_top)) if v_wr >= 0.35 else -1.0,
            "f_skin": float(np.mean(f_skin)) if v_wr >= 0.35 else -1.0,
            "reach": float(reach),
        }

    arm_l = _probe_arm(sl, el, wl, vis_l_el, vis_l_wr, outward_sign=-1.0)
    arm_r = _probe_arm(sr, er, wr, vis_r_el, vis_r_wr, outward_sign=1.0)

    if arm_l["overlaps_torso"] > 0.5 or arm_r["overlaps_torso"] > 0.5:
        flags.append("pose_arm_overlap_torso")
    if arm_l["sh_hair"] > 0.40 or arm_r["sh_hair"] > 0.40:
        flags.append("hair_occludes_shoulder")
    if min(vis_l_el, vis_r_el) < 0.40:
        flags.append("low_elbow_visibility")
    if max(vis_l_wr, vis_r_wr) < 0.30:
        flags.append("low_wrist_visibility")

    # Select reliable arms (prefer non-overlapping, non-hair-occluded, high-visibility arms)
    arms_list = [arm_l, arm_r]
    clear_arms = [a for a in arms_list if a["overlaps_torso"] < 0.5 and a["v_el"] >= 0.40]
    if not clear_arms:
        clear_arms = [a for a in arms_list if a["v_el"] >= 0.35] or arms_list

    # For outer shoulder cap check, discount hair-occluded shoulder if the other is clear
    unoccluded_sh = [a for a in arms_list if a["sh_hair"] < 0.35] or arms_list
    sh_top_eff = float(np.mean([a["sh_top"] for a in unoccluded_sh]))
    sh_skin_eff = float(np.mean([a["sh_skin"] for a in unoccluded_sh]))
    deltoid_skin_max = float(max(a["deltoid_skin"] for a in clear_arms))
    deltoid_top_min = float(min(a["deltoid_top"] for a in clear_arms))

    # Effective reach: use minimum reach among clear arms if one side is bare deltoid,
    # otherwise average of clear arms.
    clear_reaches = [a["reach"] for a in clear_arms]
    eff_reach = float(min(clear_reaches)) if deltoid_skin_max >= 0.30 else float(np.mean(clear_reaches))

    valid_f_tops = [a["f_top"] for a in clear_arms if a["f_top"] >= 0.0]
    eff_f_top = float(np.mean(valid_f_tops)) if valid_f_tops else -1.0
    arms_to_top_ratio = arms_area / float(upper_area)

    # Sleeve decision rules
    if arms_to_top_ratio < 0.045 or (eff_f_top >= 0.58 and arms_to_top_ratio < 0.10):
        sleeve_type = "long_sleeve"
        sleeve_conf = 0.94 if arms_to_top_ratio < 0.045 else 0.88
    elif eff_reach >= 1.15 and eff_f_top >= 0.20 and arms_to_top_ratio < 0.18:
        sleeve_type = "three_quarter_sleeve"
        sleeve_conf = 0.88
    elif (
        (sh_top_eff < 0.38 or deltoid_skin_max >= 0.32)
        and (deltoid_skin_max >= 0.22 or sh_skin_eff >= 0.25)
        and (eff_reach <= 0.30 or arms_to_top_ratio >= 0.30)
        and deltoid_top_min < 0.45
    ):
        sleeve_type = "sleeveless"
        sleeve_conf = 0.92 if (sh_top_eff < 0.25 and deltoid_skin_max >= 0.35) else 0.82
    elif sh_top_eff >= 0.42 or (deltoid_top_min >= 0.45 and arms_to_top_ratio >= 0.05):
        # Differentiate short sleeve vs 3/4 when wrists are low visibility (e.g. 00017_00)
        if eff_f_top < 0.0 and arms_to_top_ratio >= 0.05:
            sleeve_type = "short_sleeve"
            sleeve_conf = 0.72
        elif eff_reach >= 1.15 and eff_f_top >= 0.22:
            sleeve_type = "three_quarter_sleeve"
            sleeve_conf = 0.80
        else:
            sleeve_type = "short_sleeve"
            sleeve_conf = 0.90 if (0.30 <= eff_reach <= 0.95 and (eff_f_top <= 0.12 or eff_f_top < 0)) else 0.78
    else:
        sleeve_type = "sleeveless" if arms_to_top_ratio >= 0.32 else "short_sleeve"
        sleeve_conf = 0.52
        flags.append("ambiguous_sleeve_coverage")

    # Penalize confidence slightly if BOTH shoulders occluded by hair or BOTH arms overlap torso
    if arm_l["sh_hair"] > 0.45 and arm_r["sh_hair"] > 0.45:
        sleeve_conf = min(sleeve_conf, 0.52)
    if arm_l["overlaps_torso"] > 0.5 and arm_r["overlaps_torso"] > 0.5:
        sleeve_conf = min(sleeve_conf, 0.55)

    # Map to garment_type
    if category == "dress":
        d_ys = np.where(upper_m)[0]
        d_bot = int(d_ys.max()) if d_ys.size else int(mid_h[1])
        knee = torso.get("knee_left") or torso.get("knee_right")
        garment_type = "long_dress" if (knee is not None and d_bot > knee[1]) else "dress"
    elif sleeve_type in ("long_sleeve", "three_quarter_sleeve"):
        garment_type = "long_sleeve"
    elif sleeve_type == "short_sleeve":
        garment_type = "short_sleeve"
    else:
        garment_type = "sleeveless"

    # -------------------------------------------------------------------------
    # Step C: Person Shoulder Structure
    # -------------------------------------------------------------------------
    sy_lo = int(max(0, min(sl[1], sr[1]) - sh_w * 0.08))
    sy_hi = int(min(h, max(sl[1], sr[1]) + sh_w * 0.08))
    sx0 = int(max(0, min(sl[0], sr[0])))
    sx1 = int(min(w, max(sl[0], sr[0])))
    if sy_hi > sy_lo and sx1 > sx0:
        band_top = upper_m[sy_lo:sy_hi, sx0:sx1]
        band_hair = hair_m[sy_lo:sy_hi, sx0:sx1]
        valid_band = ~band_hair
        sh_cov_ratio = float(band_top[valid_band].mean()) if int(valid_band.sum()) > 20 else float(band_top.mean())
    else:
        sh_cov_ratio = 0.0

    # Measure individual horizontal strap widths on sleeveless tops in upper shoulder zone
    strap_widths: List[float] = []
    if sleeve_type == "sleeveless":
        for dy_frac in np.linspace(-0.04, 0.12, 9):
            yy = int(np.clip(round(mid_s[1] + dy_frac * torso_h), 0, h - 1))
            row_band = upper_m[yy, sx0:sx1]
            if row_band.size == 0:
                continue
            spans, _, _, _ = _row_runs(row_band[None, :], 0)
            sig = [s for s in spans if s[2] >= 2]
            if len(sig) == 2:
                strap_widths.append(0.5 * (sig[0][2] + sig[1][2]) / float(max(1, sx1 - sx0)))
    med_person_strap_w = float(np.median(strap_widths)) if strap_widths else 1.0

    if sleeve_type in ("short_sleeve", "three_quarter_sleeve", "long_sleeve"):
        shoulder_structure = "regular_shoulder"
        shoulder_conf = round(min(0.95, sleeve_conf), 3)
    else:
        if sh_cov_ratio < 0.25 or (med_person_strap_w < 0.11 and sh_cov_ratio < 0.30):
            shoulder_structure = "spaghetti_strap"
            shoulder_conf = 0.90 if sh_cov_ratio < 0.20 else 0.80
        else:
            shoulder_structure = "wide_strap"
            shoulder_conf = 0.88 if sh_cov_ratio >= 0.40 else 0.76

    # -------------------------------------------------------------------------
    # Step D: Person Collar / Neckline Structure (slope-detrended & hair-clean)
    # -------------------------------------------------------------------------
    face_m = parsing.get_mask("face") > 127
    ncx0 = int(max(0, mid_s[0] - sh_w * 0.38))
    ncx1 = int(min(w, mid_s[0] + sh_w * 0.38))
    ncy0 = int(max(0, mid_s[1] - torso_h * 0.32))
    ncy1 = int(min(h, mid_s[1] + torso_h * 0.55))

    collar_drop_norm = 0.0
    chest_skin_below_sh = 0.0
    skin_above_norm = 0.0
    skin_span_norm = 0.0
    rel_chin_sh = 0.0
    hair_occl_frac = 0.0
    valid_skin_cols_count = 0
    p_neck_stats: Dict[str, float] = {
        "depth_norm": 0.0,
        "width_norm": 0.0,
        "auc": 0.0,
        "lower_auc": 0.0,
        "w80_over_w20": 1.0,
        "lower_w80_over_w20": 1.0,
        "lower_v_err": 0.0,
        "lower_u_err": 0.0,
    }

    # Estimate chin vertical position from center 60% of face mask (robust to head tilt)
    face_ys, face_xs = np.where(face_m)
    if face_ys.size > 20:
        fx_mid = float(np.median(face_xs))
        fx_span = max(8.0, float(np.percentile(face_xs, 85) - np.percentile(face_xs, 15)))
        center_face = np.abs(face_xs - fx_mid) <= fx_span * 0.30
        chin_y = float(np.percentile(face_ys[center_face], 98)) if np.any(center_face) else float(np.percentile(face_ys, 98))
    else:
        chin_y = float(mid_s[1] - torso_h * 0.25)

    if ncy1 > ncy0 + 8 and ncx1 > ncx0 + 12:
        roi_top = upper_m[ncy0:ncy1, ncx0:ncx1]
        roi_skin = torso_skin_m[ncy0:ncy1, ncx0:ncx1]
        roi_hair = hair_m[ncy0:ncy1, ncx0:ncx1]
        roi_h, roi_w = roi_top.shape

        # Shoulder line y_sh(x) across neck ROI to remove shoulder-tilt bias
        dx_sh = max(1.0, float(sr[0] - sl[0]))
        slope_sh = float(sr[1] - sl[1]) / dx_sh
        xs_abs = np.arange(ncx0, ncx1, dtype=np.float32)
        y_sh_col = sl[1] + slope_sh * (xs_abs - sl[0])

        # Trace ONLY genuine skin-to-garment neckline columns (ignore hair-occluded drops)
        neck_y_abs = np.full(roi_w, np.nan, dtype=np.float32)
        neck_is_skin_contact = np.zeros(roi_w, dtype=bool)
        neck_is_hair_occl = np.zeros(roi_w, dtype=bool)
        skin_above_px = 0
        skin_below_sh_px = 0

        for c in range(roi_w):
            t_nz = np.flatnonzero(roi_top[:, c])
            if t_nz.size == 0:
                continue
            ty = int(t_nz[0])
            above_lo = max(0, ty - 8)
            above_skin = bool(roi_skin[above_lo:ty, c].any()) if ty > above_lo else False
            above_hair = bool(roi_hair[above_lo:ty, c].any()) if ty > above_lo else False
            direct_skin = bool(roi_skin[max(0, ty - 3):ty, c].any()) if ty > 0 else False
            if above_skin and (direct_skin or not above_hair):
                neck_y_abs[c] = float(ncy0 + ty)
                neck_is_skin_contact[c] = True
                skin_above_px += int(roi_skin[:ty, c].sum())
                sh_r = int(np.clip(round(float(y_sh_col[c]) - ncy0), 0, roi_h))
                if ty > sh_r:
                    skin_below_sh_px += int(roi_skin[sh_r:ty, c].sum())
            elif above_hair:
                neck_is_hair_occl[c] = True

        skin_above_norm = skin_above_px / float(max(1.0, sh_w * torso_h))
        chest_skin_below_sh = skin_below_sh_px / float(max(1.0, sh_w * torso_h))
        hair_occl_frac = float(neck_is_hair_occl.mean())

        valid_cols = np.flatnonzero(neck_is_skin_contact)
        valid_skin_cols_count = int(valid_cols.size)
        if valid_cols.size >= 6:
            max_gap = max(5, int(round(roi_w * 0.08)))
            splits = np.where(np.diff(valid_cols) > max_gap)[0] + 1
            clusters = np.split(valid_cols, splits)
            center_c = roi_w * 0.5
            best_cl = max(
                clusters,
                key=lambda cl: (cl.size - 0.3 * abs(0.5 * (cl[0] + cl[-1]) - center_c)),
            )
            c_left, c_right = int(best_cl[0]), int(best_cl[-1])
            skin_span_norm = float(c_right - c_left + 1) / sh_w
            sub_y = neck_y_abs[c_left:c_right + 1]
            sub_sh = y_sh_col[c_left:c_right + 1]
            valid_c = ~np.isnan(sub_y)
            if int(valid_c.sum()) >= 6:
                xs_all = np.arange(sub_y.size, dtype=np.float32)
                interp_abs = np.interp(xs_all, xs_all[valid_c], sub_y[valid_c])
                rel_y = interp_abs - sub_sh
                k_med_p = max(5, int(round(rel_y.size * 0.11)) | 1)
                if rel_y.size >= k_med_p:
                    pr = k_med_p // 2
                    rp = np.pad(rel_y, (pr, pr), mode="edge")
                    rel_y_sm = np.array(
                        [float(np.median(rp[i:i + k_med_p])) for i in range(rel_y.size)],
                        dtype=np.float32,
                    )
                else:
                    rel_y_sm = rel_y

                y_peak = float(np.percentile(rel_y_sm, 8))
                y_max = float(np.max(rel_y_sm))
                collar_drop_norm = y_max / torso_h
                p_neck_stats = _analyze_neckline_curve_shape(
                    rel_y_sm,
                    y_peak=y_peak,
                    ref_height=torso_h,
                    ref_width=sh_w,
                )
                mid_idx = int(np.argmax(rel_y_sm))
                col_bot_abs = float(interp_abs[mid_idx])
                sh_at_mid = float(sub_sh[mid_idx])
                chin_sh_span = max(10.0, sh_at_mid - chin_y)
                rel_chin_sh = (col_bot_abs - chin_y) / chin_sh_span

    p_depth = p_neck_stats["depth_norm"]
    p_l_w80 = p_neck_stats["lower_w80_over_w20"]
    p_l_v = p_neck_stats["lower_v_err"]
    p_l_u = p_neck_stats["lower_u_err"]
    p_l_auc = p_neck_stats["lower_auc"]

    if valid_skin_cols_count < 6:
        if hair_occl_frac >= 0.45:
            collar_type = "unknown"
            collar_conf = 0.35
            flags.append("hair_occludes_neckline")
        else:
            collar_type = "high_neck"
            collar_conf = 0.70
    elif (
        skin_above_norm < 0.047
        and chest_skin_below_sh < 0.002
        and collar_drop_norm <= -0.095
        and rel_chin_sh <= 0.62
        and not (p_depth >= 0.042 and p_l_u < 0.09)
    ):
        collar_type = "high_neck"
        margin_sk = max(0.0, (0.047 - skin_above_norm) / 0.015)
        margin_drp = max(0.0, (-0.095 - collar_drop_norm) / 0.04)
        collar_conf = float(np.clip(0.64 + 0.24 * min(1.0, 0.6 * margin_sk + 0.4 * margin_drp), 0.62, 0.90))
        if skin_above_norm >= 0.042 and collar_drop_norm >= -0.108:
            flags.append("borderline_collar_high_round")
    elif (
        p_depth >= 0.11
        and 0.24 <= p_l_w80 <= 0.465
        and skin_span_norm >= 0.48
        and (p_l_v <= 0.185 or (p_l_v < p_l_u * 0.95 and p_l_auc < 0.64))
    ):
        collar_type = "v_neck"
        collar_conf = 0.88 if p_l_v <= 0.14 else 0.78
    elif collar_drop_norm >= 0.062 or (p_depth >= 0.175 and rel_chin_sh >= 1.20):
        collar_type = "scoop_neck"
        collar_conf = 0.84 if collar_drop_norm >= 0.08 else 0.76
    else:
        collar_type = "round_neck"
        if skin_above_norm < 0.055 and collar_drop_norm < -0.085 and p_depth < 0.035:
            flags.append("borderline_collar_high_round")
            collar_conf = 0.62
        else:
            collar_conf = 0.86 if (p_depth >= 0.038 and p_l_u < 0.14) else 0.76

    # Calibrated occlusion penalties on person neckline confidence
    if hair_occl_frac >= 0.45 and collar_type != "unknown":
        flags.append("hair_occludes_neckline")
        collar_conf -= 0.18 if hair_occl_frac >= 0.58 else 0.12
    if 0.0 < skin_span_norm < 0.28:
        flags.append("narrow_neckline_visibility")
        collar_conf -= 0.12
    collar_conf = round(float(np.clip(collar_conf, 0.35, 0.92)), 3)

    # -------------------------------------------------------------------------
    # Step E: Person Body / Torso Structure
    # -------------------------------------------------------------------------
    u_ys = np.where(upper_m)[0]
    u_bot = int(u_ys.max()) if u_ys.size else int(mid_h[1])
    hem_below_hip_norm = (u_bot - float(mid_h[1])) / torso_h

    # Distinguish true midriff-exposing crop top from a standard shirt tucked into high-waisted pants/skirt
    midriff_skin_ratio = 0.0
    if u_bot < int(mid_h[1]):
        mx0 = int(max(0, mid_s[0] - sh_w * 0.25))
        mx1 = int(min(w, mid_s[0] + sh_w * 0.25))
        my0 = max(0, u_bot)
        my1 = min(h, int(mid_h[1]) + 4)
        if my1 > my0 + 4 and mx1 > mx0 + 4:
            midriff_skin_ratio = float(torso_skin_m[my0:my1, mx0:mx1].mean())

    if category == "dress":
        body_structure = "dress_flared"
        body_conf = 0.82
    elif hem_below_hip_norm > 0.35 or dress_area >= top_area * 0.4:
        body_structure = "long_torso"
        body_conf = 0.82
    elif hem_below_hip_norm < -0.22 and midriff_skin_ratio >= 0.25:
        body_structure = "cropped_torso"
        body_conf = 0.80
    else:
        body_structure = "standard_torso"
        body_conf = 0.88

    overall_conf = round(
        float(
            0.28 * cat_conf
            + 0.30 * sleeve_conf
            + 0.22 * shoulder_conf
            + 0.12 * collar_conf
            + 0.08 * body_conf
        ),
        3,
    )

    return GarmentStructureProfile(
        source="person_worn",
        category=category,
        garment_type=garment_type,
        sleeve_type=sleeve_type,
        collar_type=collar_type,
        shoulder_structure=shoulder_structure,
        body_structure=body_structure,
        category_confidence=round(cat_conf, 3),
        sleeve_confidence=round(sleeve_conf, 3),
        collar_confidence=round(collar_conf, 3),
        shoulder_confidence=round(shoulder_conf, 3),
        body_confidence=round(body_conf, 3),
        overall_confidence=overall_conf,
        occlusion_flags=flags,
        metrics={
            "top_area": top_area,
            "dress_area": dress_area,
            "pants_area": pants_area,
            "skirt_area": skirt_area,
            "arms_area": arms_area,
            "arms_to_top_ratio": round(arms_to_top_ratio, 3),
            "eff_reach": round(eff_reach, 3),
            "eff_forearm_top": round(eff_f_top, 3),
            "sh_top_eff": round(sh_top_eff, 3),
            "sh_skin_eff": round(sh_skin_eff, 3),
            "deltoid_skin_max": round(deltoid_skin_max, 3),
            "sh_cov_ratio": round(sh_cov_ratio, 3),
            "med_person_strap_w": round(med_person_strap_w, 3),
            "collar_drop_norm": round(collar_drop_norm, 3),
            "chest_skin_below_sh": round(chest_skin_below_sh, 4),
            "neck_skin_above_norm": round(skin_above_norm, 4),
            "neck_skin_span_norm": round(skin_span_norm, 3),
            "neck_rel_chin_sh": round(rel_chin_sh, 3),
            "neck_hair_occl_frac": round(hair_occl_frac, 3),
            "neck_depth": p_neck_stats["depth_norm"],
            "neck_lower_w80_20": p_neck_stats["lower_w80_over_w20"],
            "neck_lower_v_err": p_neck_stats["lower_v_err"],
            "neck_lower_u_err": p_neck_stats["lower_u_err"],
            "hem_below_hip_norm": round(hem_below_hip_norm, 3),
        },
    )


# =============================================================================
# 3. Same-Category & Structural Compatibility Decision Engine
# =============================================================================
def _evaluate_sleeve_axis(prod: GarmentStructureProfile, pers: GarmentStructureProfile) -> AxisCompatibility:
    ps, ws = prod.sleeve_type, pers.sleeve_type
    if ps == "none" and ws == "none":
        return AxisCompatibility("sleeve", ps, ws, "compatible", 1.0, "Không áp dụng tay áo cho trang phục phần dưới.")
    if ps == "unknown" or ws == "unknown":
        return AxisCompatibility("sleeve", ps, ws, "uncertain", 0.3, "Không đủ tin cậy để xác định kiểu tay áo.")

    pl = _SLEEVE_LEVEL.get(ps, -1)
    wl = _SLEEVE_LEVEL.get(ws, -1)
    if pl < 0 or wl < 0:
        return AxisCompatibility("sleeve", ps, ws, "incompatible", 0.0, f"Khác cấu trúc tay ({ps} vs {ws}).")

    diff = abs(pl - wl)
    if diff == 0 or ({ps, ws} == {"three_quarter_sleeve", "long_sleeve"}):
        return AxisCompatibility(
            "sleeve", ps, ws, "compatible", 1.0 if diff == 0 else 0.88,
            f"Cấu trúc tay áo tương thích ({ps} <-> {ws}).",
        )
    if (pl == 0 and wl >= 2) or (wl == 0 and pl >= 2):
        return AxisCompatibility(
            "sleeve", ps, ws, "incompatible", 0.0,
            f"Tay áo không tương thích cấu trúc: sản phẩm '{ps}' vs trang phục đang mặc '{ws}' (khác hẳn topo tay dài và không tay).",
        )
    if pl == 0 or wl == 0:
        # sleeveless <-> short_sleeve: 1-step topology gap (no sleeve anchors on sleeveless)
        return AxisCompatibility(
            "sleeve", ps, ws, "incompatible", 0.25,
            f"Khác cấu trúc có tay / không tay: sản phẩm '{ps}' vs trang phục đang mặc '{ws}'.",
        )
    # short_sleeve <-> three_quarter_sleeve / long_sleeve
    return AxisCompatibility(
        "sleeve", ps, ws, "partial", 0.45,
        f"Chênh lệch độ dài tay áo ({ps} vs {ws}); cần chỉnh thủ công hoặc chọn vùng đích phù hợp.",
    )


def _evaluate_shoulder_axis(prod: GarmentStructureProfile, pers: GarmentStructureProfile) -> AxisCompatibility:
    ps, ws = prod.shoulder_structure, pers.shoulder_structure
    if ps == "none" and ws == "none":
        return AxisCompatibility("shoulder", ps, ws, "compatible", 1.0, "Không áp dụng cấu trúc vai cho trang phục phần dưới.")
    if ps == "unknown" or ws == "unknown":
        return AxisCompatibility("shoulder", ps, ws, "uncertain", 0.3, "Không đủ tin cậy để xác định cấu trúc vai/dây áo.")
    if ps == ws:
        return AxisCompatibility("shoulder", ps, ws, "compatible", 1.0, f"Cấu trúc vai tương thích ({ps}).")

    pair = {ps, ws}
    if pair == {"regular_shoulder", "spaghetti_strap"}:
        return AxisCompatibility(
            "shoulder", ps, ws, "incompatible", 0.05,
            f"Cấu trúc vai không tương thích: '{ps}' (vai phủ đầu vai / dây mảnh) khác topo neo vai với '{ws}'.",
        )
    if pair == {"wide_strap", "spaghetti_strap"}:
        return AxisCompatibility(
            "shoulder", ps, ws, "partial", 0.45,
            f"Độ rộng dây vai khác nhau ({ps} vs {ws}); cần chỉnh thủ công các điểm neo vai.",
        )
    if pair == {"regular_shoulder", "wide_strap"}:
        return AxisCompatibility(
            "shoulder", ps, ws, "partial", 0.35,
            f"Cấu trúc vai chênh lệch ({ps} vs {ws}): vai áo có tay vs áo sát nách bản rộng.",
        )
    return AxisCompatibility("shoulder", ps, ws, "incompatible", 0.1, f"Cấu trúc vai không tương thích ({ps} vs {ws}).")


def _evaluate_collar_axis(prod: GarmentStructureProfile, pers: GarmentStructureProfile) -> AxisCompatibility:
    pc, wc = prod.collar_type, pers.collar_type
    if pc == "none" and wc == "none":
        return AxisCompatibility("collar", pc, wc, "compatible", 1.0, "Không áp dụng kiểu cổ cho trang phục phần dưới.")
    if pc == "unknown" or wc == "unknown":
        return AxisCompatibility("collar", pc, wc, "uncertain", 0.4, "Không đủ tin cậy để xác định kiểu cổ áo.")

    p_depth = float(prod.metrics.get("neck_depth", 0.0))
    w_depth = float(pers.metrics.get("neck_depth", 0.0))
    depth_delta = abs(p_depth - w_depth)

    if pc == wc:
        if depth_delta > MAX_AUTO_FIT_COLLAR_DEPTH_DELTA:
            return AxisCompatibility(
                "collar", pc, wc, "partial", 0.70,
                f"Cùng kiểu cổ '{pc}' nhưng độ sâu cổ chênh lệch đáng kể (Δdepth={depth_delta:.2f}); cần kiểm tra mép cổ.",
            )
        return AxisCompatibility(
            "collar", pc, wc, "compatible", 0.95 if depth_delta <= 0.08 else 0.85,
            f"Kiểu cổ tương thích ({pc}, Δdepth={depth_delta:.2f}).",
        )

    pair = {pc, wc}
    if pair <= {"round_neck", "scoop_neck"} or pair <= {"high_neck", "shirt_collar"}:
        if depth_delta > MAX_AUTO_FIT_COLLAR_DEPTH_DELTA:
            return AxisCompatibility(
                "collar", pc, wc, "partial", 0.68,
                f"Kiểu cổ gần nhau ({pc} vs {wc}) nhưng chênh lệch độ sâu lớn (Δdepth={depth_delta:.2f}); cần chỉnh thủ công mép cổ.",
            )
        return AxisCompatibility(
            "collar", pc, wc, "compatible", 0.82,
            f"Kiểu cổ gần nhau ({pc} vs {wc}); có thể khớp tự động nhưng nên bảo toàn đường viền cổ sản phẩm.",
        )
    if pair <= {"high_neck", "round_neck"} or pair <= {"shirt_collar", "round_neck"}:
        return AxisCompatibility(
            "collar", pc, wc, "partial", 0.55,
            f"Khác kiểu cổ cao/kín vs cổ tròn mở ({pc} vs {wc}, Δdepth={depth_delta:.2f}); cần chỉnh thủ công mép cổ để tránh hở áo cũ hoặc biến dạng cổ.",
        )
    if pair <= {"v_neck", "scoop_neck"} or pair <= {"v_neck", "round_neck"}:
        return AxisCompatibility(
            "collar", pc, wc, "partial", 0.65,
            f"Kiểu cổ khác nhau ({pc} vs {wc}, Δdepth={depth_delta:.2f}); cần chú ý giữ đúng dáng cổ sản phẩm.",
        )
    # High/shirt collar vs deep open collar (v_neck / scoop_neck)
    return AxisCompatibility(
        "collar", pc, wc, "incompatible", 0.25,
        f"Kiểu cổ xung đột cấu trúc ({pc} vs {wc}): cổ cao/kín khác biệt lớn với cổ khoét sâu.",
    )


def _evaluate_body_axis(prod: GarmentStructureProfile, pers: GarmentStructureProfile) -> AxisCompatibility:
    pb, wb = prod.body_structure, pers.body_structure
    if pb == "unknown" or wb == "unknown":
        return AxisCompatibility("body", pb, wb, "uncertain", 0.35, "Không đủ tin cậy để xác định phom thân trang phục.")
    if pb == wb:
        return AxisCompatibility("body", pb, wb, "compatible", 1.0, f"Cấu trúc thân tương thích ({pb}).")

    pair = {pb, wb}
    # Lower-body topology check: pants/shorts vs skirt
    if ("skirt_flared" in pair) and (pair & {"pants_full", "shorts"}):
        return AxisCompatibility(
            "body", pb, wb, "incompatible", 0.0,
            f"Khác cấu trúc phần dưới: '{pb}' (1 ống váy / 2 ống quần) không tương thích topo với '{wb}'.",
        )
    if pair == {"pants_full", "shorts"}:
        return AxisCompatibility(
            "body", pb, wb, "partial", 0.50,
            f"Chênh lệch độ dài ống quần ({pb} vs {wb}); cần chỉnh thủ công hoặc theo phom sản phẩm.",
        )
    if "bodysuit" in pair:
        return AxisCompatibility(
            "body", pb, wb, "incompatible", 0.20,
            f"Cấu trúc gấu áo không tương thích: '{pb}' (bodysuit thu hẹp đáy) vs '{wb}'.",
        )
    if pair <= {"standard_torso", "long_torso", "cropped_torso"}:
        return AxisCompatibility(
            "body", pb, wb, "partial", 0.75,
            f"Độ dài thân áo chênh lệch ({pb} vs {wb}); cần lưu ý vị trí gấu áo.",
        )
    if pair <= {"dress_fitted", "dress_flared"}:
        return AxisCompatibility(
            "body", pb, wb, "compatible", 0.85,
            f"Cấu trúc thân đầm tương thích ({pb} vs {wb}).",
        )
    return AxisCompatibility("body", pb, wb, "incompatible", 0.15, f"Cấu trúc thân không tương thích ({pb} vs {wb}).")


def evaluate_garment_compatibility(
    product_profile: GarmentStructureProfile,
    person_profile: GarmentStructureProfile,
    pose: Optional[PoseResult] = None,
    parsing: Optional[HumanParsingResult] = None,
) -> CompatibilityDecision:
    """Evaluate same-category & structural compatibility and return fitting gate decision."""
    del parsing  # Already reflected in profile confidences & occlusion_flags

    reasons: List[str] = []
    advisories: List[str] = []

    p_cat, w_cat = product_profile.category, person_profile.category
    same_category = (p_cat != "unknown") and (w_cat != "unknown") and (p_cat == w_cat)

    if p_cat == "unknown" or w_cat == "unknown":
        cat_axis = AxisCompatibility(
            "category", p_cat, w_cat, "uncertain", 0.0,
            f"Không đủ tin cậy để xác định loại trang phục (sản phẩm={p_cat}, người mẫu={w_cat}).",
        )
    elif same_category:
        cat_axis = AxisCompatibility(
            "category", p_cat, w_cat, "compatible", 1.0,
            f"Cùng loại trang phục ({p_cat}).",
        )
    else:
        cat_axis = AxisCompatibility(
            "category", p_cat, w_cat, "incompatible", 0.0,
            f"Khác loại trang phục: sản phẩm thuộc nhóm '{p_cat}' ({product_profile.garment_type}) "
            f"nhưng người mẫu đang mặc '{w_cat}' ({person_profile.garment_type}).",
        )

    sleeve_axis = _evaluate_sleeve_axis(product_profile, person_profile)
    shoulder_axis = _evaluate_shoulder_axis(product_profile, person_profile)
    collar_axis = _evaluate_collar_axis(product_profile, person_profile)
    body_axis = _evaluate_body_axis(product_profile, person_profile)

    axes = {
        "category": cat_axis,
        "sleeve": sleeve_axis,
        "shoulder": shoulder_axis,
        "collar": collar_axis,
        "body": body_axis,
    }

    combined_conf = round(min(product_profile.overall_confidence, person_profile.overall_confidence), 3)
    recommended_gt = (
        product_profile.garment_type
        if product_profile.garment_type != "unknown"
        else person_profile.garment_type
    )

    # 1. Missing/uncertain category -> request manual review rather than silent auto-fit
    if cat_axis.status == "uncertain":
        reasons.append(cat_axis.reason)
        if person_profile.occlusion_flags:
            reasons.append(f"Cảnh báo nhận diện người mẫu: {', '.join(person_profile.occlusion_flags)}.")
        if product_profile.occlusion_flags:
            reasons.append(f"Cảnh báo nhận diện sản phẩm: {', '.join(product_profile.occlusion_flags)}.")
        reasons.append("Yêu cầu kiểm tra và chỉnh thủ công do thiếu tin cậy nhận diện loại trang phục.")
        return CompatibilityDecision(
            same_category=False,
            structurally_compatible=False,
            auto_fit_allowed=False,
            decision="manual_edit_required",
            recommended_garment_type=recommended_gt,
            confidence=combined_conf,
            product_profile=product_profile,
            person_profile=person_profile,
            axes=axes,
            reasons=reasons,
            advisories=advisories,
        )

    # 2. Cross-category -> hard reject (M02 is Same-category Garment Fitting)
    if not same_category:
        reasons.append(cat_axis.reason)
        reasons.append("Từ chối fitting tự động: M02 chỉ hỗ trợ fitting tự động trong cùng loại trang phục.")
        return CompatibilityDecision(
            same_category=False,
            structurally_compatible=False,
            auto_fit_allowed=False,
            decision="reject",
            recommended_garment_type=recommended_gt,
            confidence=combined_conf,
            product_profile=product_profile,
            person_profile=person_profile,
            axes=axes,
            reasons=reasons,
            advisories=advisories,
        )

    # 2.5 Check person body coverage for the product garment type using existing body_validation
    # (e.g. full pants / long dress / skirt require visible lower body & ankles/feet).
    if pose is not None and product_profile.garment_type in (
        "pants", "shorts", "skirt", "short_dress", "long_dress",
    ):
        cov_err = validate_person_coverage(pose, product_profile.garment_type)
        if cov_err is not None:
            reasons.append(cov_err)
            reasons.append("Từ chối fitting tự động: ảnh người mẫu không đủ vùng cơ thể cho loại trang phục sản phẩm.")
            return CompatibilityDecision(
                same_category=same_category,
                structurally_compatible=False,
                auto_fit_allowed=False,
                decision="reject",
                recommended_garment_type=recommended_gt,
                confidence=combined_conf,
                product_profile=product_profile,
                person_profile=person_profile,
                axes=axes,
                reasons=reasons,
                advisories=advisories,
            )

    # 3. Same category == True -> evaluate structural compatibility separately!
    # Structural compatibility requires sleeve, shoulder, and body not to be incompatible,
    # and no severe collar+shoulder conflict.
    hard_incompatible_axes = [
        ax for ax in (sleeve_axis, shoulder_axis, body_axis) if ax.status == "incompatible"
    ]
    partial_axes = [
        ax for ax in (sleeve_axis, shoulder_axis, body_axis) if ax.status == "partial"
    ]

    structurally_compatible = (len(hard_incompatible_axes) == 0) and (len(partial_axes) == 0)
    # Allow minor body length variation (standard_torso <-> long_torso) when sleeve+shoulder match
    if (
        len(hard_incompatible_axes) == 0
        and len(partial_axes) == 1
        and partial_axes[0].axis == "body"
        and body_axis.score >= 0.70
    ):
        structurally_compatible = True
        advisories.append(body_axis.reason)

    # Collar is evaluated explicitly:
    # - Incompatible collar (high_neck vs deep v_neck/scoop_neck) blocks blind auto-fit -> manual_edit_required
    # - Uncertain collar (e.g. heavy hair occlusion) blocks blind auto-fit -> manual_edit_required
    # - High/shirt collar vs round_neck blocks blind auto-fit (risk of old high collar poking out or clipping)
    # - Partial collar with large depth gap (> MAX_PARTIAL_COLLAR_DEPTH_DELTA) or insufficient collar confidence
    #   is also downgraded to manual_edit_required instead of silent auto_fit.
    collar_depth_delta = abs(
        float(product_profile.metrics.get("neck_depth", 0.0))
        - float(person_profile.metrics.get("neck_depth", 0.0))
    )
    min_collar_conf = min(product_profile.collar_confidence, person_profile.collar_confidence)
    collar_pair = {product_profile.collar_type, person_profile.collar_type}
    high_vs_round_collar = bool(
        (collar_pair & {"high_neck", "shirt_collar"}) and ("round_neck" in collar_pair)
    )
    collar_blocks_auto_fit = (
        collar_axis.status in ("incompatible", "uncertain")
        or high_vs_round_collar
        or (
            collar_axis.status == "partial"
            and (
                collar_depth_delta > MAX_PARTIAL_COLLAR_DEPTH_DELTA
                or min_collar_conf < MIN_PARTIAL_COLLAR_CONFIDENCE
            )
        )
    )
    if collar_blocks_auto_fit:
        structurally_compatible = False
    elif collar_axis.status == "partial":
        advisories.append(collar_axis.reason)

    # 4. Determine decision among {"auto_fit", "manual_edit_required", "reject"}
    # Case 4a: Hard structural rejection
    # - Lower-body topology conflict (pants vs skirt)
    # - 2-step sleeve conflict (long/3-4 sleeve <-> sleeveless, e.g. Mẫu 1 vs Mẫu 2)
    # - Regular-shoulder sleeved vs spaghetti-strap camisole when product cannot cover worn garment
    #   (or any severe multi-axis shoulder + sleeve incompatibility)
    p_slv_lvl = _SLEEVE_LEVEL.get(product_profile.sleeve_type, -1)
    w_slv_lvl = _SLEEVE_LEVEL.get(person_profile.sleeve_type, -1)
    two_step_sleeve_gap = (p_slv_lvl >= 0 and w_slv_lvl >= 0 and abs(p_slv_lvl - w_slv_lvl) >= 2)
    spaghetti_vs_regular = (
        {product_profile.shoulder_structure, person_profile.shoulder_structure}
        == {"regular_shoulder", "spaghetti_strap"}
    )
    product_exposes_old_sleeves = (
        p_slv_lvl >= 0 and w_slv_lvl >= 0 and p_slv_lvl < w_slv_lvl and sleeve_axis.status == "incompatible"
    )
    bottom_topology_conflict = (
        p_cat == "bottom" and body_axis.status == "incompatible"
    )

    if (
        bottom_topology_conflict
        or two_step_sleeve_gap
        or (spaghetti_vs_regular and product_exposes_old_sleeves)
    ):
        reasons.append(
            f"Cùng loại '{p_cat}' nhưng KHÔNG tương thích cấu trúc."
        )
        for ax in (sleeve_axis, shoulder_axis, collar_axis, body_axis):
            if ax.status in ("incompatible", "partial"):
                reasons.append(f"[{ax.axis}] {ax.reason}")
        if collar_axis.status == "compatible" and spaghetti_vs_regular:
            advisories.append(f"[collar] {collar_axis.reason}")
        reasons.append("Từ chối fitting tự động do chênh lệch cấu trúc quá lớn.")
        return CompatibilityDecision(
            same_category=True,
            structurally_compatible=False,
            auto_fit_allowed=False,
            decision="reject",
            recommended_garment_type=recommended_gt,
            confidence=combined_conf,
            product_profile=product_profile,
            person_profile=person_profile,
            axes=axes,
            reasons=reasons,
            advisories=advisories,
        )

    # Case 4b: Remaining structural incompatibilities or partial mismatches -> manual_edit_required
    # Example: Mẫu 3 (short_sleeve, regular_shoulder, v_neck) product on Mẫu 2 (sleeveless, spaghetti_strap, v_neck) person:
    # same_category=True, collar matches (v_neck), product covers camisole, BUT shoulder/sleeve anchors are absent
    # on worn camisole -> structurally_compatible=False, decision="manual_edit_required" with explicit shoulder+collar report!
    if not structurally_compatible:
        reasons.append(f"Cùng loại '{p_cat}' nhưng cấu trúc không tương thích hoàn toàn để tự động khớp contour.")
        for ax in (sleeve_axis, shoulder_axis, collar_axis, body_axis):
            if ax.status in ("incompatible", "partial", "uncertain"):
                reasons.append(f"[{ax.axis}] {ax.reason}")
        if collar_axis.status == "compatible":
            advisories.append(f"[collar] {collar_axis.reason}")
        reasons.append("Yêu cầu chỉnh thủ công các điểm neo vai/tay/cổ để tránh biến dạng hình học.")
        return CompatibilityDecision(
            same_category=True,
            structurally_compatible=False,
            auto_fit_allowed=False,
            decision="manual_edit_required",
            recommended_garment_type=recommended_gt,
            confidence=combined_conf,
            product_profile=product_profile,
            person_profile=person_profile,
            axes=axes,
            reasons=reasons,
            advisories=advisories,
        )

    # Case 4c: Structurally compatible, NOW check confidence & reliability gates!
    low_conf_reasons: List[str] = []
    if product_profile.overall_confidence < MIN_OVERALL_CONFIDENCE:
        low_conf_reasons.append(
            f"Độ tin cậy phân loại sản phẩm thấp ({product_profile.overall_confidence:.2f} < {MIN_OVERALL_CONFIDENCE:.2f})."
        )
    if person_profile.overall_confidence < MIN_OVERALL_CONFIDENCE:
        low_conf_reasons.append(
            f"Độ tin cậy phân loại trang phục đang mặc thấp ({person_profile.overall_confidence:.2f} < {MIN_OVERALL_CONFIDENCE:.2f})."
        )
    if min(product_profile.category_confidence, person_profile.category_confidence) < MIN_CATEGORY_CONFIDENCE:
        low_conf_reasons.append("Độ tin cậy phân loại nhóm trang phục chưa đủ.")
    if p_cat in ("top", "dress"):
        if min(product_profile.sleeve_confidence, person_profile.sleeve_confidence) < MIN_SLEEVE_CONFIDENCE:
            low_conf_reasons.append(
                f"Độ tin cậy nhận diện kiểu tay áo chưa đủ "
                f"({min(product_profile.sleeve_confidence, person_profile.sleeve_confidence):.2f} < {MIN_SLEEVE_CONFIDENCE:.2f})."
            )
        if min(product_profile.shoulder_confidence, person_profile.shoulder_confidence) < MIN_SHOULDER_CONFIDENCE:
            low_conf_reasons.append(
                f"Độ tin cậy nhận diện cấu trúc vai chưa đủ "
                f"({min(product_profile.shoulder_confidence, person_profile.shoulder_confidence):.2f} < {MIN_SHOULDER_CONFIDENCE:.2f})."
            )
        if min(product_profile.collar_confidence, person_profile.collar_confidence) < MIN_COLLAR_CONFIDENCE:
            low_conf_reasons.append(
                f"Độ tin cậy nhận diện kiểu cổ chưa đủ "
                f"({min(product_profile.collar_confidence, person_profile.collar_confidence):.2f} < {MIN_COLLAR_CONFIDENCE:.2f})."
            )

    if "ambiguous_sleeve_coverage" in person_profile.occlusion_flags:
        low_conf_reasons.append("Vùng tay áo trên người mẫu bị che khuất/mơ hồ.")

    if low_conf_reasons:
        reasons.extend(low_conf_reasons)
        reasons.append("Yêu cầu kiểm tra và chỉnh thủ công do thiếu tin cậy.")
        return CompatibilityDecision(
            same_category=True,
            structurally_compatible=True,
            auto_fit_allowed=False,
            decision="manual_edit_required",
            recommended_garment_type=recommended_gt,
            confidence=combined_conf,
            product_profile=product_profile,
            person_profile=person_profile,
            axes=axes,
            reasons=reasons,
            advisories=advisories,
        )

    # Case 4d: All gates passed -> auto_fit!
    if person_profile.occlusion_flags:
        advisories.append(f"Lưu ý vùng che khuất người mẫu: {', '.join(person_profile.occlusion_flags)}.")
    if product_profile.occlusion_flags:
        advisories.append(f"Lưu ý phân tích sản phẩm: {', '.join(product_profile.occlusion_flags)}.")

    return CompatibilityDecision(
        same_category=True,
        structurally_compatible=True,
        auto_fit_allowed=True,
        decision="auto_fit",
        recommended_garment_type=recommended_gt,
        confidence=combined_conf,
        product_profile=product_profile,
        person_profile=person_profile,
        axes=axes,
        reasons=[],
        advisories=advisories,
    )


def assess_garment_compatibility(
    person_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    pose: PoseResult,
    parsing: Optional[HumanParsingResult],
    soft_alpha: Optional[np.ndarray] = None,
    segmentation_info: Optional[SegmentationResult] = None,
) -> CompatibilityDecision:
    """End-to-end M02.2 assessment: classify product & worn garment, then decide."""
    product_profile = classify_product_garment(
        garment_rgb=garment_rgb,
        garment_mask=garment_mask,
        soft_alpha=soft_alpha,
        segmentation_info=segmentation_info,
    )
    person_profile = classify_worn_garment(
        person_rgb=person_rgb,
        pose=pose,
        parsing=parsing,
        focus_category=product_profile.category if product_profile.category != "unknown" else None,
    )
    return evaluate_garment_compatibility(
        product_profile=product_profile,
        person_profile=person_profile,
        pose=pose,
        parsing=parsing,
    )


# =============================================================================
# 4. Diagnostic Visualization Helper
# =============================================================================
def visualize_compatibility_diagnostics(
    person_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    pose: PoseResult,
    parsing: Optional[HumanParsingResult],
    decision: CompatibilityDecision,
    case_label: str = "",
) -> np.ndarray:
    """Create a clear diagnostic comparison image (RGB uint8) showing:
    [Person + Parsing/Pose probes | Product + Mask contour | Structured Decision Card].
    """
    panel_h = 540
    panel_w = 340

    def _fit_panel(img_rgb: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h0, w0 = img_rgb.shape[:2]
        scale = min(panel_w / float(max(1, w0)), panel_h / float(max(1, h0)))
        nw, nh = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((panel_h, panel_w, 3), 242, dtype=np.uint8)
        ox = (panel_w - nw) // 2
        oy = (panel_h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized
        return canvas, scale, ox, oy

    # Panel 1: Person with worn-garment & bare-arm/torso parsing tint + pose shoulders/elbows
    p_vis = person_rgb.copy()
    if parsing is not None and parsing.available:
        top_m = parsing.get_mask("top", "dress") > 127
        arm_m = parsing.get_mask("arms") > 127
        skin_m = parsing.get_mask("torso") > 127
        bot_m = parsing.get_mask("pants", "skirt") > 127
        overlay = p_vis.astype(np.float32)
        overlay[top_m] = overlay[top_m] * 0.62 + np.array([230, 70, 90], dtype=np.float32) * 0.38
        overlay[bot_m] = overlay[bot_m] * 0.75 + np.array([60, 130, 230], dtype=np.float32) * 0.25
        overlay[arm_m] = overlay[arm_m] * 0.72 + np.array([60, 210, 110], dtype=np.float32) * 0.28
        overlay[skin_m] = overlay[skin_m] * 0.70 + np.array([250, 200, 80], dtype=np.float32) * 0.30
        p_vis = np.clip(overlay, 0, 255).astype(np.uint8)
    p_panel, p_scale, p_ox, p_oy = _fit_panel(p_vis)
    if pose.detected:
        t = pose.get_image_ordered_torso()
        for a, b in (
            ("shoulder_left", "shoulder_right"),
            ("shoulder_left", "elbow_left"),
            ("elbow_left", "wrist_left"),
            ("shoulder_right", "elbow_right"),
            ("elbow_right", "wrist_right"),
        ):
            if a in t and b in t:
                pa = (int(round(t[a][0] * p_scale + p_ox)), int(round(t[a][1] * p_scale + p_oy)))
                pb = (int(round(t[b][0] * p_scale + p_ox)), int(round(t[b][1] * p_scale + p_oy)))
                cv2.line(p_panel, pa, pb, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(p_panel, pa, 4, (255, 60, 60), -1, cv2.LINE_AA)
                cv2.circle(p_panel, pb, 4, (0, 220, 255), -1, cv2.LINE_AA)

    # Panel 2: Product with mask contour + refined collar contour
    g_vis = garment_rgb.copy()
    cnts, _ = cv2.findContours((garment_mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(g_vis, cnts, -1, (0, 180, 90), 2)
    collar_m, inner_ref = _refine_product_collar_for_classification(garment_rgb, garment_mask)
    if inner_ref:
        c_cnts, _ = cv2.findContours((collar_m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(g_vis, c_cnts, -1, (240, 80, 30), 2)
    g_panel, _, _, _ = _fit_panel(g_vis)

    # Panel 3: Structured compatibility card
    card_w = 500
    card = np.full((panel_h, card_w, 3), 250, dtype=np.uint8)
    dec_colors = {
        "auto_fit": (34, 139, 68),
        "manual_edit_required": (210, 130, 20),
        "reject": (200, 45, 55),
    }
    banner_col = dec_colors.get(decision.decision, (80, 80, 80))
    cv2.rectangle(card, (0, 0), (card_w, 48), banner_col, -1)
    header_txt = f"DECISION: {decision.decision.upper()} (conf={decision.confidence:.2f})"
    cv2.putText(card, header_txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    y_cur = 70

    def _put(text: str, color: Tuple[int, int, int] = (30, 30, 35), scale: float = 0.43, bold: bool = False) -> None:
        nonlocal y_cur
        # Wrap long lines cleanly
        max_chars = 62
        words = text.split(" ")
        line = ""
        for w_tok in words:
            if len(line) + len(w_tok) + 1 > max_chars:
                if y_cur < panel_h - 10:
                    cv2.putText(card, line, (12, y_cur), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if bold else 1, cv2.LINE_AA)
                y_cur += 16
                line = w_tok
            else:
                line = (line + " " + w_tok).strip()
        if line and y_cur < panel_h - 10:
            cv2.putText(card, line, (12, y_cur), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if bold else 1, cv2.LINE_AA)
            y_cur += 17

    if case_label:
        _put(f"Case: {case_label}", (20, 40, 90), 0.46, bold=True)
    _put(
        f"same_category={decision.same_category} | structurally_compatible={decision.structurally_compatible}",
        (25, 25, 30), 0.43, bold=True,
    )
    y_cur += 4
    pp = decision.product_profile
    wp = decision.person_profile
    _put(
        f"Product: cat={pp.category} type={pp.garment_type} slv={pp.sleeve_type} "
        f"sh={pp.shoulder_structure} col={pp.collar_type}({pp.collar_confidence:.2f}) body={pp.body_structure} (all={pp.overall_confidence:.2f})",
        (30, 75, 130), 0.39,
    )
    _put(
        f"Person : cat={wp.category} type={wp.garment_type} slv={wp.sleeve_type} "
        f"sh={wp.shoulder_structure} col={wp.collar_type}({wp.collar_confidence:.2f}) body={wp.body_structure} (all={wp.overall_confidence:.2f})",
        (130, 45, 75), 0.39,
    )
    y_cur += 6
    _put("Axes Breakdown:", (20, 20, 20), 0.45, bold=True)
    status_cols = {
        "compatible": (30, 130, 60),
        "partial": (190, 120, 20),
        "incompatible": (195, 40, 50),
        "uncertain": (130, 80, 160),
    }
    for ax_name in ("category", "sleeve", "shoulder", "collar", "body"):
        ax = decision.axes[ax_name]
        _put(
            f"  {ax_name:8s}: {ax.status:12s} ({ax.product_value} vs {ax.person_value}) [{ax.score:.2f}]",
            status_cols.get(ax.status, (40, 40, 40)),
            0.40,
        )
    y_cur += 4
    if decision.reasons:
        _put("Reasons:", (170, 35, 45), 0.43, bold=True)
        for r in decision.reasons[:4]:
            # Clean ASCII transliteration for OpenCV Hershey fonts (no dropped Vietnamese vowels)
            norm = unicodedata.normalize("NFKD", r.replace("đ", "d").replace("Đ", "D"))
            safe_r = "".join(ch for ch in norm if not unicodedata.combining(ch)).encode("ascii", "ignore").decode("ascii")
            if len(safe_r) < 10:
                safe_r = f"Incompatible / low confidence ({decision.decision})"
            _put(f"- {safe_r}", (140, 30, 40), 0.37)

    # Top title strip over person & product panels
    cv2.rectangle(p_panel, (0, 0), (panel_w, 26), (35, 35, 42), -1)
    cv2.putText(p_panel, f"Person Worn ({wp.garment_type}/{wp.shoulder_structure})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(g_panel, (0, 0), (panel_w, 26), (35, 35, 42), -1)
    cv2.putText(g_panel, f"Product ({pp.garment_type}/{pp.shoulder_structure})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    return np.concatenate([p_panel, g_panel, card], axis=1)
