"""M02.3 — Target Region Geometry Extraction (Mask, Contour, Semantic Landmarks).

Combines existing V5 / M02.2 modules:
  - Garment segmentation mask (`processing.segmentation`)
  - Human Parsing (`processing.human_parsing` — FASHN SegFormer-B4 ONNX 18 classes)
  - MediaPipe Pose (`processing.pose_detection`)
  - M02.2 Garment Classification & Compatibility Gate (`processing.garment_compatibility`)
  - Geometry Validation V5 (`processing.geometric_transform.validate_warp_mesh`, unmodified)

Key capabilities:
  1. Extracts clean target garment mask, observed unoccluded contour, occluder maps,
     and full semantic landmarks (collar, shoulder, armpit, sleeve/elbow/cuff if present,
     side seams, waist/hip, and hem) for both upper-body and lower-body garments.
  2. Explicitly handles:
     - Arm/hand occlusion across torso/sleeves/hem (bridges contour smoothly via pose &
       neighboring unoccluded rows without treating arm cuts as garment boundaries).
     - Tucked-in shirts ("áo sơ vin" where pants/skirt/belt truncate the bottom edge of
       the top mask; detects waistband cut and never treats it as unoccluded hem GT).
     - Hair/accessory occlusion on collar and shoulders.
     - Unclear / low-contrast boundaries (CIELAB interior-vs-exterior contrast map)
       and image frame border clipping.
  3. Strictly distinguishes `observed` landmarks (usable as geometry ground truth,
     `is_ground_truth_valid=True`) from `inferred` landmarks (`is_ground_truth_valid=False`).
  4. Produces diagnostic overlays and structured error/occlusion metrics while keeping
     Geometry Validation V5 intact and preserving manual editing compatibility.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import cv2
import numpy as np

from processing.garment_compatibility import (
    CompatibilityDecision,
    GarmentStructureProfile,
    assess_garment_compatibility,
)
from processing.geometric_transform import (
    MeshValidationResult,
    _segments_intersect,
    build_anatomical_mesh,
    validate_warp_mesh,
)
from processing.human_parsing import HumanParsingResult
from processing.landmark_matching import (
    DRESS_TYPES,
    ManualAdjustments,
    MatchedLandmarks,
    PANTS_TYPES,
    _central_row_span,
    _col_bottom,
    _col_top,
    _compute_bottom_body_points,
    _compute_follow_product_body_points,
    _enforce_non_crossing_sleeves,
    _ordered_pose_pair,
    _row_segments,
    _row_span,
    apply_global_transform_point,
    detect_garment_landmarks_v2,
    get_contour_order,
    get_landmark_order,
    get_schema,
)
from processing.pose_detection import PoseResult
from processing.segmentation import SegmentationResult


# =============================================================================
# Structured M02.3 Data Containers
# =============================================================================
@dataclass
class SemanticLandmarkPoint:
    """Single semantic landmark with explicit observed-vs-inferred provenance."""

    name: str
    region: str
    x: float
    y: float
    status: str  # "observed" | "inferred"
    confidence: float  # [0.0, 1.0]
    occlusion_reason: str = ""  # "" | "arm_occluded" | "hair_occluded" | "tucked_in_waistband" | ...
    is_ground_truth_valid: bool = True
    boundary_dist_px: Optional[float] = None  # Distance to nearest observed contour px (if observed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "region": self.region,
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "status": self.status,
            "confidence": round(float(self.confidence), 3),
            "occlusion_reason": self.occlusion_reason,
            "is_ground_truth_valid": bool(self.is_ground_truth_valid),
            "boundary_dist_px": (
                round(float(self.boundary_dist_px), 2)
                if self.boundary_dist_px is not None
                else None
            ),
        }


@dataclass
class TargetMaskAnalysis:
    """Decomposed target garment mask, occluders, contours, and edge clarity."""

    raw_target_mask: np.ndarray  # uint8 {0, 255}
    clean_target_mask: np.ndarray  # uint8 {0, 255} (arm-gap bridged where safe for geometry)
    observed_valid_mask: np.ndarray  # uint8 {0, 255} (strictly unoccluded target pixels)
    occluded_boundary_mask: np.ndarray  # uint8 {0, 255} (target perimeter touching occluders/border)
    observed_boundary_mask: np.ndarray  # uint8 {0, 255} (unoccluded perimeter usable as GT)
    occluder_masks: Dict[str, np.ndarray]  # arms_hands | hair | waistband_bottom | accessories | frame_border | unclear_edge | combined
    observed_contour_points: np.ndarray  # (K, 2) float32 of unoccluded perimeter pixels
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    tucked_in_detected: bool = False
    tucked_in_ratio: float = 0.0
    arm_occlusion_detected: bool = False
    arm_occlusion_ratio: float = 0.0
    hair_occlusion_detected: bool = False
    hair_occlusion_ratio: float = 0.0
    unclear_boundary_detected: bool = False
    boundary_clarity_score: float = 1.0  # mean CIELAB delta-E / 40 clipped [0, 1]
    hem_border_clipped: bool = False
    split_components_count: int = 1
    flags: List[str] = field(default_factory=list)


@dataclass
class SourceGeometryResult:
    """Extracted source product mask, contour, and semantic landmarks."""

    garment_type: str
    mask: np.ndarray  # uint8 {0, 255}
    outer_contour: np.ndarray  # (K, 2) float32
    semantic_polygon: np.ndarray  # (P, 2) float32
    landmarks: Dict[str, SemanticLandmarkPoint]
    points_dict: Dict[str, Tuple[float, float]]
    bbox: Tuple[int, int, int, int]
    observed_count: int
    inferred_count: int
    ground_truth_valid_count: int
    valid_topology: bool
    self_intersections: List[Tuple[str, str]] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class TargetGeometryResult:
    """Extracted target worn-garment mask, contour, and semantic landmarks."""

    garment_type: str
    category: str
    mask_analysis: TargetMaskAnalysis
    semantic_polygon: np.ndarray  # (P, 2) float32
    landmarks: Dict[str, SemanticLandmarkPoint]
    points_dict: Dict[str, Tuple[float, float]]
    bbox: Tuple[int, int, int, int]
    observed_count: int
    inferred_count: int
    ground_truth_valid_count: int
    valid_topology: bool
    self_intersections: List[Tuple[str, str]] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class GeometryExtractionBundle:
    """End-to-end M02.3 extraction output tied to M02.2 compatibility & V5 validation."""

    compatibility: CompatibilityDecision
    blocked_by_compatibility: bool
    garment_type: str
    source: SourceGeometryResult
    target: TargetGeometryResult
    matched: MatchedLandmarks
    validation: MeshValidationResult
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    extraction_status: str = "extracted_ok"  # extracted_ok | manual_edit_required | blocked_incompatible
    requires_manual_edit: bool = False
    manual_edit_reasons: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "garment_type": self.garment_type,
            "blocked_by_compatibility": bool(self.blocked_by_compatibility),
            "compatibility_decision": self.compatibility.decision,
            "extraction_status": self.extraction_status,
            "requires_manual_edit": bool(self.requires_manual_edit),
            "manual_edit_reasons": list(self.manual_edit_reasons),
            "same_category": bool(self.compatibility.same_category),
            "structurally_compatible": bool(self.compatibility.structurally_compatible),
            "source_observed": int(self.source.observed_count),
            "source_inferred": int(self.source.inferred_count),
            "source_gt_valid": int(self.source.ground_truth_valid_count),
            "source_valid_topology": bool(self.source.valid_topology),
            "source_flags": list(self.source.flags),
            "target_observed": int(self.target.observed_count),
            "target_inferred": int(self.target.inferred_count),
            "target_gt_valid": int(self.target.ground_truth_valid_count),
            "target_valid_topology": bool(self.target.valid_topology),
            "target_flags": list(self.target.flags),
            "target_errors": list(self.target.errors),
            "tucked_in_detected": bool(self.target.mask_analysis.tucked_in_detected),
            "tucked_in_ratio": round(float(self.target.mask_analysis.tucked_in_ratio), 4),
            "arm_occlusion_detected": bool(self.target.mask_analysis.arm_occlusion_detected),
            "arm_occlusion_ratio": round(float(self.target.mask_analysis.arm_occlusion_ratio), 4),
            "hair_occlusion_detected": bool(self.target.mask_analysis.hair_occlusion_detected),
            "hair_occlusion_ratio": round(float(self.target.mask_analysis.hair_occlusion_ratio), 4),
            "unclear_boundary_detected": bool(self.target.mask_analysis.unclear_boundary_detected),
            "boundary_clarity_score": round(float(self.target.mask_analysis.boundary_clarity_score), 4),
            "hem_border_clipped": bool(self.target.mask_analysis.hem_border_clipped),
            "split_components_count": int(self.target.mask_analysis.split_components_count),
            "v5_is_valid": bool(self.validation.is_valid),
            "v5_flipped_triangles": len(self.validation.flipped_triangles),
            "v5_degenerate_triangles": len(self.validation.degenerate_triangles),
            "v5_duplicate_pairs": len(self.validation.duplicate_point_pairs),
            "v5_self_intersections": len(self.validation.self_intersections),
            "v5_max_stretch": float(self.validation.max_stretch),
            "v5_min_stretch": float(self.validation.min_stretch),
            "v5_warning": self.validation.warning,
            "v5_bad_points": list(self.validation.bad_point_names),
            "metrics": dict(self.metrics),
            "elapsed_ms": round(float(self.elapsed_ms), 2),
            "source_landmarks": {k: v.to_dict() for k, v in self.source.landmarks.items()},
            "target_landmarks": {k: v.to_dict() for k, v in self.target.landmarks.items()},
        }


# =============================================================================
# Low-Level Geometry, Contour & Occlusion Helpers
# =============================================================================
def _check_polygon_self_intersections(
    points_dict: Dict[str, Tuple[float, float]],
    garment_type: str,
    prefix: str = "",
) -> List[Tuple[str, str]]:
    contour_ids = [k for k in get_contour_order(garment_type) if k in points_dict]
    m = len(contour_ids)
    if m < 4:
        return []
    c_pts = [np.array(points_dict[k], dtype=np.float32) for k in contour_ids]
    crosses: List[Tuple[str, str]] = []
    for i in range(m):
        a, b = c_pts[i], c_pts[(i + 1) % m]
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue
            c, d = c_pts[j], c_pts[(j + 1) % m]
            if _segments_intersect(a, b, c, d):
                p = f"{prefix}:" if prefix else ""
                crosses.append(
                    (
                        f"{p}{contour_ids[i]}-{contour_ids[(i + 1) % m]}",
                        f"{p}{contour_ids[j]}-{contour_ids[(j + 1) % m]}",
                    )
                )
    return crosses


def _mask_perimeter(binary_u8: np.ndarray, thickness: int = 3) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
    b = ((binary_u8 > 127).astype(np.uint8)) * 255
    er = cv2.erode(b, k, iterations=1)
    return cv2.subtract(b, er)


def _extract_main_outer_contour(binary_u8: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(
        ((binary_u8 > 127).astype(np.uint8)) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not cnts:
        return np.zeros((0, 2), dtype=np.float32)
    largest = max(cnts, key=cv2.contourArea)
    return largest.reshape(-1, 2).astype(np.float32)


def _point_near_mask(
    mask_u8: np.ndarray, x: float, y: float, radius: int = 6
) -> bool:
    h, w = mask_u8.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(0, xi - radius), min(w, xi + radius + 1)
    y0, y1 = max(0, yi - radius), min(h, yi + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    return bool(np.any(mask_u8[y0:y1, x0:x1] > 127))


def _nearest_point_distance(pts_xy: np.ndarray, x: float, y: float) -> Optional[float]:
    if pts_xy.ndim != 2 or pts_xy.shape[0] == 0:
        return None
    d2 = (pts_xy[:, 0] - float(x)) ** 2 + (pts_xy[:, 1] - float(y)) ** 2
    return float(np.sqrt(float(d2.min())))


def _compute_boundary_contrast_map(
    image_rgb: np.ndarray,
    binary_u8: np.ndarray,
    exclude_u8: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Compute local CIELAB contrast along mask boundary and flag unclear low-contrast edges.

    Returns:
        (unclear_edge_u8, clarity_score in [0, 1])
    """
    h, w = binary_u8.shape[:2]
    unclear = np.zeros((h, w), dtype=np.uint8)
    b = binary_u8 > 127
    if int(b.sum()) < 50 or image_rgb.shape[:2] != (h, w):
        return unclear, 0.0

    perim = _mask_perimeter(binary_u8, thickness=3) > 127
    if exclude_u8 is not None:
        perim_eval = perim & ~(exclude_u8 > 127)
    else:
        perim_eval = perim
    ys, xs = np.where(perim_eval)
    if ys.size < 10:
        return unclear, 0.5

    # Compute interior vs exterior local mean color via masked Gaussian blur
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fg_f = b.astype(np.float32)
    bg_f = (~b).astype(np.float32)
    ksize = (9, 9)
    fg_w = np.maximum(cv2.GaussianBlur(fg_f, ksize, 2.2), 1e-4)
    bg_w = np.maximum(cv2.GaussianBlur(bg_f, ksize, 2.2), 1e-4)

    fg_mean = np.empty_like(lab)
    bg_mean = np.empty_like(lab)
    for ch in range(3):
        fg_mean[:, :, ch] = cv2.GaussianBlur(lab[:, :, ch] * fg_f, ksize, 2.2) / fg_w
        bg_mean[:, :, ch] = cv2.GaussianBlur(lab[:, :, ch] * bg_f, ksize, 2.2) / bg_w

    delta_e = np.linalg.norm(fg_mean - bg_mean, axis=2)
    vals = delta_e[ys, xs]
    # Unclear boundary threshold: CIELAB Delta-E < 13.5 between immediate inside & outside
    low_c = perim_eval & (delta_e < 13.5)
    unclear[low_c] = 255
    median_de = float(np.median(vals))
    clarity_score = float(np.clip(median_de / 40.0, 0.0, 1.0))
    return unclear, clarity_score


def _extract_category_raw_mask(
    parsing: HumanParsingResult,
    garment_type: str,
    pose: PoseResult,
    person_profile: Optional[GarmentStructureProfile] = None,
) -> Tuple[np.ndarray, int, List[str]]:
    """Extract raw worn-garment mask for `garment_type` keeping legitimate arm-split pieces."""
    h, w = parsing.orig_shape
    gt = (garment_type or "short_sleeve").lower().strip()
    flags: List[str] = []

    if gt in PANTS_TYPES:
        raw = parsing.get_mask("pants")
    elif gt == "skirt":
        raw = parsing.get_mask("skirt")
    elif gt in DRESS_TYPES:
        raw = parsing.get_mask("dress")
        if int((raw > 127).sum()) < 250:
            raw = parsing.get_mask("dress", "top")
        else:
            # Merge upper bodice if parser split dress top into `top`
            top_m = parsing.get_mask("top")
            if int((top_m > 127).sum()) > 150:
                dil = cv2.dilate(raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                if np.any((dil > 127) & (top_m > 127)):
                    raw = cv2.bitwise_or(raw, top_m)
    else:
        raw = parsing.get_mask("top")
        # Handle tunic split across `top` and `dress` (flagged by M02.2 or directly touching)
        tunic_flag = bool(
            person_profile is not None and "tunic_split_top_dress" in person_profile.occlusion_flags
        )
        dress_m = parsing.get_mask("dress")
        if int((raw > 127).sum()) < 200 and int((dress_m > 127).sum()) >= 200:
            raw = dress_m.copy()
            flags.append("top_fallback_to_dress_class")
        elif tunic_flag and int((dress_m > 127).sum()) >= 200:
            dil = cv2.dilate(raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            if np.any((dil > 127) & (dress_m > 127)):
                raw = cv2.bitwise_or(raw, dress_m)
                flags.append("tunic_split_merged")

    # Filter out tiny stray parsing speckles while preserving legitimate torso/sleeve
    # components split apart by an arm or long hair!
    b = (raw > 127).astype(np.uint8)
    total = int(b.sum())
    if total < 50:
        return np.zeros((h, w), dtype=np.uint8), 0, flags

    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n_cc <= 2:
        return (b * 255).astype(np.uint8), (1 if n_cc == 2 else 0), flags

    main_cc = max(range(1, n_cc), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    main_area = int(stats[main_cc, cv2.CC_STAT_AREA])
    kept = np.zeros((h, w), dtype=np.uint8)
    kept[labels == main_cc] = 255
    sig_cc = 1

    # Check if secondary components are real garment parts separated by hair/arms
    occluders_sep = cv2.bitwise_or(
        parsing.get_mask("arms", "hands"),
        parsing.get_mask("hair", "bag", "scarf"),
    )
    occ_dil = cv2.dilate(occluders_sep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 127
    torso = pose.get_image_ordered_torso() if pose.detected else {}
    s_l = np.array(torso.get("shoulder_left", (w * 0.3, h * 0.25)), dtype=np.float32)
    s_r = np.array(torso.get("shoulder_right", (w * 0.7, h * 0.25)), dtype=np.float32)
    h_l = np.array(torso.get("hip_left", (w * 0.35, h * 0.65)), dtype=np.float32)
    h_r = np.array(torso.get("hip_right", (w * 0.65, h * 0.65)), dtype=np.float32)
    sh_w = max(20.0, float(np.linalg.norm(s_r - s_l)))
    tx0 = min(s_l[0], h_l[0]) - sh_w * 0.9
    tx1 = max(s_r[0], h_r[0]) + sh_w * 0.9

    min_keep_area = max(120, int(main_area * 0.015))
    for i in range(1, n_cc):
        if i == main_cc:
            continue
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_keep_area:
            continue
        cx_i = float(centroids[i][0])
        comp_mask = labels == i
        touches_occ = bool(np.any(comp_mask & occ_dil))
        in_body_x = (tx0 <= cx_i <= tx1)
        if touches_occ or (in_body_x and area >= max(250, int(main_area * 0.04))):
            kept[comp_mask] = 255
            sig_cc += 1

    if sig_cc >= 2:
        flags.append(f"mask_split_by_occluder_cc{sig_cc}")
    return kept, sig_cc, flags


def bridge_interior_occluder(
    raw_mask: np.ndarray,
    occ_mask_u8: np.ndarray,
    torso_inner_box: np.ndarray,
    bbox: Tuple[int, int, int, int],
    morph_k: int = 21,
) -> np.ndarray:
    """Safely bridge interior torso gaps caused by crossing arms or draped hair.

    Only bridges pixels strictly inside `occ_mask_u8 & torso_inner_box` that are
    bracketed on both sides (horizontally or vertically within bounded height) by
    observed garment pixels in `raw_mask`. Returned bridged pixels are strictly for
    geometric contour continuity in `clean_target_mask` and MUST NEVER be merged
    into `observed_valid_mask` or `observed_boundary_mask`.
    """
    h, w = raw_mask.shape[:2]
    zeros = np.zeros((h, w), dtype=np.uint8)
    x0, y0, bw, bh = bbox
    x1 = min(w - 1, x0 + max(0, bw))
    y1 = min(h - 1, y0 + max(0, bh))

    occ_in_torso = cv2.bitwise_and(occ_mask_u8, torso_inner_box)
    if int((occ_in_torso > 127).sum()) < 35:
        return zeros

    closed = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k)),
    )
    bridge = cv2.bitwise_and(closed, occ_in_torso)
    raw_b_loc = raw_mask > 127
    occ_b_loc = occ_in_torso > 127

    row_bridge = np.zeros((h, w), dtype=np.uint8)
    for r_y in range(max(0, y0), y1 + 1):
        if not np.any(occ_b_loc[r_y]):
            continue
        r_xs = np.flatnonzero(raw_b_loc[r_y])
        if r_xs.size < 2:
            continue
        lx, rx = int(r_xs[0]), int(r_xs[-1])
        row_bridge[r_y, lx : rx + 1] = np.where(occ_b_loc[r_y, lx : rx + 1], 255, 0)

    # Also bridge horizontal occluders (e.g., forearm crossing torso horizontally)
    # strictly along interior torso columns bracketed above & below by raw garment pixels.
    col_bridge = np.zeros((h, w), dtype=np.uint8)
    max_col_gap = max(48, int(round(bh * 0.28)))
    for c_x in range(max(0, x0), x1 + 1):
        if not np.any(occ_b_loc[:, c_x]):
            continue
        c_ys = np.flatnonzero(raw_b_loc[:, c_x])
        if c_ys.size < 2:
            continue
        ty_c, by_c = int(c_ys[0]), int(c_ys[-1])
        occ_col = occ_b_loc[ty_c : by_c + 1, c_x]
        if not np.any(occ_col):
            continue
        n_c = occ_col.size
        i_c = 0
        while i_c < n_c:
            if occ_col[i_c]:
                j_c = i_c
                while j_c + 1 < n_c and occ_col[j_c + 1]:
                    j_c += 1
                run_h = j_c - i_c + 1
                if run_h <= max_col_gap and i_c > 0 and j_c < n_c - 1:
                    col_bridge[ty_c + i_c : ty_c + j_c + 1, c_x] = 255
                i_c = j_c + 1
            else:
                i_c += 1
    return cv2.bitwise_or(cv2.bitwise_or(bridge, row_bridge), col_bridge)


def analyze_target_mask(
    person_rgb: np.ndarray,
    pose: PoseResult,
    parsing: Optional[HumanParsingResult],
    garment_type: str,
    person_profile: Optional[GarmentStructureProfile] = None,
) -> TargetMaskAnalysis:
    """Decompose worn target garment mask into observed vs occluded regions & contours."""
    h, w = person_rgb.shape[:2]
    zeros = lambda: np.zeros((h, w), dtype=np.uint8)
    gt = (garment_type or "short_sleeve").lower().strip()

    if parsing is None or not parsing.available:
        empty_occ = {
            k: zeros()
            for k in (
                "arms_hands",
                "hair",
                "waistband_bottom",
                "accessories",
                "frame_border",
                "unclear_edge",
                "combined",
                "gt_excluded",
            )
        }
        return TargetMaskAnalysis(
            raw_target_mask=zeros(),
            clean_target_mask=zeros(),
            observed_valid_mask=zeros(),
            occluded_boundary_mask=zeros(),
            observed_boundary_mask=zeros(),
            occluder_masks=empty_occ,
            observed_contour_points=np.zeros((0, 2), dtype=np.float32),
            bbox=(0, 0, 0, 0),
            flags=["parsing_unavailable"],
        )

    raw_mask, sig_cc, flags = _extract_category_raw_mask(
        parsing, gt, pose, person_profile=person_profile
    )
    ys_r, xs_r = np.where(raw_mask > 127)
    if ys_r.size < 80:
        empty_occ = {
            k: zeros()
            for k in (
                "arms_hands",
                "hair",
                "waistband_bottom",
                "accessories",
                "frame_border",
                "unclear_edge",
                "combined",
                "gt_excluded",
            )
        }
        return TargetMaskAnalysis(
            raw_target_mask=raw_mask,
            clean_target_mask=raw_mask.copy(),
            observed_valid_mask=zeros(),
            occluded_boundary_mask=zeros(),
            observed_boundary_mask=zeros(),
            occluder_masks=empty_occ,
            observed_contour_points=np.zeros((0, 2), dtype=np.float32),
            bbox=(0, 0, 0, 0),
            flags=flags + ["empty_target_mask"],
        )

    x0, x1 = int(xs_r.min()), int(xs_r.max())
    y0, y1 = int(ys_r.min()), int(ys_r.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)

    # 1. Explicit occluder masks from Human Parsing
    arms_hands = parsing.get_mask("arms", "hands")
    hair = parsing.get_mask("hair")
    accessories = parsing.get_mask("bag", "scarf", "jewelry")
    if gt in PANTS_TYPES or gt == "skirt":
        # For bottom garments, an untucked top overlaps/occludes the waistband
        waistband_occ = parsing.get_mask("top", "belt")
    else:
        # For upper garments, pants/skirt/belt occlude a tucked-in hem
        waistband_occ = parsing.get_mask("pants", "skirt", "belt")

    frame_border = zeros()
    b_pad = 4
    frame_border[:b_pad, :] = 255
    frame_border[max(0, h - b_pad) :, :] = 255
    frame_border[:, :b_pad] = 255
    frame_border[:, max(0, w - b_pad) :] = 255

    # 2. Detect arm/hand occlusion on target garment
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    raw_perim = _mask_perimeter(raw_mask, thickness=3)
    raw_perim_cnt = max(1, int((raw_perim > 127).sum()))

    # Restrict arm-overlap check to arms that actually indent/cross the torso/garment body
    # (for sleeveless/short_sleeve tops, bare arms naturally exit at sleeve cuffs/armholes,
    # so we distinguish normal armhole/cuff exit from torso-crossing arm occlusion!).
    torso = pose.get_image_ordered_torso() if pose.detected else {}
    arm_pose_overlap = False
    if pose.detected and gt not in (PANTS_TYPES + ("skirt",)):
        s_l = np.array(torso["shoulder_left"], dtype=np.float32)
        s_r = np.array(torso["shoulder_right"], dtype=np.float32)
        h_l = np.array(torso["hip_left"], dtype=np.float32)
        h_r = np.array(torso["hip_right"], dtype=np.float32)
        tx_lo = min(s_l[0], h_l[0]) + 0.08 * max(1.0, float(s_r[0] - s_l[0]))
        tx_hi = max(s_r[0], h_r[0]) - 0.08 * max(1.0, float(s_r[0] - s_l[0]))
        ty_lo = min(s_l[1], s_r[1])
        ty_hi = max(h_l[1], h_r[1]) + 0.12 * max(1.0, float(h_l[1] - s_l[1]))
        for jn in ("elbow_left", "elbow_right", "wrist_left", "wrist_right"):
            jp = torso.get(jn)
            if jp is not None and (tx_lo <= jp[0] <= tx_hi) and (ty_lo <= jp[1] <= ty_hi):
                arm_pose_overlap = True
                break

    arms_dil = cv2.dilate(arms_hands, k9)
    # Interior-torso arm touch (excluding normal outer armhole/cuff exit strip)
    torso_inner_box = zeros()
    if pose.detected:
        s_l = np.array(torso["shoulder_left"], dtype=np.float32)
        s_r = np.array(torso["shoulder_right"], dtype=np.float32)
        sh_w = max(20.0, float(s_r[0] - s_l[0]))
        ix0 = max(0, int(round(s_l[0] + sh_w * 0.06)))
        ix1 = min(w, int(round(s_r[0] - sh_w * 0.06)))
        torso_inner_box[max(0, y0) : min(h, y1 + 1), ix0:ix1] = 255
    else:
        torso_inner_box[max(0, y0) : min(h, y1 + 1), x0 + int(bw * 0.18) : x1 - int(bw * 0.18)] = 255

    arms_touch_inner = (raw_perim > 127) & (arms_dil > 127) & (torso_inner_box > 127)
    arms_touch_any = (raw_perim > 127) & (arms_dil > 127)
    arm_occ_ratio = float(arms_touch_inner.sum()) / float(raw_perim_cnt)
    arm_occlusion_detected = bool(
        arm_pose_overlap
        or arm_occ_ratio >= 0.035
        or (sig_cc >= 2 and int(arms_touch_any.sum()) >= 30)
        or (
            person_profile is not None
            and "pose_arm_overlap_torso" in person_profile.occlusion_flags
        )
    )
    if arm_occlusion_detected:
        flags.append("arm_occlusion_detected")

    # 3. Detect hair occlusion along upper garment perimeter
    hair_dil = cv2.dilate(hair, k9)
    hair_touch = (raw_perim > 127) & (hair_dil > 127)
    hair_occ_ratio = float(hair_touch.sum()) / float(raw_perim_cnt)
    hair_occlusion_detected = bool(
        hair_occ_ratio >= 0.025
        or (
            person_profile is not None
            and any(
                f in person_profile.occlusion_flags
                for f in ("hair_occludes_neckline", "hair_occludes_shoulder")
            )
        )
    )
    if hair_occlusion_detected:
        flags.append("hair_occlusion_detected")

    # 4. Detect tucked-in hem ("áo sơ vin") for upper garments
    tucked_in_detected = False
    tucked_in_ratio = 0.0
    waistband_dil = cv2.dilate(waistband_occ, k11)
    if gt not in (PANTS_TYPES + ("skirt",)):
        # Inspect central bottom edge of raw_target_mask (lowest 7% of garment height,
        # central 65% of torso width) and measure how much directly borders pants/skirt/belt!
        cx_est = 0.5 * (x0 + x1)
        if pose.detected:
            cx_est = 0.5 * (torso["hip_left"][0] + torso["hip_right"][0])
            sh_w = max(25.0, float(torso["shoulder_right"][0] - torso["shoulder_left"][0]))
            hx_lo = max(0, int(round(cx_est - sh_w * 0.52)))
            hx_hi = min(w, int(round(cx_est + sh_w * 0.52)))
        else:
            hx_lo = max(0, int(round(x0 + bw * 0.20)))
            hx_hi = min(w, int(round(x1 - bw * 0.20)))

        # Per column in [hx_lo, hx_hi], inspect the bottom-most pixel of raw_mask
        bot_cols_total = 0
        bot_cols_touch_waistband = 0
        bot_ys: List[int] = []
        raw_bool = raw_mask > 127
        wb_bool = waistband_occ > 127
        for cx_i in range(hx_lo, hx_hi):
            nz = np.flatnonzero(raw_bool[:, cx_i])
            if nz.size == 0:
                continue
            by = int(nz[-1])
            bot_ys.append(by)
            bot_cols_total += 1
            # Check 1..7 px strictly below the bottom pixel of `top`
            y_check_end = min(h, by + 8)
            if y_check_end > by + 1 and np.any(wb_bool[by + 1 : y_check_end, cx_i]):
                bot_cols_touch_waistband += 1

        if bot_cols_total >= 12:
            tucked_in_ratio = float(bot_cols_touch_waistband) / float(bot_cols_total)
            med_bot_y = float(np.median(bot_ys))
            # Check vertical position vs pose hip line + waistband flatness
            # (an untucked shirt hanging over pants still touches pants at the bottom,
            # so distinguish true tucked-in / waistband-cut tops vs untucked tops!)
            if pose.detected:
                s_mid_y = 0.5 * (torso["shoulder_left"][1] + torso["shoulder_right"][1])
                h_mid_y = 0.5 * (torso["hip_left"][1] + torso["hip_right"][1])
                torso_h_pose = max(30.0, h_mid_y - s_mid_y)
                # Waistband contact + hem ends at/above hip level (<= hip + 0.06*torso_h)
                # OR belt class directly touches bottom edge -> tucked-in!
                belt_m = parsing.get_mask("belt") > 127
                belt_touch = bool(
                    np.any(
                        (cv2.dilate(belt_m.astype(np.uint8) * 255, k11) > 127)
                        & (raw_perim > 127)
                    )
                )
                # MediaPipe hip landmarks sit at the greater trochanter (lower hip joint),
                # well below the natural high waist. Untucked tops hanging over pants still
                # border pants pixels in 2D (tucked_in_ratio ~ 0.8-1.0) and typically reach
                # down to or below `h_mid_y - 0.05 * torso_h`. Truly tucked-in shirts end
                # strictly ABOVE the hip joint (<= h_mid_y - 0.08 * torso_h) against pants/skirt,
                # OR directly border a visible belt class!
                strictly_above_hip = med_bot_y <= h_mid_y - torso_h_pose * 0.08
                tucked_in_detected = bool(
                    (tucked_in_ratio >= 0.45 and strictly_above_hip)
                    or (tucked_in_ratio >= 0.35 and belt_touch)
                )
            else:
                tucked_in_detected = tucked_in_ratio >= 0.65

        if tucked_in_detected:
            flags.append("tucked_in_hem_detected")

    # 5. Frame border clipping check
    hem_border_clipped = bool(y1 >= h - 5)
    if hem_border_clipped:
        flags.append("hem_border_clipped")

    # 6. Build combined occluder mask & occluded boundary mask
    acc_dil = cv2.dilate(accessories, k9)
    border_dil = cv2.dilate(frame_border, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Waistband occludes the bottom boundary ONLY when tucked-in (or top overlaps pants waist)
    wb_occ_dil = waistband_dil if (tucked_in_detected or gt in (PANTS_TYPES + ("skirt",))) else zeros()
    # Arms/hands occlude interior garment boundaries (and wherever arms cross torso)
    arm_occ_boundary = arms_dil if arm_occlusion_detected else (arms_dil & torso_inner_box)

    structural_occluders = cv2.bitwise_or(
        cv2.bitwise_or(arm_occ_boundary, hair_dil),
        cv2.bitwise_or(cv2.bitwise_or(acc_dil, wb_occ_dil), border_dil),
    )

    # 7. Unclear / low-contrast boundary detection (on non-occluded edges!)
    unclear_edge, clarity_score = _compute_boundary_contrast_map(
        person_rgb, raw_mask, exclude_u8=structural_occluders
    )
    unclear_ratio = float((unclear_edge > 127).sum()) / float(raw_perim_cnt)
    unclear_boundary_detected = bool(unclear_ratio >= 0.14 or clarity_score < 0.36)
    if unclear_boundary_detected:
        flags.append("unclear_boundary_detected")

    # Dilate unclear_edge slightly so neighboring low-contrast pixels cannot leak into GT
    unclear_dil = cv2.dilate(unclear_edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # When nearly the entire garment boundary is low-contrast against background (clarity < 0.22),
    # bare arm-exit strips are not standalone reliable silhouette GT either.
    severe_unclear_occ = arms_dil if (unclear_boundary_detected and clarity_score < 0.22) else zeros()

    occluded_boundary = cv2.bitwise_and(
        raw_perim,
        cv2.bitwise_or(
            cv2.bitwise_or(structural_occluders, unclear_dil),
            severe_unclear_occ,
        ),
    )
    observed_boundary = cv2.subtract(raw_perim, occluded_boundary)

    # Strictly unoccluded GT-excluded mask & valid region:
    # NEVER include occluded pixels, arm/hair/waistband/accessory occluders,
    # frame borders, or unclear/low-contrast boundary strips in GT!
    occ_strip = cv2.dilate(occluded_boundary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    gt_excluded = cv2.bitwise_or(
        cv2.bitwise_or(
            cv2.bitwise_or(arms_hands, hair),
            cv2.bitwise_or(accessories, wb_occ_dil),
        ),
        cv2.bitwise_or(
            cv2.bitwise_or(border_dil, unclear_dil),
            occ_strip,
        ),
    )
    observed_valid_mask = cv2.subtract(raw_mask, gt_excluded)

    # Clean mask for geometric contour continuity: safely bridge narrow interior torso
    # splits caused by crossing arms or draped hair ONLY inside `torso_inner_box`,
    # without EVER adding those bridged pixels to `observed_valid_mask` or `observed_boundary`!
    clean_mask = raw_mask.copy()

    if arm_occlusion_detected:
        clean_mask = cv2.bitwise_or(
            clean_mask,
            bridge_interior_occluder(
                raw_mask=raw_mask,
                occ_mask_u8=arms_hands,
                torso_inner_box=torso_inner_box,
                bbox=(x0, y0, bw, bh),
                morph_k=21,
            ),
        )
    if hair_occlusion_detected and gt not in (PANTS_TYPES + ("skirt",)):
        # Bridge hair strands draped vertically down the chest (e.g. long hair splitting upper chest)
        # ONLY below the collar apex region (y >= y0 + 0.16 * bh) so neckline cutout stays open!
        hair_torso = hair.copy()
        hair_cut_y = min(h, y0 + int(round(bh * 0.16)))
        hair_torso[:hair_cut_y, :] = 0
        clean_mask = cv2.bitwise_or(
            clean_mask,
            bridge_interior_occluder(
                raw_mask=raw_mask,
                occ_mask_u8=hair_torso,
                torso_inner_box=torso_inner_box,
                bbox=(x0, y0, bw, bh),
                morph_k=17,
            ),
        )

    oy, ox = np.where(observed_boundary > 127)
    obs_pts = (
        np.stack([ox.astype(np.float32), oy.astype(np.float32)], axis=-1)
        if oy.size > 0
        else np.zeros((0, 2), dtype=np.float32)
    )

    combined_occ = cv2.bitwise_or(
        cv2.bitwise_or(arms_hands, hair),
        cv2.bitwise_or(accessories, wb_occ_dil),
    )

    return TargetMaskAnalysis(
        raw_target_mask=raw_mask,
        clean_target_mask=clean_mask,
        observed_valid_mask=observed_valid_mask,
        occluded_boundary_mask=occluded_boundary,
        observed_boundary_mask=observed_boundary,
        occluder_masks={
            "arms_hands": arms_hands,
            "hair": hair,
            "waistband_bottom": wb_occ_dil,
            "accessories": accessories,
            "frame_border": frame_border,
            "unclear_edge": unclear_edge,
            "combined": combined_occ,
            "gt_excluded": gt_excluded,
        },
        observed_contour_points=obs_pts,
        bbox=(x0, y0, bw, bh),
        tucked_in_detected=tucked_in_detected,
        tucked_in_ratio=tucked_in_ratio,
        arm_occlusion_detected=arm_occlusion_detected,
        arm_occlusion_ratio=arm_occ_ratio,
        hair_occlusion_detected=hair_occlusion_detected,
        hair_occlusion_ratio=hair_occ_ratio,
        unclear_boundary_detected=unclear_boundary_detected,
        boundary_clarity_score=clarity_score,
        hem_border_clipped=hem_border_clipped,
        split_components_count=sig_cc,
        flags=flags,
    )


# =============================================================================
# Source Garment Geometry Extraction (Product Branch)
# =============================================================================
def extract_source_geometry(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_type: str,
    product_profile: Optional[GarmentStructureProfile] = None,
) -> SourceGeometryResult:
    """Extract source garment mask contour and semantic landmarks with provenance."""
    gt = (garment_type or "short_sleeve").lower().strip()
    binary = ((garment_mask > 127).astype(np.uint8)) * 255
    if gt == "sleeveless":
        # Isolate small lateral lobes attached by a thin segmentation bridge.
        # Keep the original neckline and hem pixels.
        x, y, w, h = cv2.boundingRect(binary)
        radius = max(2, round(.024 * h))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        core = cv2.erode(binary, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(core)
        if n > 1:
            main = 1 + int(stats[1:, 4].argmax())
            support = cv2.dilate((labels == main).astype(np.uint8), kernel)
            count, islands, boxes, _ = cv2.connectedComponentsWithStats(
                ((binary > 0) & (support == 0)).astype(np.uint8))
            for i in range(1, count):
                bx, by, bw, bh, area = boxes[i]
                if (y + .08*h < by and by + bh < y + .4*h
                        and (bx+bw < x+.24*w or bx > x+.76*w)
                        and .002*w*h < area < .025*w*h):
                    binary[islands == i] = 0
    pts_dict, bbox = detect_garment_landmarks_v2(binary, garment_type=gt)
    repaired = set()
    if gt == "long_sleeve":
        # A scalloped hem can split the last row into narrow islands. Follow
        # the waist down to the last supported torso row before that split.
        x, y, width, height = cv2.boundingRect(binary)
        for side, sign in (("left", -1), ("right", 1)):
            wx, wy = pts_dict["waist_" + side]
            hx, hy = pts_dict["hem_" + side]
            if sign * (wx - hx) <= .07 * width:
                continue
            cx = int((pts_dict["waist_left"][0] + pts_dict["waist_right"][0]) / 2)
            inner = pts_dict["cuff_inner_" + side][0]
            if 0 < sign * (inner - wx) < .05 * width and binary[int(hy), int(wx)]:
                pts_dict["hem_" + side] = (float(wx), hy)
                repaired.add("hem_" + side)
                continue
            for row in range(int(hy), max(int(wy), int(hy - .12 * height)), -1):
                span = _central_row_span(binary, row, cx)
                if span and abs(span[int(sign > 0)] - wx) < .045 * width:
                    pts_dict["hem_" + side] = (float(span[int(sign > 0)]), float(row))
                    break
        left, right = (pts_dict["hem_" + side][0] for side in ("left", "right"))
        for i, key in enumerate(("hem_mid_left", "hem_center", "hem_mid_right"), 1):
            px, py = pts_dict[key]
            tx = round(left + i * (right - left) / 4)
            if abs(tx - px) > .02 * width:
                bottom = _col_bottom(binary, tx, int(py - .1 * height), y + height - 1)
                if bottom is not None:
                    pts_dict[key] = (float(tx), float(bottom))
        # Limit extrapolation beyond the actual sleeve at the elbow and cuff.
        for side, sign in (("left", -1), ("right", 1)):
            for joint in ("elbow", "cuff"):
                name = joint + "_outer_" + side
                px, py = pts_dict[name]
                xs = np.flatnonzero(binary[int(py)])
                if joint == "cuff" and not binary[int(py), int(px)]:
                    inner = pts_dict["cuff_inner_" + side][0]
                    for row in range(int(py), max(0, int(py - .08 * height)), -1):
                        support = np.flatnonzero(binary[row])
                        if len(support):
                            edge = support[-1 if sign > 0 else 0]
                            if sign * (edge - inner) > .065 * width and binary[row, int(inner)]:
                                pts_dict[name] = (float(edge), float(row))
                                pts_dict["cuff_inner_" + side] = (inner, float(row))
                                repaired.add("cuff_inner_" + side)
                                break
                    continue
                if len(xs):
                    edge = xs[-1 if sign > 0 else 0]
                    inner = pts_dict[joint + "_inner_" + side][0]
                    if sign * (px - edge) > .03 * width and sign * (edge - inner) > .05 * width:
                        pts_dict[name] = (float(edge), py)
    structural = set()
    if gt == "sleeveless":
        # Recover a missing corner only when faint foreground continues
        # across the mirrored hem and differs from the image border.
        wl, wr = (pts_dict["waist_" + side][0] for side in ("left", "right"))
        span = wr - wl
        gray = cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2GRAY)
        for side, peer, sign in (("left", "right", -1), ("right", "left", 1)):
            hx, hy = pts_dict["hem_" + side]
            ox, oy = pts_dict["hem_" + peer]
            tx, ty = round(wl + wr - ox), round(oy)
            if span > 20 and .15*span < sign*(tx-hx) < .4*span and 5 < tx < gray.shape[1]-5 and ty >= 8:
                strip = gray[ty-8:ty, min(tx,round(hx)):max(tx,round(hx))]
                bg = np.median(gray[ty-8:ty, :4] if sign < 0 else gray[ty-8:ty, -4:])
                if bg > 220 and strip.size and np.median(strip) <= bg-2 and np.mean(strip < bg) > .7:
                    pts_dict["hem_" + side] = (float(tx), float(ty))
                    structural.add("hem_" + side)
                    a, b = pts_dict["hem_left"], pts_dict["hem_right"]
                    for i, key in enumerate(("hem_mid_left", "hem_center", "hem_mid_right"), 1):
                        pts_dict[key] = tuple(u+(v-u)*i/4 for u, v in zip(a, b))
                        structural.add(key)

        # An asymmetric interior neckline may follow the back panel.
        # Seek a coherent transition from neutral lining to coloured fabric.
        lx, ly = pts_dict["collar_left_peak"]
        rx, ry = pts_dict["collar_right_peak"]
        width = rx-lx
        if width > 30 and abs(pts_dict["collar_left"][1]-pts_dict["collar_right"][1]) > .15*width:
            sat = cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
            curve = {}
            for key in ("collar_left", "collar_center", "collar_right"):
                px, _ = pts_dict[key]
                start = round(max(ly,ry)+.18*width)
                band = sat[start:round(start+.65*width), max(0,round(px)-5):round(px)+6]
                if band.size and len(band)>12:
                    scores = np.median(band, axis=1)
                    jumps = scores[8:] - scores[:-8]
                    j = int(np.argmax(jumps))
                    if jumps[j]>65 and scores[j]<55:
                        curve[key] = (px, float(start+j+4))
            if len(curve)==3 and all(0 <= curve["collar_center"][1]-curve[key][1] < .2*width
                                     for key in ("collar_left", "collar_right")):
                pts_dict.update(curve)
                structural.update(curve)
    outer_contour = _extract_main_outer_contour(binary)

    unclear_edge, clarity_score = _compute_boundary_contrast_map(garment_rgb, binary)
    flags: List[str] = []
    if product_profile is not None:
        flags.extend(product_profile.occlusion_flags)
    if clarity_score < 0.35:
        flags.append("source_low_contrast_boundary")

    tucked_sleeves = "tucked_sleeves_detected" in flags
    low_contrast_collar = "low_contrast_collar_edge" in flags

    specs = get_schema(gt)
    landmarks: Dict[str, SemanticLandmarkPoint] = {}
    for sp in specs:
        px, py = pts_dict[sp.id]
        dist = _nearest_point_distance(outer_contour, px, py)
        status = "observed"
        reason = ""
        conf = 0.92

        # Flag source landmarks that are inferred (e.g. tucked-sleeve crease or low-contrast collar)
        if tucked_sleeves and (
            sp.region in ("armpit", "sleeve_left", "sleeve_right")
            or (dist is not None and dist > 10.0)
        ):
            status = "inferred"
            reason = "sleeve_merged_with_torso"
            conf = 0.65
        elif low_contrast_collar and sp.region == "collar" and _point_near_mask(unclear_edge, px, py, radius=6):
            status = "inferred"
            reason = "unclear_boundary"
            conf = 0.62
        elif dist is not None and dist > 12.0:
            status = "inferred"
            reason = "contour_offset_estimated"
            conf = 0.70

        if sp.id in structural:
            status, reason, conf = "inferred", "structural_estimate", 0.60
        if sp.id in repaired:
            status, reason, conf = "inferred", "sleeve_merged_with_torso", 0.60
        landmarks[sp.id] = SemanticLandmarkPoint(
            name=sp.id,
            region=sp.region,
            x=float(px),
            y=float(py),
            status=status,
            confidence=conf,
            occlusion_reason=reason,
            is_ground_truth_valid=(status == "observed" and reason == ""),
            boundary_dist_px=dist if status == "observed" else None,
        )

    crosses = _check_polygon_self_intersections(pts_dict, gt, prefix="source")
    contour_keys = [k for k in get_contour_order(gt) if k in pts_dict]
    sem_poly = np.array([pts_dict[k] for k in contour_keys], dtype=np.float32)

    errors: List[str] = []
    if crosses:
        errors.append(f"source_self_intersections:{len(crosses)}")
    obs_cnt = sum(1 for lm in landmarks.values() if lm.status == "observed")
    inf_cnt = sum(1 for lm in landmarks.values() if lm.status == "inferred")
    gt_cnt = sum(1 for lm in landmarks.values() if lm.is_ground_truth_valid)

    return SourceGeometryResult(
        garment_type=gt,
        mask=binary,
        outer_contour=outer_contour,
        semantic_polygon=sem_poly,
        landmarks=landmarks,
        points_dict=pts_dict,
        bbox=bbox,
        observed_count=obs_cnt,
        inferred_count=inf_cnt,
        ground_truth_valid_count=gt_cnt,
        valid_topology=(len(crosses) == 0),
        self_intersections=crosses,
        flags=sorted(set(flags)),
        errors=errors,
    )


# =============================================================================
# Pose-Guided, Occlusion-Aware Target Semantic Landmark Extraction
# =============================================================================
def _check_point_occlusion(
    x: float,
    y: float,
    region: str,
    analysis: TargetMaskAnalysis,
    radius: int = 7,
) -> Tuple[str, float]:
    """Check whether a candidate target point sits on an occluded or unclear edge.

    Returns (occlusion_reason, confidence_penalty). Empty string means clean observed!
    """
    h, w = analysis.raw_target_mask.shape[:2]
    if x <= 4.0 or x >= w - 5.0 or y <= 4.0 or y >= h - 5.0:
        return "border_clipped", 0.35

    occ = analysis.occluder_masks
    if region in ("collar", "shoulder", "armpit", "side_left", "side_right") and _point_near_mask(
        occ["hair"], x, y, radius=radius
    ):
        return "hair_occluded", 0.30
    if _point_near_mask(occ["accessories"], x, y, radius=radius):
        return "accessory_occluded", 0.30
    if region == "hem" and analysis.tucked_in_detected:
        return "tucked_in_waistband", 0.28
    if region in ("side_left", "side_right", "waist", "hem", "armpit", "hip"):
        if _point_near_mask(occ["arms_hands"], x, y, radius=radius):
            return "arm_occluded", 0.32
    elif region in ("sleeve_left", "sleeve_right"):
        # Bare arms exit short sleeves naturally, so allow sleeve cuffs immediately adjacent
        # to bare arms, but NEVER mark a landmark as observed GT if it sits directly on an arm pixel!
        if _point_near_mask(occ["arms_hands"], x, y, radius=0):
            return "arm_occluded", 0.28
    unc_mask = occ["unclear_edge"]
    if analysis.unclear_boundary_detected or analysis.boundary_clarity_score < 0.60:
        if _point_near_mask(unc_mask, x, y, radius=max(5, radius)):
            return "unclear_boundary", 0.22
    else:
        if _point_near_mask(unc_mask, x, y, radius=2):
            return "unclear_boundary", 0.22
        xi_u, yi_u = int(round(x)), int(round(y))
        r_u = max(5, radius)
        ux0, ux1 = max(0, xi_u - r_u), min(w, xi_u + r_u + 1)
        uy0, uy1 = max(0, yi_u - r_u), min(h, yi_u + r_u + 1)
        if ux1 > ux0 and uy1 > uy0 and int((unc_mask[uy0:uy1, ux0:ux1] > 127).sum()) >= 5:
            return "unclear_boundary", 0.22
    if analysis.unclear_boundary_detected and analysis.boundary_clarity_score < 0.22:
        if _point_near_mask(occ["arms_hands"], x, y, radius=radius + 2):
            return "unclear_boundary", 0.28
    if occ["gt_excluded"][round(float(y)), round(float(x))] > 127:
        return "gt_excluded_boundary", 0.30
    return "", 0.0


def _torso_edge_at_y(
    y: float,
    torso_chain: Sequence[Tuple[float, float]],
) -> float:
    """Piecewise-linear torso side X at row `y` (clamped at ends, NEVER extrapolated!)."""
    if not torso_chain:
        return 0.0
    if y <= torso_chain[0][1]:
        return float(torso_chain[0][0])
    if y >= torso_chain[-1][1]:
        return float(torso_chain[-1][0])
    for i in range(len(torso_chain) - 1):
        x0, y0 = torso_chain[i]
        x1, y1 = torso_chain[i + 1]
        if y0 <= y <= y1:
            if abs(y1 - y0) < 1e-4:
                return float(x1)
            t = (y - y0) / (y1 - y0)
            return float(x0 + t * (x1 - x0))
    return float(torso_chain[-1][0])


def _trace_pose_arm_sleeve(
    raw_mask: np.ndarray,
    arms_hands: np.ndarray,
    side: str,
    s_pt: np.ndarray,
    e_pt: np.ndarray,
    w_pt: np.ndarray,
    armpit_pt: Tuple[float, float],
    shoulder_pt: Tuple[float, float],
    garment_type: str,
    torso_chain: Sequence[Tuple[float, float]],
    sh_w: float,
    vis_elbow: float,
    vis_wrist: float,
    u_x: np.ndarray,
    u_y: np.ndarray,
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[str, str, float]]]:
    """Trace short/long sleeve landmarks tightly along MediaPipe Pose arm bones on target mask.

    Uses piecewise-linear `torso_chain` (NEVER global bounding-box min/max or infinite
    ray extrapolation) so observed and inferred sleeves remain closely aligned to the arm.
    """
    h, w = raw_mask.shape[:2]
    raw_b = raw_mask > 127
    arm_b = arms_hands > 127
    is_left = (side == "left")
    sign = -1.0 if is_left else 1.0
    gap = max(3.5, sh_w * 0.025)

    def _unit(a: np.ndarray, b: np.ndarray, fallback: np.ndarray) -> Tuple[np.ndarray, float]:
        v = b - a
        ln = float(np.linalg.norm(v))
        if ln < 8.0:
            n = fallback / max(1e-6, float(np.linalg.norm(fallback)))
            return n, sh_w * 0.75
        return v / ln, ln

    u_ua, len_ua = _unit(s_pt, e_pt, sign * 0.25 * u_x + 0.96 * u_y)
    u_fa, len_fa = _unit(e_pt, w_pt, u_ua)

    def _outward_n(u_dir: np.ndarray) -> np.ndarray:
        n1 = np.array([-u_dir[1], u_dir[0]], dtype=np.float32)
        desired = sign * u_x
        return n1 if float(np.dot(n1, desired)) >= 0.0 else -n1

    n_ua = _outward_n(u_ua)
    n_fa = _outward_n(u_fa)

    def _measure_slice(
        center: np.ndarray,
        n_out: np.ndarray,
        max_out: float,
        max_in: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool, bool]:
        """Cast a 1D cross-section across `center` along `n_out` strictly outside `torso_chain`.

        Uses ONLY the contiguous foreground run closest to the arm bone (`s_off = 0`),
        setting `inner_truncated_by_torso=True` ONLY when that sleeve run directly touches
        the torso boundary with no background gap.

        Returns (out_pt, in_pt, found_slice, inner_truncated_by_torso).
        """
        s_vals = np.linspace(-max_in, max_out, 55)
        n_s = len(s_vals)
        in_fg = np.zeros(n_s, dtype=bool)
        at_torso_wall = np.zeros(n_s, dtype=bool)
        for idx_s, s_off in enumerate(s_vals):
            p = center + n_out * float(s_off)
            px, py = int(round(p[0])), int(round(p[1]))
            if not (0 <= px < w and 0 <= py < h):
                continue
            tx = _torso_edge_at_y(float(py), torso_chain)
            if (is_left and px >= tx - 2.0) or ((not is_left) and px <= tx + 2.0):
                if raw_b[py, px]:
                    at_torso_wall[idx_s] = True
                continue
            if raw_b[py, px]:
                in_fg[idx_s] = True

        # Extract contiguous sleeve foreground runs along s_vals
        runs: List[Tuple[int, int]] = []
        i_cur = 0
        while i_cur < n_s:
            if in_fg[i_cur]:
                j_cur = i_cur
                while j_cur + 1 < n_s and in_fg[j_cur + 1]:
                    j_cur += 1
                if (j_cur - i_cur + 1) >= 3:
                    runs.append((i_cur, j_cur))
                i_cur = j_cur + 1
            else:
                i_cur += 1

        if not runs:
            return None, None, False, bool(np.any(at_torso_wall))

        # Pick the contiguous run closest to arm bone center (s_off = 0)
        def _run_dist_to_bone(r: Tuple[int, int]) -> float:
            s_lo, s_hi = float(s_vals[r[0]]), float(s_vals[r[1]])
            if s_lo <= 0.0 <= s_hi:
                return 0.0
            return min(abs(s_lo), abs(s_hi))

        best_run = min(runs, key=_run_dist_to_bone)
        if _run_dist_to_bone(best_run) > max(14.0, sh_w * 0.16):
            return None, None, False, False

        r0, r1 = best_run
        hit_inner_wall = bool(r0 > 0 and at_torso_wall[r0 - 1])
        out_pt = center + n_out * float(s_vals[r1])
        in_pt = center + n_out * float(s_vals[r0])
        return out_pt, in_pt, True, hit_inner_wall

    pts: Dict[str, Tuple[float, float]] = {}
    meta: Dict[str, Tuple[str, str, float]] = {}

    tx_at_elbow = _torso_edge_at_y(float(e_pt[1]), torso_chain)
    tx_at_wrist = _torso_edge_at_y(float(w_pt[1]), torso_chain)
    elbow_crosses_torso = (e_pt[0] > tx_at_elbow - 2.0) if is_left else (e_pt[0] < tx_at_elbow + 2.0)
    wrist_crosses_torso = (w_pt[0] > tx_at_wrist - 2.0) if is_left else (w_pt[0] < tx_at_wrist + 2.0)

    if garment_type == "long_sleeve":
        min_sl_w = max(9.0, sh_w * 0.085)
        # 1. Elbow cross-section tightly anchored to pose elbow
        el_center = e_pt.copy()
        if elbow_crosses_torso or vis_elbow < 0.45:
            el_y = max(armpit_pt[1] + max(18.0, sh_w * 0.18), float(e_pt[1]))
            tx_el = _torso_edge_at_y(el_y, torso_chain)
            el_in_x = tx_el + sign * gap
            el_out_x = el_in_x + sign * max(13.0, sh_w * 0.16)
            pts[f"elbow_outer_{side}"] = (float(el_out_x), float(el_y))
            pts[f"elbow_inner_{side}"] = (float(el_in_x), float(el_y))
            reason = "arm_occluded" if elbow_crosses_torso else "pose_inferred"
            meta[f"elbow_outer_{side}"] = ("inferred", reason, 0.56)
            meta[f"elbow_inner_{side}"] = ("inferred", reason, 0.56)
        else:
            n_el = _outward_n(0.5 * (u_ua + u_fa))
            eo, ei, ok, hit_wall = _measure_slice(el_center, n_el, sh_w * 0.28, sh_w * 0.24)
            if ok and eo is not None and ei is not None and float(np.linalg.norm(eo - ei)) >= min_sl_w:
                pts[f"elbow_outer_{side}"] = (float(eo[0]), float(eo[1]))
                pts[f"elbow_inner_{side}"] = (float(ei[0]), float(ei[1]))
                meta[f"elbow_outer_{side}"] = ("observed", "", 0.88)
                meta[f"elbow_inner_{side}"] = (
                    ("inferred", "sleeve_merged_with_torso", 0.65) if hit_wall else ("observed", "", 0.85)
                )
            else:
                el_half = max(9.0, sh_w * 0.10)
                eo = el_center + n_el * el_half
                ei = el_center - n_el * el_half
                pts[f"elbow_outer_{side}"] = (float(eo[0]), float(eo[1]))
                pts[f"elbow_inner_{side}"] = (float(ei[0]), float(ei[1]))
                meta[f"elbow_outer_{side}"] = ("inferred", "sleeve_merged_with_torso", 0.62)
                meta[f"elbow_inner_{side}"] = ("inferred", "sleeve_merged_with_torso", 0.60)

        # 2. Wrist / cuff cross-section: walk along elbow -> wrist to find exact sleeve end
        if wrist_crosses_torso or vis_wrist < 0.40:
            el_o = pts[f"elbow_outer_{side}"]
            cuff_y = min(float(h - 6), max(el_o[1] + max(22.0, len_fa * 0.72), float(w_pt[1])))
            tx_cu = _torso_edge_at_y(cuff_y, torso_chain)
            c_in_x = tx_cu + sign * gap
            c_out_x = c_in_x + sign * max(11.0, sh_w * 0.14)
            pts[f"cuff_outer_{side}"] = (float(c_out_x), float(cuff_y))
            pts[f"cuff_inner_{side}"] = (float(c_in_x), float(cuff_y))
            reason = "arm_occluded" if wrist_crosses_torso else "pose_inferred"
            meta[f"cuff_outer_{side}"] = ("inferred", reason, 0.54)
            meta[f"cuff_inner_{side}"] = ("inferred", reason, 0.54)
        else:
            best_t = None
            for t in np.linspace(0.25, 1.02, 24):
                p = e_pt + float(t) * (w_pt - e_pt)
                px, py = int(round(p[0])), int(round(p[1]))
                if 0 <= px < w and 0 <= py < h and raw_b[py, px]:
                    best_t = float(t)
            cuff_t = best_t if best_t is not None else 0.88
            cuff_center = e_pt + cuff_t * (w_pt - e_pt)
            co, ci, ok, hit_wall = _measure_slice(cuff_center, n_fa, sh_w * 0.26, sh_w * 0.22)
            if ok and co is not None and ci is not None and float(np.linalg.norm(co - ci)) >= max(8.0, sh_w * 0.075):
                pts[f"cuff_outer_{side}"] = (float(co[0]), float(co[1]))
                pts[f"cuff_inner_{side}"] = (float(ci[0]), float(ci[1]))
                clipped = (co[1] >= h - 5 or ci[1] >= h - 5 or co[0] <= 4 or co[0] >= w - 5)
                if clipped:
                    meta[f"cuff_outer_{side}"] = ("inferred", "border_clipped", 0.58)
                    meta[f"cuff_inner_{side}"] = ("inferred", "border_clipped", 0.58)
                else:
                    meta[f"cuff_outer_{side}"] = ("observed", "", 0.88)
                    meta[f"cuff_inner_{side}"] = (
                        ("inferred", "sleeve_merged_with_torso", 0.65) if hit_wall else ("observed", "", 0.85)
                    )
            else:
                c_half = max(8.0, sh_w * 0.09)
                co = cuff_center + n_fa * c_half
                ci = cuff_center - n_fa * c_half
                pts[f"cuff_outer_{side}"] = (float(co[0]), float(co[1]))
                pts[f"cuff_inner_{side}"] = (float(ci[0]), float(ci[1]))
                meta[f"cuff_outer_{side}"] = ("inferred", "pose_inferred", 0.58)
                meta[f"cuff_inner_{side}"] = ("inferred", "pose_inferred", 0.58)

        # Guarantee vertical sleeve ordering (and downgrade provenance if clamped >3.5px!)
        sh_y = float(shoulder_pt[1])
        ap_y = float(armpit_pt[1])
        el_o = list(pts[f"elbow_outer_{side}"])
        el_i = list(pts[f"elbow_inner_{side}"])
        if not wrist_crosses_torso and vis_wrist >= 0.40 and len_fa > 30:
            # Trace the distal contour across parallel forearm rays. A single
            # transverse slice truncates oblique cuffs at the first corner.
            radius = int(sh_w * 0.22)
            offsets = np.arange(-radius, radius + 1)
            steps = np.arange(int(len_fa * .55), int(len_fa * 1.38))
            grid = e_pt + offsets[:, None, None] * n_fa + steps[:, None] * u_fa
            xx, yy = np.rint(grid).astype(int).transpose(2, 0, 1)
            inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            fabric = inside & raw_b[yy.clip(0, h-1), xx.clip(0, w-1)]
            # Require continuous fabric before the edge and clear space after it.
            ends = fabric[:, :-5] & fabric[:, 1:-4] & fabric[:, 2:-3]
            ends &= ~fabric[:, 3:-2] & ~fabric[:, 4:-1] & ~fabric[:, 5:] & inside[:, 5:]
            rows = np.flatnonzero(ends.any(axis=1))
            cols = ends[rows].argmax(axis=1) + 2
            near = np.abs(steps[cols] - len_fa) < .32 * len_fa
            rows, cols = rows[near], cols[near]
            runs = np.split(np.arange(len(rows)), np.flatnonzero(
                (np.diff(rows) > 2) | (np.abs(np.diff(cols)) > 5)) + 1)
            for run in sorted(runs, key=lambda r: min(abs(rows[r]-radius), default=radius)):
                if len(run) < max(8, .055 * sh_w):
                    continue
                lo, hi = rows[run[0]], rows[run[-1]]
                if lo > radius * 1.35 or hi < radius * .65 or hi-lo > .38 * sh_w:
                    continue
                mid = grid[rows[run[[0, -1]]], cols[run[[0, -1]]]].mean(axis=0)
                excess = max(0., float((mid - w_pt) @ u_fa) - .09 * sh_w)
                for edge, j in (("outer", run[-1]), ("inner", run[0])):
                    key = f"cuff_{edge}_{side}"
                    point = grid[rows[j], cols[j]]
                    if (lo == 0 or hi == 2 * radius or len(run) < hi-lo+1
                            or not lo < radius < hi or len(run) < .075 * sh_w):
                        meta[key] = ("inferred", "partial_cuff", .55)
                    if excess:
                        point = point - excess * u_fa
                        meta[key] = ("inferred", "pose_limited", .55)
                    pts[key] = tuple(map(float, point))
                break
            else:
                for edge in ("outer", "inner"):
                    meta[f"cuff_{edge}_{side}"] = ("inferred", "weak_cuff", .55)
        cu_o = list(pts[f"cuff_outer_{side}"])
        cu_i = list(pts[f"cuff_inner_{side}"])

        el_min_y = max(sh_y + max(20.0, sh_w * 0.20), ap_y + max(18.0, sh_w * 0.18))
        if el_o[1] < el_min_y:
            if el_min_y - el_o[1] > 3.5 and meta[f"elbow_outer_{side}"][0] == "observed":
                meta[f"elbow_outer_{side}"] = ("inferred", "topology_adjusted", 0.58)
            el_o[1] = el_min_y
        if el_i[1] < el_min_y:
            if el_min_y - el_i[1] > 3.5 and meta[f"elbow_inner_{side}"][0] == "observed":
                meta[f"elbow_inner_{side}"] = ("inferred", "topology_adjusted", 0.58)
            el_i[1] = el_min_y
        cu_min_y = max(el_o[1], el_i[1]) + max(18.0, sh_w * 0.18)
        if cu_o[1] < cu_min_y:
            new_y = min(float(h - 4), cu_min_y)
            if new_y - cu_o[1] > 3.5 and meta[f"cuff_outer_{side}"][0] == "observed":
                meta[f"cuff_outer_{side}"] = ("inferred", "topology_adjusted", 0.58)
            cu_o[1] = new_y
        if cu_i[1] < cu_min_y:
            new_y = min(float(h - 4), cu_min_y)
            if new_y - cu_i[1] > 3.5 and meta[f"cuff_inner_{side}"][0] == "observed":
                meta[f"cuff_inner_{side}"] = ("inferred", "topology_adjusted", 0.58)
            cu_i[1] = new_y
        pts[f"elbow_outer_{side}"] = (el_o[0], el_o[1])
        pts[f"elbow_inner_{side}"] = (el_i[0], el_i[1])
        pts[f"cuff_outer_{side}"] = (cu_o[0], cu_o[1])
        pts[f"cuff_inner_{side}"] = (cu_i[0], cu_i[1])
        return pts, meta

    # Short sleeve / dress sleeve: walk along s_pt -> e_pt to find where garment ends & bare arm starts
    best_t = None
    for t in np.linspace(0.15, 0.98, 40):
        p = s_pt + float(t) * (e_pt - s_pt)
        px, py = int(round(p[0])), int(round(p[1]))
        if 0 <= px < w and 0 <= py < h:
            if raw_b[py, px]:
                best_t = float(t)
            elif best_t is not None and arm_b[py, px]:
                break

    if best_t is not None and not elbow_crosses_torso and vis_elbow >= 0.40:
        # Probe tightly near the actual cuff end (avoid pulling cuff upward by large fixed backoff)
        co = ci = None
        ok = False
        hit_wall = False
        for dt_back in (0.0, 0.02, 0.04, 0.07):
            cuff_center = s_pt + max(0.24, best_t - dt_back) * (e_pt - s_pt)
            co_c, ci_c, ok_c, hw_c = _measure_slice(cuff_center, n_ua, sh_w * 0.36, sh_w * 0.28)
            if ok_c and co_c is not None and ci_c is not None and float(np.linalg.norm(co_c - ci_c)) >= max(10.0, sh_w * 0.11):
                co, ci, ok, hit_wall = co_c, ci_c, True, hw_c
                break

        if ok and co is not None and ci is not None:
            # Refine outer & inner cuff corners forward along the sleeve boundary to the actual
            # cuff hem (so neither point sits high inside the sleeve OR drifts downward onto bare arm!).
            def _walk_to_cuff_edge(start_pt: np.ndarray, max_steps: int = 18) -> np.ndarray:
                cur = start_pt.astype(np.float32).copy()
                last_fg = cur.copy()
                for step in range(1, max_steps + 1):
                    cand = start_pt + u_ua * float(step)
                    cx_i, cy_i = int(round(cand[0])), int(round(cand[1]))
                    if not (0 <= cx_i < w and 0 <= cy_i < h):
                        break
                    tx_c = _torso_edge_at_y(float(cy_i), torso_chain)
                    if (is_left and cx_i >= tx_c - 2.0) or ((not is_left) and cx_i <= tx_c + 2.0):
                        break
                    if raw_b[cy_i, cx_i]:
                        last_fg = cand.astype(np.float32)
                    else:
                        # Follow angled outer sleeve boundary (e.g. tapered short sleeve cuff)
                        found_lat = False
                        for lat in (-1.0, 1.0, -2.0, 2.0, -3.0, 3.0):
                            cand2 = cand + n_ua * lat
                            lx_i, ly_i = int(round(cand2[0])), int(round(cand2[1]))
                            if 0 <= lx_i < w and 0 <= ly_i < h and raw_b[ly_i, lx_i]:
                                tx2 = _torso_edge_at_y(float(ly_i), torso_chain)
                                if (is_left and lx_i < tx2 - 2.0) or ((not is_left) and lx_i > tx2 + 2.0):
                                    last_fg = cand2.astype(np.float32)
                                    # Keep stepping from the newly found edge point!
                                    start_pt = last_fg - u_ua * float(step)
                                    found_lat = True
                                    break
                        if not found_lat:
                            break
                return last_fg

            co_ref = _walk_to_cuff_edge(co, max_steps=max(14, int(round(sh_w * 0.14))))
            # Locate true lower-outer short-sleeve cuff corner along the contiguous outer
            # sleeve boundary (captures flared/boxy/angled short sleeves whose outer cuff
            # tip sits slightly above the inner arm-exit row, e.g. 00013_00 & viton_00009).
            y_c_lo = int(
                np.clip(
                    round(max(shoulder_pt[1] + max(14.0, sh_w * 0.14), min(float(co_ref[1]), armpit_pt[1]) - max(22.0, sh_w * 0.16))),
                    0,
                    h - 1,
                )
            )
            y_c_hi = int(
                np.clip(
                    round(max(float(co_ref[1]), armpit_pt[1]) + max(8.0, sh_w * 0.06)),
                    y_c_lo,
                    h - 1,
                )
            )
            best_co_score = sign * float(co_ref[0]) + 1.15 * float(co_ref[1])
            best_co_pt = (float(co_ref[0]), float(co_ref[1]))
            max_arm_reach = max(48.0, sh_w * 0.42)
            dy_se = max(12.0, float(e_pt[1] - s_pt[1]))
            for ry_c in range(y_c_lo, y_c_hi + 1):
                tx_c = _torso_edge_at_y(float(ry_c), torso_chain)
                t_ay = float(np.clip((float(ry_c) - float(s_pt[1])) / dy_se, 0.0, 1.05))
                arm_x_ry = float(s_pt[0] + t_ay * (e_pt[0] - s_pt[0]))
                segs_c = _row_segments(raw_mask, ry_c)
                if not segs_c:
                    continue
                for s0_c, s1_c in segs_c:
                    # Pick the segment overlapping the upper-arm corridor (or sleeve extension)
                    if s1_c < arm_x_ry - max_arm_reach or s0_c > arm_x_ry + max_arm_reach:
                        continue
                    cand_x = float(s0_c) if is_left else float(s1_c)
                    if abs(cand_x - arm_x_ry) > max_arm_reach:
                        continue
                    if (is_left and cand_x < tx_c - 4.0) or ((not is_left) and cand_x > tx_c + 4.0):
                        sc_c = sign * cand_x + 1.15 * float(ry_c)
                        if sc_c > best_co_score:
                            best_co_score = sc_c
                            best_co_pt = (cand_x, float(ry_c))

            orig_co = best_co_pt
            co_x, co_y = orig_co
            co_y = max(co_y, shoulder_pt[1] + max(14.0, sh_w * 0.14))

            # Locate inner cuff point directly ON the sleeve hem between `co` and `armpit`
            # (keeps cuff_inner on the real sleeve opening without drifting down onto bare arm!)
            min_ap_sep_x = max(6.5, sh_w * 0.055)
            min_cuff_w_x = max(9.0, sh_w * 0.085)
            ci_ref = _walk_to_cuff_edge(ci, max_steps=max(10, int(round(sh_w * 0.10))))
            ci_x, ci_y = float(ci_ref[0]), float(ci_ref[1])

            # If inner cuff hugged the torso wall / armpit too closely (or drifted outside cuff_outer),
            # sample the true bottom edge of `raw_mask` strictly between `co_x` and `armpit_pt[0]`!
            if is_left:
                too_close_ap = ci_x > armpit_pt[0] - min_ap_sep_x
                too_close_co = ci_x < co_x + min_cuff_w_x
            else:
                too_close_ap = ci_x < armpit_pt[0] + min_ap_sep_x
                too_close_co = ci_x > co_x - min_cuff_w_x
            span_ac_cur = abs(co_x - armpit_pt[0])
            off_center_ci = (span_ac_cur >= 20.0) and (abs(ci_x - armpit_pt[0]) > span_ac_cur * 0.65)

            snapped_on_hem = False
            if hit_wall or too_close_ap or too_close_co or off_center_ci:
                # Target X strictly between outer cuff and armpit: ~45% on narrow sleeves
                # (span <= 26px), smoothly shifting toward ~20% on wide boxy/flared cuffs
                # so `cuff_inner` sits at the true inner cuff corner near the arm opening!
                span_ac = abs(co_x - armpit_pt[0])
                t_wide = float(np.clip((span_ac - 26.0) / 28.0, 0.0, 1.0))
                ci_frac = 0.45 - 0.25 * t_wide
                if span_ac >= min_ap_sep_x + min_cuff_w_x * 0.7:
                    target_ci_x = armpit_pt[0] + sign * max(min_ap_sep_x, span_ac * ci_frac)
                else:
                    target_ci_x = armpit_pt[0] + sign * min_ap_sep_x
                    co_x = target_ci_x + sign * max(min_cuff_w_x, abs(co_x - target_ci_x))
                tx_col = int(np.clip(round(target_ci_x), 0, w - 1))
                hem_y_ci = _col_bottom(
                    raw_mask,
                    tx_col,
                    max(0, int(round(shoulder_pt[1])) + 6),
                    min(h - 1, int(round(max(co_y, armpit_pt[1]) + max(10.0, sh_w * 0.10)))),
                )
                if hem_y_ci is not None and abs(float(hem_y_ci) - max(co_y, armpit_pt[1])) <= max(18.0, sh_w * 0.18):
                    ci_x = float(target_ci_x)
                    ci_y = float(hem_y_ci)
                    snapped_on_hem = True
                    hit_wall = False
                else:
                    ci_x = float(target_ci_x)
                    # Interpolate along the actual cuff chord between armpit and cuff_outer
                    t_ch = float(np.clip(abs(ci_x - armpit_pt[0]) / max(1.0, abs(co_x - armpit_pt[0])), 0.15, 0.85))
                    ci_y = float(armpit_pt[1] + t_ch * (co_y - armpit_pt[1]))

            # Keep ci_y cleanly below shoulder and aligned with angled upward/downward cuff hem
            ci_y = max(ci_y, min(armpit_pt[1], co_y) - 2.0, shoulder_pt[1] + max(14.0, sh_w * 0.14))

            pts[f"cuff_outer_{side}"] = (float(co_x), float(co_y))
            pts[f"cuff_inner_{side}"] = (float(ci_x), float(ci_y))
            shift_co = float(np.hypot(co_x - orig_co[0], co_y - orig_co[1]))
            meta[f"cuff_outer_{side}"] = (
                ("inferred", "topology_adjusted", 0.62) if shift_co > 3.5 else ("observed", "", 0.88)
            )
            if snapped_on_hem:
                meta[f"cuff_inner_{side}"] = ("observed", "", 0.86)
            elif hit_wall:
                meta[f"cuff_inner_{side}"] = ("inferred", "sleeve_merged_with_torso", 0.62)
            else:
                shift_ci = float(np.hypot(ci_x - float(ci_ref[0]), ci_y - float(ci_ref[1])))
                meta[f"cuff_inner_{side}"] = (
                    ("inferred", "topology_adjusted", 0.62) if shift_ci > 3.5 else ("observed", "", 0.86)
                )
            return pts, meta

    # Fallback: pose-guided short sleeve tightly aligned to arm bone outside torso (inferred)
    sl_len = float(np.clip(len_ua * (best_t if best_t is not None else 0.50), sh_w * 0.28, sh_w * 0.60))
    cuff_mid = s_pt + u_ua * sl_len
    cuff_w = max(13.0, sh_w * 0.19)
    co = cuff_mid + n_ua * (cuff_w * 0.60)
    ci = cuff_mid - n_ua * (cuff_w * 0.40)
    co_y = max(float(co[1]), shoulder_pt[1] + max(16.0, sh_w * 0.15))
    ci_y = max(float(ci[1]), armpit_pt[1] + max(10.0, sh_w * 0.10))
    tx_ci = _torso_edge_at_y(ci_y, torso_chain)
    if is_left and ci[0] > tx_ci - gap:
        shift = (tx_ci - gap) - ci[0]
        ci[0] += shift
        co[0] += shift
    elif (not is_left) and ci[0] < tx_ci + gap:
        shift = (tx_ci + gap) - ci[0]
        ci[0] += shift
        co[0] += shift
    pts[f"cuff_outer_{side}"] = (float(co[0]), float(co_y))
    pts[f"cuff_inner_{side}"] = (float(ci[0]), float(ci_y))
    reason = "arm_occluded" if elbow_crosses_torso else "pose_inferred"
    meta[f"cuff_outer_{side}"] = ("inferred", reason, 0.58)
    meta[f"cuff_inner_{side}"] = ("inferred", reason, 0.58)
    return pts, meta


def _extract_bottom_target_landmarks(
    analysis: TargetMaskAnalysis,
    pose: PoseResult,
    garment_type: str,
    garment_dict: Dict[str, Tuple[float, float]],
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[str, str, float]]]:
    """Extract target landmarks for `pants`, `shorts`, or `skirt` from Human Parsing + Pose."""
    gt = garment_type
    raw = analysis.clean_target_mask
    h, w = raw.shape[:2]
    pose_pts, _, _ = _compute_bottom_body_points(garment_dict, pose, gt)

    pts: Dict[str, Tuple[float, float]] = {}
    meta: Dict[str, Tuple[str, str, float]] = {}

    if int((raw > 127).sum()) < 200:
        for k, v in pose_pts.items():
            pts[k] = v
            meta[k] = ("inferred", "pose_inferred", 0.50)
        return pts, meta

    x0, y0, bw, bh = analysis.bbox
    cx = x0 + bw * 0.5
    if pose.detected:
        h_l, h_r = _ordered_pose_pair(pose, "hip")
        cx = 0.5 * (float(h_l[0]) + float(h_r[0]))

    if gt == "skirt":
        for name, frac in (
            ("waist", 0.05),
            ("hip", 0.25),
            ("skirt_mid", 0.58),
            ("hem", 0.96),
        ):
            ry = int(np.clip(round(y0 + bh * frac), 0, h - 1))
            sp = _central_row_span(raw, ry, cx) or _row_span(raw, ry)
            if sp is not None and sp[1] - sp[0] >= 16:
                pts[f"{name}_left"] = (float(sp[0]), float(ry))
                pts[f"{name}_right"] = (float(sp[1]), float(ry))
                meta[f"{name}_left"] = ("observed", "", 0.88)
                meta[f"{name}_right"] = ("observed", "", 0.88)
            else:
                pts[f"{name}_left"] = pose_pts[f"{name}_left"]
                pts[f"{name}_right"] = pose_pts[f"{name}_right"]
                meta[f"{name}_left"] = ("inferred", "pose_inferred", 0.55)
                meta[f"{name}_right"] = ("inferred", "pose_inferred", 0.55)
        hl, hr = pts["hem_left"], pts["hem_right"]
        for name, t in (("hem_mid_left", 0.25), ("hem_center", 0.50), ("hem_mid_right", 0.75)):
            hx = hl[0] + t * (hr[0] - hl[0])
            hy = _col_bottom(raw, int(round(hx)), y0 + int(bh * 0.5), y0 + bh)
            if hy is not None:
                pts[name] = (float(hx), float(hy))
                meta[name] = ("observed", "", 0.88)
            else:
                pts[name] = (float(hx), 0.5 * (hl[1] + hr[1]))
                meta[name] = ("inferred", "pose_inferred", 0.55)
        return pts, meta

    # Pants / shorts: extract clean two-leg topology directly from parsing mask + pose!
    # Anchor waist right near the actual top boundary `y0` (not 4% inside the pelvis),
    # and place `waist_inner_*` slightly below `waist_outer_*` (`+2.5 px`) so the closed
    # pants contour loop NEVER self-intersects.
    waist_y = int(np.clip(round(y0 + min(6.0, bh * 0.015)), 0, h - 1))
    waist_sp = _row_span(raw, waist_y) or _row_span(raw, min(h - 1, y0 + max(4, int(bh * 0.03)))) or (x0, x0 + bw)
    w_lx, w_rx = float(waist_sp[0]), float(waist_sp[1])
    w_mid = 0.5 * (w_lx + w_rx)
    w_w = max(20.0, w_rx - w_lx)
    inner_gap = max(4.0, w_w * 0.06)

    # Detect crotch split row where left and right legs separate into 2 segments
    # strictly near the hip/pants centerline (ignoring outer hand-occlusion notches!).
    leg_cx = float(cx) if abs(float(cx) - w_mid) <= w_w * 0.35 else w_mid
    crotch_y = int(round(y0 + bh * 0.34))
    crotch_l_x = leg_cx - max(3.0, w_w * 0.04)
    crotch_r_x = leg_cx + max(3.0, w_w * 0.04)
    crotch_obs = False
    for ry in range(int(y0 + bh * 0.18), int(y0 + bh * 0.58)):
        segs = [s for s in _row_segments(raw, ry) if s[1] - s[0] + 1 >= max(6, int(w_w * 0.15))]
        left_s = [s for s in segs if 0.5 * (s[0] + s[1]) < leg_cx and s[1] < leg_cx + w_w * 0.14]
        right_s = [s for s in segs if 0.5 * (s[0] + s[1]) > leg_cx and s[0] > leg_cx - w_w * 0.14]
        if left_s and right_s:
            ls = max(left_s, key=lambda s: s[1])
            rs = min(right_s, key=lambda s: s[0])
            gap_mid = 0.5 * (ls[1] + rs[0])
            if ls[1] < rs[0] and abs(gap_mid - leg_cx) <= w_w * 0.22 and (rs[0] - ls[1]) <= w_w * 0.35:
                crotch_y = ry
                crotch_l_x = min(float(ls[1]), gap_mid - 2.5)
                crotch_r_x = max(float(rs[0]), gap_mid + 2.5)
                crotch_obs = True
                break

    def _leg_spans_at(ry: int) -> Tuple[Tuple[float, float], Tuple[float, float], bool]:
        segs = [s for s in _row_segments(raw, ry) if s[1] - s[0] + 1 >= max(4, int(w_w * 0.08))]
        left_s = [s for s in segs if 0.5 * (s[0] + s[1]) <= leg_cx]
        right_s = [s for s in segs if 0.5 * (s[0] + s[1]) > leg_cx]
        if left_s and right_s:
            ls = max(left_s, key=lambda s: s[1] - s[0])
            rs = max(right_s, key=lambda s: s[1] - s[0])
            if ls[1] < rs[0] - 1:
                return (float(ls[0]), float(ls[1])), (float(rs[0]), float(rs[1])), True
        sp = _row_span(raw, ry)
        if sp is not None and sp[1] - sp[0] >= 16:
            mid = 0.5 * (sp[0] + sp[1])
            return (float(sp[0]), mid - 3.0), (mid + 3.0, float(sp[1])), False
        return (w_lx, leg_cx - 4.0), (leg_cx + 4.0, w_rx), False

    knee_y = int(np.clip(round(y0 + bh * (0.56 if gt == "shorts" else 0.65)), crotch_y + 12, y0 + bh - 12))
    hem_y = int(np.clip(round(y0 + bh * 0.96), knee_y + 12, h - 2))
    k_l, k_r, k_obs = _leg_spans_at(knee_y)
    h_l, h_r, h_obs = _leg_spans_at(hem_y)

    # Check if top overlaps waist (waistband occluded by untucked top)
    top_occ = analysis.occluder_masks["waistband_bottom"]
    waist_occ_l = _point_near_mask(top_occ, w_lx, waist_y, radius=7)
    waist_occ_r = _point_near_mask(top_occ, w_rx, waist_y, radius=7)

    # Ensure left & right leg pentagons are strictly convex & well-separated so anatomical
    # leg triangles never flip or produce duplicate points (even on narrow full-body leggings!).
    # When the crotch gap is directly observed in the pants mask, anchor waist_cx to the
    # true observed crotch centerline rather than letting an off-center pose hip shift legs!
    leg_center_ref = (0.5 * (crotch_l_x + crotch_r_x)) if crotch_obs else leg_cx
    waist_cx = float(np.clip(leg_center_ref, w_lx + w_w * 0.34, w_rx - w_w * 0.34))
    safe_inner_gap = max(3.5, min(inner_gap, (waist_cx - w_lx) * 0.45, (w_rx - waist_cx) * 0.45))
    w_in_l_x = float(waist_cx - safe_inner_gap)
    w_in_r_x = float(waist_cx + safe_inner_gap)
    crotch_l_x = float(np.clip(crotch_l_x, waist_cx - w_w * 0.18, waist_cx - 3.0))
    crotch_r_x = float(np.clip(crotch_r_x, waist_cx + 3.0, waist_cx + w_w * 0.18))
    k_l = (min(k_l[0], crotch_l_x - 8.0), min(k_l[1], waist_cx - 2.5))
    k_r = (max(k_r[0], waist_cx + 2.5), max(k_r[1], crotch_r_x + 8.0))
    if h_l[1] >= h_r[0] - 4.0:
        h_mid_x = 0.5 * (h_l[1] + h_r[0])
        h_l = (min(h_l[0], h_mid_x - 8.0), h_mid_x - 2.5)
        h_r = (h_mid_x + 2.5, max(h_r[1], h_mid_x + 8.0))

    raw_pts: Dict[str, Tuple[float, float]] = {
        "waist_outer_left": (w_lx, float(waist_y)),
        "waist_inner_left": (w_in_l_x, float(waist_y) + 3.0),
        "crotch_left": (crotch_l_x, float(crotch_y)),
        "knee_outer_left": (k_l[0], float(knee_y)),
        "knee_inner_left": (k_l[1], float(knee_y)),
        "hem_outer_left": (h_l[0], float(hem_y)),
        "hem_inner_left": (h_l[1], float(hem_y)),
        "hem_inner_right": (h_r[0], float(hem_y)),
        "hem_outer_right": (h_r[1], float(hem_y)),
        "knee_inner_right": (k_r[0], float(knee_y)),
        "knee_outer_right": (k_r[1], float(knee_y)),
        "crotch_right": (crotch_r_x, float(crotch_y)),
        "waist_inner_right": (w_in_r_x, float(waist_y) + 3.0),
        "waist_outer_right": (w_rx, float(waist_y)),
    }

    order = get_landmark_order(gt)
    for k in order:
        pts[k] = raw_pts[k]
        if "waist" in k:
            occ_flag = waist_occ_l if "left" in k else waist_occ_r
            meta[k] = ("inferred", "top_occludes_waistband", 0.62) if occ_flag else ("observed", "", 0.88)
        elif "crotch" in k:
            meta[k] = ("observed", "", 0.86) if crotch_obs else ("inferred", "pose_inferred", 0.60)
        elif "knee" in k:
            meta[k] = ("observed", "", 0.86) if k_obs else ("inferred", "pose_inferred", 0.60)
        else:
            meta[k] = ("observed", "", 0.86) if h_obs else ("inferred", "pose_inferred", 0.60)
    return pts, meta


def extract_target_geometry(
    person_rgb: np.ndarray,
    pose: PoseResult,
    parsing: Optional[HumanParsingResult],
    garment_type: str,
    garment_dict: Dict[str, Tuple[float, float]],
    person_profile: Optional[GarmentStructureProfile] = None,
) -> TargetGeometryResult:
    """Extract target mask, contour, and occlusion-aware semantic landmarks on person."""
    gt = (garment_type or "short_sleeve").lower().strip()
    category = (
        "bottom"
        if gt in (PANTS_TYPES + ("skirt",))
        else "dress"
        if gt in DRESS_TYPES
        else "top"
    )
    analysis = analyze_target_mask(
        person_rgb=person_rgb,
        pose=pose,
        parsing=parsing,
        garment_type=gt,
        person_profile=person_profile,
    )
    h, w = person_rgb.shape[:2]
    specs = get_schema(gt)
    order = [s.id for s in specs]
    spec_map = {s.id: s for s in specs}

    # Fallback if human parsing is unavailable or target mask is empty
    if parsing is None or not parsing.available or int((analysis.raw_target_mask > 127).sum()) < 200:
        pose_pts, _, _ = _compute_follow_product_body_points(garment_dict, pose, gt)
        landmarks: Dict[str, SemanticLandmarkPoint] = {}
        for sp in specs:
            px, py = pose_pts[sp.id]
            landmarks[sp.id] = SemanticLandmarkPoint(
                name=sp.id,
                region=sp.region,
                x=float(px),
                y=float(py),
                status="inferred",
                confidence=0.45,
                occlusion_reason="parsing_unavailable",
                is_ground_truth_valid=False,
                boundary_dist_px=None,
            )
        contour_keys = [k for k in get_contour_order(gt) if k in pose_pts]
        sem_poly = np.array([pose_pts[k] for k in contour_keys], dtype=np.float32)
        crosses = _check_polygon_self_intersections(pose_pts, gt, prefix="target")
        return TargetGeometryResult(
            garment_type=gt,
            category=category,
            mask_analysis=analysis,
            semantic_polygon=sem_poly,
            landmarks=landmarks,
            points_dict=pose_pts,
            bbox=analysis.bbox,
            observed_count=0,
            inferred_count=len(landmarks),
            ground_truth_valid_count=0,
            valid_topology=(len(crosses) == 0),
            self_intersections=crosses,
            flags=list(analysis.flags),
            errors=["target_mask_unavailable"] + ([f"target_self_intersections:{len(crosses)}"] if crosses else []),
        )

    # Lower garments branch (`pants`, `shorts`, `skirt`)
    if gt in PANTS_TYPES or gt == "skirt":
        pts_dict, meta_map = _extract_bottom_target_landmarks(analysis, pose, gt, garment_dict)
        bw_ref = max(20.0, float(analysis.bbox[2]))
        landmarks = {}
        for sp in specs:
            px, py = pts_dict[sp.id]
            st, rsn, conf = meta_map.get(sp.id, ("inferred", "pose_inferred", 0.55))
            occ_rsn, occ_pen = _check_point_occlusion(px, py, sp.region, analysis)
            if occ_rsn and st == "observed":
                st = "inferred"
                rsn = occ_rsn
                conf = max(0.35, conf - occ_pen)
            dist = _nearest_point_distance(analysis.observed_contour_points, px, py) if st == "observed" else None
            if st == "observed" and (dist is None or dist > max(14.0, bw_ref * 0.08)):
                st = "inferred"
                rsn = rsn or "far_from_observed_contour"
                conf = min(conf, 0.60)
                dist = None
            landmarks[sp.id] = SemanticLandmarkPoint(
                name=sp.id,
                region=sp.region,
                x=float(px),
                y=float(py),
                status=st,
                confidence=conf,
                occlusion_reason=rsn,
                is_ground_truth_valid=(st == "observed" and rsn == ""),
                boundary_dist_px=dist,
            )
        crosses = _check_polygon_self_intersections(pts_dict, gt, prefix="target")
        contour_keys = [k for k in get_contour_order(gt) if k in pts_dict]
        sem_poly = np.array([pts_dict[k] for k in contour_keys], dtype=np.float32)
        obs_cnt = sum(1 for lm in landmarks.values() if lm.status == "observed")
        inf_cnt = sum(1 for lm in landmarks.values() if lm.status == "inferred")
        gt_cnt = sum(1 for lm in landmarks.values() if lm.is_ground_truth_valid)
        return TargetGeometryResult(
            garment_type=gt,
            category=category,
            mask_analysis=analysis,
            semantic_polygon=sem_poly,
            landmarks=landmarks,
            points_dict=pts_dict,
            bbox=analysis.bbox,
            observed_count=obs_cnt,
            inferred_count=inf_cnt,
            ground_truth_valid_count=gt_cnt,
            valid_topology=(len(crosses) == 0),
            self_intersections=crosses,
            flags=list(analysis.flags),
            errors=[f"target_self_intersections:{len(crosses)}"] if crosses else [],
        )

    # =========================================================================
    # Upper-body & Dress Pose-Guided, Occlusion-Aware Target Extraction
    # =========================================================================
    raw_mask = analysis.raw_target_mask
    clean_mask = analysis.clean_target_mask
    arms_hands = analysis.occluder_masks["arms_hands"]
    hair = analysis.occluder_masks["hair"]
    x0, y0, bw, bh = analysis.bbox

    pose_pts, _, _ = _compute_follow_product_body_points(garment_dict, pose, gt)
    torso = pose.get_image_ordered_torso()
    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    h_l = np.array(torso["hip_left"], dtype=np.float32)
    h_r = np.array(torso["hip_right"], dtype=np.float32)
    e_l = np.array(torso["elbow_left"], dtype=np.float32)
    e_r = np.array(torso["elbow_right"], dtype=np.float32)
    w_l = np.array(torso["wrist_left"], dtype=np.float32)
    w_r = np.array(torso["wrist_right"], dtype=np.float32)

    sh_mid = 0.5 * (s_l + s_r)
    hip_mid = 0.5 * (h_l + h_r)
    sh_vec = s_r - s_l
    sh_w = max(25.0, float(np.linalg.norm(sh_vec)))
    u_x = sh_vec / sh_w
    torso_vec = hip_mid - sh_mid
    torso_h = max(35.0, float(np.linalg.norm(torso_vec)))
    u_y = torso_vec / torso_h

    # Pose visibility ordered by image left/right
    rs_x = pose.landmarks["right_shoulder"][0]
    ls_x = pose.landmarks["left_shoulder"][0]
    if rs_x <= ls_x:
        vis_el_l = float(pose.visibility.get("right_elbow", 0.5))
        vis_el_r = float(pose.visibility.get("left_elbow", 0.5))
        vis_wr_l = float(pose.visibility.get("right_wrist", 0.5))
        vis_wr_r = float(pose.visibility.get("left_wrist", 0.5))
    else:
        vis_el_l = float(pose.visibility.get("left_elbow", 0.5))
        vis_el_r = float(pose.visibility.get("right_elbow", 0.5))
        vis_wr_l = float(pose.visibility.get("left_wrist", 0.5))
        vis_wr_r = float(pose.visibility.get("right_wrist", 0.5))

    is_sleeveless = (gt == "sleeveless")
    is_long = (gt == "long_sleeve")
    is_dress = (gt in DRESS_TYPES)
    is_spaghetti = bool(
        person_profile is not None and person_profile.shoulder_structure == "spaghetti_strap"
    )

    pts: Dict[str, Tuple[float, float]] = {}
    meta: Dict[str, Tuple[str, str, float]] = {}

    # -------------------------------------------------------------------------
    # 1. Estimate central torso corridor (ribcage left/right) excluding sleeves & crossing arms
    # -------------------------------------------------------------------------
    # Build torso-only mask for side/waist/hem scanning:
    # For sleeved garments, restrict columns within pose torso corridor so hanging sleeves
    # are not swallowed into torso sides. For sleeveless garments, there are NO sleeves,
    # so keep the full `clean_mask` (prevents clipping 3/4-pose torso sides like viton_00003!).
    y_bot_lim = min(h - 1, y0 + bh)
    if is_sleeveless:
        torso_corridor = np.full((h, w), 255, dtype=np.uint8)
        torso_mask = clean_mask.copy()
    else:
        torso_corridor = np.zeros((h, w), dtype=np.uint8)
        corridor_pad_l = sh_w * (0.28 if is_dress else 0.16 if is_long else 0.22)
        corridor_pad_r = corridor_pad_l

        def _arm_bone_x_at_y(
            ry_f: float,
            s_p: np.ndarray,
            e_p: np.ndarray,
            w_p: np.ndarray,
            v_e: float,
            v_w: float,
        ) -> Optional[float]:
            if v_e < 0.45:
                return None
            if s_p[1] <= ry_f <= e_p[1] and (e_p[1] - s_p[1]) > 15.0:
                t_a = (ry_f - float(s_p[1])) / float(e_p[1] - s_p[1])
                return float(s_p[0] + t_a * (e_p[0] - s_p[0]))
            if (
                ry_f > e_p[1]
                and v_w >= 0.40
                and (w_p[1] - e_p[1]) > 15.0
                and ry_f <= float(w_p[1]) + 20.0
            ):
                t_a = min(1.0, (ry_f - float(e_p[1])) / float(w_p[1] - e_p[1]))
                return float(e_p[0] + t_a * (w_p[0] - e_p[0]))
            return None

        arm_split_y0 = float(sh_mid[1] + torso_h * 0.24)
        for ry in range(max(0, y0), y_bot_lim + 1):
            t_y = float(np.clip((ry - sh_mid[1]) / max(1.0, torso_h), -0.35, 2.2))
            c_row = sh_mid + t_y * torso_vec
            # Allow skirt flare below hips for dresses
            flare = max(0.0, (t_y - 0.85) * sh_w * (0.55 if is_dress else 0.08))
            xl_c = max(0, int(round(c_row[0] - sh_w * 0.5 - corridor_pad_l - flare)))
            xr_c = min(w, int(round(c_row[0] + sh_w * 0.5 + corridor_pad_r + flare)))

            # For long_sleeve, exclude hanging arm-bone corridors when the sleeve merges
            # seamlessly with the torso in `clean_mask` (so torso sides don't swallow sleeves
            # and `_trace_pose_arm_sleeve` doesn't shove sleeves out into white background!).
            if is_long and float(ry) >= arm_split_y0:
                sp_all = _central_row_span(clean_mask, ry, float(c_row[0]))
                if sp_all is not None:
                    # Left hanging sleeve separation
                    arm_lx = _arm_bone_x_at_y(float(ry), s_l, e_l, w_l, vis_el_l, vis_wr_l)
                    t_hl = float(np.clip((ry - s_l[1]) / max(20.0, float(h_l[1] - s_l[1])), 0.0, 1.25))
                    pose_tl_x = float(s_l[0] + t_hl * (h_l[0] - s_l[0]))
                    if (
                        arm_lx is not None
                        and arm_lx < pose_tl_x + sh_w * 0.05
                        and arm_lx < float(c_row[0]) - sh_w * 0.28
                        and float(sp_all[0]) < arm_lx - 3.0
                    ):
                        d_out_l = float(arm_lx - sp_all[0])
                        sl_half_l = float(np.clip(d_out_l * 0.95, sh_w * 0.065, sh_w * 0.145))
                        split_lx = float(
                            np.clip(
                                arm_lx + sl_half_l,
                                arm_lx + 5.0,
                                min(float(c_row[0]) - sh_w * 0.26, pose_tl_x + sh_w * 0.10),
                            )
                        )
                        xl_c = max(xl_c, int(round(split_lx)))

                    # Right hanging sleeve separation
                    arm_rx = _arm_bone_x_at_y(float(ry), s_r, e_r, w_r, vis_el_r, vis_wr_r)
                    t_hr = float(np.clip((ry - s_r[1]) / max(20.0, float(h_r[1] - s_r[1])), 0.0, 1.25))
                    pose_tr_x = float(s_r[0] + t_hr * (h_r[0] - s_r[0]))
                    if (
                        arm_rx is not None
                        and arm_rx > pose_tr_x - sh_w * 0.05
                        and arm_rx > float(c_row[0]) + sh_w * 0.28
                        and float(sp_all[1]) > arm_rx + 3.0
                    ):
                        d_out_r = float(sp_all[1] - arm_rx)
                        sl_half_r = float(np.clip(d_out_r * 0.95, sh_w * 0.065, sh_w * 0.145))
                        split_rx = float(
                            np.clip(
                                arm_rx - sl_half_r,
                                max(float(c_row[0]) + sh_w * 0.26, pose_tr_x - sh_w * 0.10),
                                arm_rx - 5.0,
                            )
                        )
                        xr_c = min(xr_c, int(round(split_rx)))

            if xr_c > xl_c + 8:
                torso_corridor[ry, xl_c:xr_c] = 255

        torso_mask = cv2.bitwise_and(clean_mask, torso_corridor)
        if int((torso_mask > 127).sum()) < 150:
            torso_mask = clean_mask.copy()

    # Robust ribcage edges from lower-mid torso rows (0.48..0.82 of torso height)
    # Prefer unoccluded rows; if flush hanging arms touch every row on a side (without
    # crossing the torso), fall back to the clean torso_mask span rather than rough pose width
    # (still keeping arm-touching landmarks strictly inferred and excluded from GT!).
    rib_l_list, rib_r_list = [], []
    rib_l_all, rib_r_all = [], []
    arm_dil7 = cv2.dilate(arms_hands, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
    hair_dil7 = cv2.dilate(hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
    for tf in (0.48, 0.55, 0.62, 0.69, 0.76, 0.82):
        ry = int(np.clip(round(sh_mid[1] + torso_h * tf), y0 + 2, y_bot_lim - 2))
        c_x = float((sh_mid + tf * torso_vec)[0])
        sp = _central_row_span(torso_mask, ry, c_x)
        if sp is not None and (sp[1] - sp[0]) >= sh_w * 0.48:
            lx_i = int(np.clip(sp[0], 0, w - 1))
            rx_i = int(np.clip(sp[1], 0, w - 1))
            if not hair_dil7[ry, lx_i]:
                rib_l_all.append(float(sp[0]))
                if not arm_dil7[ry, lx_i]:
                    rib_l_list.append(float(sp[0]))
            if not hair_dil7[ry, rx_i]:
                rib_r_all.append(float(sp[1]))
                if not arm_dil7[ry, rx_i]:
                    rib_r_list.append(float(sp[1]))

    rib_lx = (
        float(np.median(rib_l_list))
        if rib_l_list
        else float(np.median(rib_l_all))
        if rib_l_all
        else float(sh_mid[0] - sh_w * 0.48)
    )
    rib_rx = (
        float(np.median(rib_r_list))
        if rib_r_list
        else float(np.median(rib_r_all))
        if rib_r_all
        else float(sh_mid[0] + sh_w * 0.48)
    )
    # Clamp rib width to anatomically plausible range relative to MediaPipe shoulder width
    # (allow wider ratio on sleeveless tops where 3/4-turn poses foreshorten `sh_w`!)
    rib_w = rib_rx - rib_lx
    max_rib_ratio = 1.95 if is_sleeveless else 1.45
    if rib_w < sh_w * 0.56 or rib_w > sh_w * max_rib_ratio:
        rib_lx = float(sh_mid[0] - sh_w * 0.48)
        rib_rx = float(sh_mid[0] + sh_w * 0.48)
    rib_cx = 0.5 * (rib_lx + rib_rx)

    # -------------------------------------------------------------------------
    # 2. Collar 5 points (`collar_left_peak`, `collar_left`, `collar_center`, `collar_right`, `collar_right_peak`)
    # -------------------------------------------------------------------------
    hair_dil5 = cv2.dilate(hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
    raw_b = raw_mask > 127
    scan_y0 = max(0, int(round(min(s_l[1], s_r[1]) - torso_h * 0.36)))
    scan_y1 = min(h - 1, int(round(max(s_l[1], s_r[1]) + torso_h * 0.46)))

    # Search collar peaks inside pose shoulder span (allow slight outward margin on sleeveless
    # straps in 3/4 poses where the far strap sits right near `s_l.x` / `s_r.x`)
    if is_sleeveless:
        col_lx_lo = max(0, int(round(s_l[0] - sh_w * 0.14)))
        col_rx_hi = min(w - 1, int(round(s_r[0] + sh_w * 0.14)))
    else:
        col_lx_lo = max(0, int(round(s_l[0] + sh_w * 0.08)))
        col_rx_hi = min(w - 1, int(round(s_r[0] - sh_w * 0.08)))
    col_lx_hi = max(col_lx_lo + 2, int(round(sh_mid[0] - sh_w * 0.07)))
    col_rx_lo = min(w - 3, int(round(sh_mid[0] + sh_w * 0.07)))
    col_rx_hi = max(col_rx_lo + 2, col_rx_hi)

    def _scan_collar_side(xa: int, xb: int, pick_inner: str) -> Tuple[Optional[Tuple[float, float]], bool]:
        """Find top-most garment pixel in [xa, xb], noting whether hair occludes it.

        If hair slightly touches the true high strap/collar peak so `all_tops` reaches
        significantly higher than `clean_tops`, anchor on the true peak and mark `occ=True`
        instead of abandoning the strap and jumping sideways into the chest neckline!
        """
        clean_tops = []
        all_tops = []
        for cx_i in range(xa, xb + 1):
            ty = _col_top(raw_mask, cx_i, scan_y0, scan_y1)
            if ty is None:
                continue
            all_tops.append((cx_i, ty))
            if not hair_dil5[ty, cx_i]:
                clean_tops.append((cx_i, ty))
        if not all_tops:
            return None, True
        all_min_y = min(t for _, t in all_tops)
        if clean_tops:
            clean_min_y = min(t for _, t in clean_tops)
            # If the true top garment peak is significantly above the highest non-hair pixel,
            # hair is touching/occluding the actual collar peak/strap top -> keep the true peak
            # location and honestly flag it as inferred (`hair_occluded`)!
            if all_min_y < clean_min_y - max(8.0, torso_h * 0.045):
                near = [x for x, t in all_tops if t <= all_min_y + 2]
                px = float(max(near) if pick_inner == "max" else min(near))
                return (px, float(all_min_y)), True
            near = [x for x, t in clean_tops if t <= clean_min_y + 4]
            px = float(max(near) if pick_inner == "max" else min(near))
            return (px, float(clean_min_y)), False
        near = [x for x, t in all_tops if t <= all_min_y + 2]
        px = float(max(near) if pick_inner == "max" else min(near))
        return (px, float(all_min_y)), True

    clp_cand, clp_occ = _scan_collar_side(col_lx_lo, col_lx_hi, "max")
    crp_cand, crp_occ = _scan_collar_side(col_rx_lo, col_rx_hi, "min")

    # Symmetry reconstruction if one collar peak is missing OR carved down by hair occlusion!
    if clp_cand is not None and crp_cand is not None:
        sh_tilt_y = float(s_r[1] - s_l[1]) * 0.5
        if (not crp_occ) and (clp_cand[1] > (crp_cand[1] - sh_tilt_y) + max(10.0, torso_h * 0.05)):
            hy0 = max(0, int(round(crp_cand[1] - sh_tilt_y - 12)))
            hy1 = min(h, int(round(clp_cand[1] + 6)))
            if np.any(hair_dil5[hy0:hy1, col_lx_lo : col_lx_hi + 1]):
                dx_m = abs(crp_cand[0] - sh_mid[0])
                clp_cand = (float(sh_mid[0] - dx_m), float(crp_cand[1] - sh_tilt_y))
                clp_occ = True
        elif (not clp_occ) and (crp_cand[1] > (clp_cand[1] + sh_tilt_y) + max(10.0, torso_h * 0.05)):
            hy0 = max(0, int(round(clp_cand[1] + sh_tilt_y - 12)))
            hy1 = min(h, int(round(crp_cand[1] + 6)))
            if np.any(hair_dil5[hy0:hy1, col_rx_lo : col_rx_hi + 1]):
                dx_m = abs(sh_mid[0] - clp_cand[0])
                crp_cand = (float(sh_mid[0] + dx_m), float(clp_cand[1] + sh_tilt_y))
                crp_occ = True

    if clp_cand is not None and crp_cand is None:
        dx_m = abs(sh_mid[0] - clp_cand[0])
        crp_cand = (float(sh_mid[0] + dx_m), clp_cand[1] + (s_r[1] - s_l[1]) * 0.5)
        crp_occ = True
    elif crp_cand is not None and clp_cand is None:
        dx_m = abs(crp_cand[0] - sh_mid[0])
        clp_cand = (float(sh_mid[0] - dx_m), crp_cand[1] - (s_r[1] - s_l[1]) * 0.5)
        clp_occ = True
    elif clp_cand is None and crp_cand is None:
        clp_cand = pose_pts["collar_left_peak"]
        crp_cand = pose_pts["collar_right_peak"]
        clp_occ = crp_occ = True

    # Ensure collar peaks have clean horizontal separation (min 18% of shoulder width)
    if crp_cand[0] - clp_cand[0] < sh_w * 0.18:
        mid_cx = 0.5 * (clp_cand[0] + crp_cand[0])
        half_c = max(12.0, sh_w * 0.22)
        clp_cand = (mid_cx - half_c, clp_cand[1])
        crp_cand = (mid_cx + half_c, crp_cand[1])

    # For sleeveless tops with an open 2-segment strap/V-neck notch (including 3/4 poses
    # where one strap leans diagonally over the V-neck apex, e.g. viton_00003), trace the
    # row-wise 2-segment neckline opening directly so collar_center and collar_left/right
    # hug the true V-neck contour instead of failing 1D vertical column projection!
    sleeveless_notch_rows: List[Tuple[int, Tuple[int, int], Tuple[int, int]]] = []
    if is_sleeveless:
        notch_y_start = max(y0, int(round(min(clp_cand[1], crp_cand[1]))))
        notch_y_end = min(h - 2, int(round(y0 + bh * 0.55)))
        for ry_n in range(notch_y_start, notch_y_end + 1):
            segs_n = [s for s in _row_segments(raw_mask, ry_n) if (s[1] - s[0] + 1) >= 2]
            if len(segs_n) >= 2:
                ls_n, rs_n = segs_n[0], segs_n[-1]
                if rs_n[0] - ls_n[1] >= 2:
                    sleeveless_notch_rows.append((ry_n, ls_n, rs_n))
            elif sleeveless_notch_rows and len(segs_n) == 1:
                # Reached the solid chest below the neckline vertex
                break
        if len(sleeveless_notch_rows) >= 14:
            # Verify the neckline notch actually closes into a unified chest immediately below
            last_ry_n = sleeveless_notch_rows[-1][0]
            closed_below = any(
                len([s for s in _row_segments(raw_mask, min(h - 1, last_ry_n + d_y)) if (s[1] - s[0] + 1) >= 6]) == 1
                for d_y in (1, 2, 3)
            )
            if not closed_below:
                sleeveless_notch_rows = []

    use_notch_vneck = bool(is_sleeveless and len(sleeveless_notch_rows) >= 14)

    if use_notch_vneck:
        # Refine peaks onto the true inner top corners of the left/right straps.
        # If hair occludes the top-most 1-2px tip of a narrow slanted strap, avoid anchoring
        # on a wide hair-fringe outlier by using the median inner edge of the top strap rows.
        l_top_inners = [float(ls_n[1]) for ry_n, ls_n, _ in sleeveless_notch_rows[:6] if abs(ry_n - clp_cand[1]) <= 6]
        if l_top_inners:
            l_peak_x = float(np.median(l_top_inners))
        else:
            l_peak_x = float(np.clip(clp_cand[0], float(sleeveless_notch_rows[0][1][0]), float(sleeveless_notch_rows[0][1][1])))
        clp_cand = (l_peak_x, float(clp_cand[1]))

        r_top_inners = [float(rs_n[0]) for ry_n, _, rs_n in sleeveless_notch_rows[:6] if abs(ry_n - crp_cand[1]) <= 6]
        if r_top_inners:
            r_peak_x = float(np.median(r_top_inners))
        else:
            r_peak_x = float(crp_cand[0])
        crp_cand = (r_peak_x, float(crp_cand[1]))

        last_ry_n, last_l_n, last_r_n = sleeveless_notch_rows[-1]
        cc_x = 0.5 * (float(last_l_n[1]) + float(last_r_n[0]))
        cc_y = float(min(h - 1, last_ry_n + 1))
        cc_occ = bool(hair_dil5[int(np.clip(round(cc_y), 0, h - 1)), int(np.clip(round(cc_x), 0, w - 1))])
        cc_pt = (float(cc_x), float(cc_y))

        def _notch_mid_point(is_left_side: bool, peak_pt: Tuple[float, float]) -> Tuple[Tuple[float, float], bool]:
            target_y = 0.5 * (peak_pt[1] + cc_pt[1])
            best_row = min(sleeveless_notch_rows, key=lambda item: abs(float(item[0]) - target_y))
            ry_m, ls_m, rs_m = best_row
            mx = float(ls_m[1] if is_left_side else rs_m[0])
            my = float(ry_m)
            occ_m = bool(hair_dil5[int(np.clip(round(my), 0, h - 1)), int(np.clip(round(mx), 0, w - 1))])
            return (mx, my), occ_m

        cl_pt, cl_occ = _notch_mid_point(True, clp_cand)
        cr_pt, cr_occ = _notch_mid_point(False, crp_cand)
    else:
        # Collar center: locate deepest neckline apex inside central [0.20..0.80] of collar span
        col_span_x = max(12.0, crp_cand[0] - clp_cand[0])
        apex_frac_lo = 0.20 if is_sleeveless else 0.28
        apex_frac_hi = 1.0 - apex_frac_lo
        apex_x_lo = max(0, int(round(clp_cand[0] + col_span_x * apex_frac_lo)))
        apex_x_hi = min(w - 1, int(round(clp_cand[0] + col_span_x * apex_frac_hi)))
        cc_clean_pairs, cc_all_pairs = [], []
        for cx_i in range(apex_x_lo, apex_x_hi + 1):
            ty = _col_top(raw_mask, cx_i, scan_y0, scan_y1)
            if ty is not None:
                cc_all_pairs.append((cx_i, ty))
                if not hair_dil5[ty, cx_i]:
                    cc_clean_pairs.append((cx_i, ty))

        if cc_clean_pairs:
            ys_arr = np.array([t for _, t in cc_clean_pairs], dtype=np.float32)
            y_95 = float(np.percentile(ys_arr, 95))
            deep_xs = [x for x, t in cc_clean_pairs if t >= y_95 - 2.5]
            cc_x = float(np.median(deep_xs))
            cc_y = y_95
            cc_occ = False
        elif cc_all_pairs:
            ys_arr = np.array([t for _, t in cc_all_pairs], dtype=np.float32)
            y_95 = float(np.percentile(ys_arr, 95))
            deep_xs = [x for x, t in cc_all_pairs if t >= y_95 - 2.5]
            cc_x = float(np.median(deep_xs))
            cc_y = y_95
            cc_occ = True
        else:
            cc_x = 0.5 * (clp_cand[0] + crp_cand[0])
            cc_y = float(max(clp_cand[1], crp_cand[1]) + torso_h * 0.12)
            cc_occ = True
        cc_x = float(np.clip(cc_x, clp_cand[0] + col_span_x * apex_frac_lo, crp_cand[0] - col_span_x * apex_frac_lo))
        cc_y = max(cc_y, min(clp_cand[1], crp_cand[1]))
        cc_pt = (float(cc_x), float(cc_y))

        # Intermediate collar_left & collar_right along neckline curve (monotonic <= collar_center.y!)
        def _collar_mid(px_a: Tuple[float, float], px_b: Tuple[float, float]) -> Tuple[Tuple[float, float], bool]:
            mx = 0.5 * (px_a[0] + px_b[0])
            ys_c, ys_a = [], []
            for dx_i in range(-3, 4):
                ci = int(np.clip(round(mx) + dx_i, 0, w - 1))
                ty = _col_top(raw_mask, ci, scan_y0, int(min(h - 1, cc_y + 10)))
                if ty is not None:
                    ys_a.append(ty)
                    if not hair_dil5[ty, ci]:
                        ys_c.append(ty)
            # Keep strictly between peak y and collar_center y so neckline fan triangles never flip!
            y_lo_c = min(px_a[1], px_b[1])
            y_hi_c = max(px_a[1], px_b[1]) - 1.0 if px_b[1] > px_a[1] + 3.0 else max(px_a[1], px_b[1])
            # On deep sleeveless / V-necklines, keep midpoint spaced away from peak to avoid <0.20x compression
            if is_sleeveless and (px_b[1] - px_a[1]) > 18.0:
                y_lo_c = max(y_lo_c, px_a[1] + (px_b[1] - px_a[1]) * 0.25)
                y_hi_c = min(y_hi_c, px_a[1] + (px_b[1] - px_a[1]) * 0.86)
            if ys_c:
                my = float(np.clip(np.median(ys_c), y_lo_c, max(y_lo_c, y_hi_c)))
                return (float(mx), my), False
            fallback_y = float(np.clip(0.45 * px_a[1] + 0.55 * px_b[1], y_lo_c, max(y_lo_c, y_hi_c)))
            return (float(mx), fallback_y), True

        cl_pt, cl_occ = _collar_mid(clp_cand, cc_pt)
        cr_pt, cr_occ = _collar_mid(crp_cand, cc_pt)

    pts["collar_left_peak"] = clp_cand
    pts["collar_left"] = cl_pt
    pts["collar_center"] = cc_pt
    pts["collar_right"] = cr_pt
    pts["collar_right_peak"] = crp_cand
    for nm, occ_f in (
        ("collar_left_peak", clp_occ),
        ("collar_left", cl_occ),
        ("collar_center", cc_occ),
        ("collar_right", cr_occ),
        ("collar_right_peak", crp_occ),
    ):
        meta[nm] = ("inferred", "hair_occluded", 0.58) if occ_f else ("observed", "", 0.88)

    # -------------------------------------------------------------------------
    # 3. Armpits (`armpit_left`, `armpit_right`) — strictly below collar apex!
    # -------------------------------------------------------------------------
    collar_max_y = max(cl_pt[1], cc_pt[1], cr_pt[1])
    # Anatomical armpit Y band relative to MediaPipe shoulders (strictly below neckline
    # so `_chest_l/_chest_c/_chest_r` never flip against `collar_*` triangles, and strictly
    # above waist/elbow gaps so low forearm openings are never mistaken for armpits!)
    pose_ap_ly = float(s_l[1] + torso_h * 0.28)
    pose_ap_ry = float(s_r[1] + torso_h * 0.28)
    ap_clearance = max(10.0, torso_h * (0.045 if is_sleeveless else 0.10))
    min_ap_y = max(collar_max_y + ap_clearance, min(s_l[1], s_r[1]) + torso_h * 0.16)
    max_ap_ly = min(float(y_bot_lim - 28), float(s_l[1]) + torso_h * 0.50)
    max_ap_ry = min(float(y_bot_lim - 28), float(s_r[1]) + torso_h * 0.50)
    max_ap_y = max(max_ap_ly, max_ap_ry)
    if min_ap_y > min(max_ap_ly, max_ap_ry) - 4.0:
        min_ap_y = max(collar_max_y + 10.0, min(max_ap_ly, max_ap_ry) - 8.0)

    def _find_target_armpit(is_left: bool) -> Tuple[Tuple[float, float], Tuple[str, str, float]]:
        ref_x = rib_lx if is_left else rib_rx
        pose_ay = pose_ap_ly if is_left else pose_ap_ry
        max_ap_side = max(min_ap_y + 4.0, max_ap_ly if is_left else max_ap_ry)
        if is_sleeveless:
            # Armhole bottom along outer garment edge between min_ap_y and max_ap_side
            y_lo = int(np.clip(round(min_ap_y), y0 + 2, h - 2))
            y_hi = int(np.clip(round(max_ap_side), y_lo + 4, h - 2))
            best_y = float(np.clip(pose_ay, y_lo, y_hi))
            best_x = ref_x
            found = False
            inward_th = max(5.0, (rib_rx - rib_lx) * 0.07)
            for ry in range(y_hi, y_lo, -1):
                sp = _central_row_span(clean_mask, ry, rib_cx)
                if sp is None:
                    continue
                edge_x = float(sp[0] if is_left else sp[1])
                inward = (edge_x > ref_x + inward_th) if is_left else (edge_x < ref_x - inward_th)
                if inward:
                    best_y = float(min(y_hi, ry + 2))
                    sp_b = _central_row_span(clean_mask, int(round(best_y)), rib_cx)
                    best_x = float((sp_b[0] if is_left else sp_b[1]) if sp_b else ref_x)
                    found = True
                    break
            best_y = max(best_y, min_ap_y)
            # Keep armpit cleanly on its side of ribcage
            if is_left:
                best_x = min(best_x, rib_cx - max(14.0, sh_w * 0.24))
            else:
                best_x = max(best_x, rib_cx + max(14.0, sh_w * 0.24))
            if found and not _point_near_mask(arms_hands, best_x, best_y, radius=5) and not _point_near_mask(hair, best_x, best_y, radius=6):
                return (best_x, best_y), ("observed", "", 0.85)
            rsn = (
                "hair_occluded"
                if _point_near_mask(hair, best_x, best_y, radius=7)
                else "arm_occluded"
                if _point_near_mask(arms_hands, best_x, best_y, radius=7)
                else "pose_inferred"
            )
            return (best_x, best_y), ("inferred", rsn, 0.66)

        # Sleeved tops (`short_sleeve`, `long_sleeve`, `dress`):
        # Scan upward from mid-torso along `clean_mask` (bridged across arm/hair chest slits!)
        # to detect where outer width jumps sharply OR flares steadily outward into the sleeve.
        y_start_s = int(np.clip(round(min(sh_mid[1] + torso_h * 0.52, max_ap_side + 18.0)), y0 + 8, y_bot_lim - 8))
        y_end_s = int(np.clip(round(min_ap_y), y0 + 2, y_start_s - 4))
        jump_th = max(8.0, (rib_rx - rib_lx) * 0.10)
        prev_sp = _central_row_span(clean_mask, y_start_s, rib_cx)
        found_notch = False
        ap_x, ap_y = ref_x, float(np.clip(pose_ay, min_ap_y, max_ap_side))
        edge_by_row: Dict[int, float] = {}
        if prev_sp is not None:
            edge_by_row[y_start_s] = float(prev_sp[0] if is_left else prev_sp[1])
            for ry in range(y_start_s - 1, y_end_s, -1):
                sp = _central_row_span(clean_mask, ry, rib_cx)
                segs = _row_segments(clean_mask, ry)
                if sp is None:
                    continue
                in_anat_band = (float(ry) <= max_ap_side + 4.0)
                if is_left:
                    # Skip rows where hair carves into left chest edge
                    if hair_dil7[ry, int(np.clip(sp[0], 0, w - 1))]:
                        continue
                    edge_by_row[ry] = float(sp[0])
                    if in_anat_band and (prev_sp[0] - sp[0]) > jump_th and abs(prev_sp[0] - ref_x) <= sh_w * 0.30:
                        ap_y = float(np.clip(ry, min_ap_y, max_ap_side))
                        ap_x = float(prev_sp[0])
                        found_notch = True
                        break
                    if in_anat_band and len(segs) >= 2 and any(s1 < sp[0] - 2 for _, s1 in segs) and abs(sp[0] - ref_x) <= sh_w * 0.28:
                        ap_y = float(np.clip(ry, min_ap_y, max_ap_side))
                        ap_x = float(sp[0])
                        found_notch = True
                else:
                    if hair_dil7[ry, int(np.clip(sp[1], 0, w - 1))]:
                        continue
                    edge_by_row[ry] = float(sp[1])
                    if in_anat_band and (sp[1] - prev_sp[1]) > jump_th and abs(prev_sp[1] - ref_x) <= sh_w * 0.30:
                        ap_y = float(np.clip(ry, min_ap_y, max_ap_side))
                        ap_x = float(prev_sp[1])
                        found_notch = True
                        break
                    if in_anat_band and len(segs) >= 2 and any(s0 > sp[1] + 2 for s0, _ in segs) and abs(sp[1] - ref_x) <= sh_w * 0.28:
                        ap_y = float(np.clip(ry, min_ap_y, max_ap_side))
                        ap_x = float(sp[1])
                        found_notch = True
                prev_sp = sp

        # Multi-row angled-sleeve flare fallback: captures real short/boxy sleeves whose
        # underarm slopes outward steadily over 8..16 rows rather than jumping in 1 pixel!
        if not found_notch and len(edge_by_row) >= 16:
            flare_th = max(14.0, (rib_rx - rib_lx) * 0.13)
            scan_hi = min(y_start_s - 2, int(round(max_ap_side)))
            scan_lo = max(y_end_s + 12, int(round(min_ap_y)))
            for ry in range(scan_hi, scan_lo - 1, -1):
                if ry not in edge_by_row:
                    continue
                ex_cur = edge_by_row[ry]
                if abs(ex_cur - ref_x) > sh_w * 0.25:
                    continue
                # Check sustained outward widening over 12..16 rows above `ry`
                ex_up12 = edge_by_row.get(ry - 12)
                ex_up16 = edge_by_row.get(ry - 16)
                ex_up5 = edge_by_row.get(ry - 5)
                if ex_up5 is None or (ex_up12 is None and ex_up16 is None):
                    continue
                d_up5 = (ex_cur - ex_up5) if is_left else (ex_up5 - ex_cur)
                d_up12 = ((ex_cur - ex_up12) if is_left else (ex_up12 - ex_cur)) if ex_up12 is not None else 0.0
                d_up16 = ((ex_cur - ex_up16) if is_left else (ex_up16 - ex_cur)) if ex_up16 is not None else 0.0
                if d_up5 >= 4.0 and max(d_up12, d_up16) >= flare_th:
                    ap_y = float(np.clip(ry, min_ap_y, max_ap_side))
                    ap_x = float(ex_cur)
                    found_notch = True
                    break

        # Keep armpit anchored tightly to ribcage edge (never collapsing onto chest or jumping to cuff!)
        if is_left:
            ap_x = float(np.clip(ap_x, ref_x - sh_w * 0.065, min(ref_x + sh_w * 0.10, rib_cx - sh_w * 0.28)))
        else:
            ap_x = float(np.clip(ap_x, max(ref_x - sh_w * 0.10, rib_cx + sh_w * 0.28), ref_x + sh_w * 0.065))

        occ_hair = _point_near_mask(hair, ap_x, ap_y, radius=7)
        occ_arm = _point_near_mask(arms_hands, ap_x, ap_y, radius=6)
        if found_notch and not occ_arm and not occ_hair:
            return (ap_x, ap_y), ("observed", "", 0.86)
        reason = "hair_occluded" if occ_hair else ("arm_occluded" if occ_arm else "sleeve_merged_with_torso")
        return (ap_x, ap_y), ("inferred", reason, 0.65)

    ap_l_pt, ap_l_meta = _find_target_armpit(True)
    ap_r_pt, ap_r_meta = _find_target_armpit(False)
    # Couple the two armholes in shoulder-relative coordinates. A deep
    # neckline imposes a lower bound on the mesh row, even for inferred pits.
    def _balance_pit(pt, info, other, shoulder, opposite, index):
        offset = pt[1] - shoulder[1]
        peer = other[1] - opposite[1]
        if info[0] == "observed" or offset <= peer + .055 * torso_h:
            return pt, info
        row = int(np.ceil(max(min_ap_y, shoulder[1] + max(.2 * torso_h, peer))))
        span = _central_row_span(torso_mask, row, rib_cx)
        if span and row < pt[1] and abs(span[index] - pt[0]) < .12 * sh_w:
            return (float(span[index]), float(row)), info
        return pt, info

    if is_sleeveless:
        ap_l_pt, ap_l_meta = _balance_pit(ap_l_pt, ap_l_meta, ap_r_pt, s_l, s_r, 0)
        ap_r_pt, ap_r_meta = _balance_pit(ap_r_pt, ap_r_meta, ap_l_pt, s_r, s_l, 1)
    # Look for a widening background wedge between sleeve and torso.
    # Parsing can bridge the narrow tip, so search RGB above the mask split.
    if is_long:
        gray = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2GRAY)
        def wedge(pt, info, sign):
            x, y = map(round, pt)
            radius = max(6, round(.12 * sh_w))
            lo, hi = max(0, x-radius), min(w, x+radius+1)
            top = max(int(np.ceil(min_ap_y)), y-radius)
            depth = max(4, radius//3)
            if top >= y or y+depth >= h or lo >= hi:
                return pt, info
            patch = gray[top:y+depth, lo:hi]
            # Require darker fabric on both flanks and sustained separation.
            floor = max(165, int(np.median(patch))+55)
            bright = patch > floor
            for j in range(y-top):
                cols = np.flatnonzero(bright[j])
                if not len(cols) or cols[0]<2 or cols[-1]>=hi-lo-2:
                    continue
                if len(cols)>depth or bright[j+depth].sum()<depth//2:
                    continue
                if not np.all(bright[j:j+depth].any(axis=1)):
                    continue
                px = lo + int(cols[0] if sign>0 else cols[-1]) - sign
                if abs(px-x) < .08*sh_w and not _point_near_mask(arms_hands, px, top+j, radius=6):
                    return (float(px), float(top+j)), ("inferred", "rgb_sleeve_gap", .68)
            return pt, info
        ap_l_pt, ap_l_meta = wedge(ap_l_pt, ap_l_meta, -1)
        ap_r_pt, ap_r_meta = wedge(ap_r_pt, ap_r_meta, 1)
    pts["armpit_left"] = ap_l_pt
    pts["armpit_right"] = ap_r_pt
    meta["armpit_left"] = ap_l_meta
    meta["armpit_right"] = ap_r_meta

    # On 3/4-pose sleeveless V-necks traced from 2-segment notches, verify positive orientation
    # of V5 neckline fan triangles (`(clp, cl, _chest_l)`, `(cl, cc, _chest_l)`, `(cc, cr, _chest_r)`,
    # `(cr, crp, _chest_r)`) using the exact `_chest_l`/`_chest_r` spine nodes from V5!
    if use_notch_vneck:
        chest_c = (0.5 * (ap_l_pt[0] + ap_r_pt[0]), 0.5 * (ap_l_pt[1] + ap_r_pt[1]))
        chest_l = (0.5 * (ap_l_pt[0] + chest_c[0]), 0.5 * (ap_l_pt[1] + chest_c[1]))
        chest_r = (0.5 * (ap_r_pt[0] + chest_c[0]), 0.5 * (ap_r_pt[1] + chest_c[1]))

        def _tri_cross(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        # Verify/select left collar mid along traced left V-neck edge
        min_cl_dy = max(10.0, (cc_pt[1] - clp_cand[1]) * 0.22)
        if (
            _tri_cross(clp_cand, cl_pt, chest_l) < 12.0
            or _tri_cross(cl_pt, cc_pt, chest_l) < 12.0
            or (cl_pt[1] - clp_cand[1]) < min_cl_dy
        ):
            target_yl = 0.5 * (clp_cand[1] + cc_pt[1])
            valid_l_cands = []
            for ry_n, ls_n, _ in sleeveless_notch_rows:
                if ry_n < clp_cand[1] + min_cl_dy or ry_n > cc_pt[1] - 6.0:
                    continue
                cand_cl = (float(ls_n[1]), float(ry_n))
                if _tri_cross(clp_cand, cand_cl, chest_l) >= 12.0 and _tri_cross(cand_cl, cc_pt, chest_l) >= 12.0:
                    valid_l_cands.append((abs(float(ry_n) - target_yl), cand_cl))
            # If the hair-occluded top-most strap peak leaned right past the strap shaft,
            # also evaluate anchoring the peak at the strap center at top row so the real
            # observed left V-neck edge remains strictly positively oriented!
            if not valid_l_cands and clp_occ:
                for ry_p, ls_p, _ in sleeveless_notch_rows[:6]:
                    cand_peak = (float(ls_p[0] + 0.30 * (ls_p[1] - ls_p[0])), float(ry_p))
                    cands_p = []
                    for ry_n, ls_n, _ in sleeveless_notch_rows:
                        if ry_n < cand_peak[1] + min_cl_dy or ry_n > cc_pt[1] - 6.0:
                            continue
                        cand_cl = (float(ls_n[1]), float(ry_n))
                        if _tri_cross(cand_peak, cand_cl, chest_l) >= 12.0 and _tri_cross(cand_cl, cc_pt, chest_l) >= 12.0:
                            cands_p.append((abs(float(ry_n) - target_yl), cand_cl))
                    if cands_p:
                        cands_p.sort(key=lambda t: t[0])
                        clp_cand = cand_peak
                        pts["collar_left_peak"] = clp_cand
                        valid_l_cands = cands_p
                        break
            if valid_l_cands:
                valid_l_cands.sort(key=lambda t: t[0])
                cl_pt = valid_l_cands[0][1]
                pts["collar_left"] = cl_pt
                occ_cl = bool(hair_dil5[int(np.clip(round(cl_pt[1]), 0, h - 1)), int(np.clip(round(cl_pt[0]), 0, w - 1))])
                meta["collar_left"] = ("inferred", "hair_occluded", 0.58) if occ_cl else ("observed", "", 0.88)
            else:
                # Minimal nudge strictly onto the positive side of `clp_cand -> chest_l`
                dy_pc = max(6.0, chest_l[1] - clp_cand[1])
                t_cl = float(np.clip((cl_pt[1] - clp_cand[1]) / dy_pc, 0.15, 0.85))
                x_chord = clp_cand[0] + t_cl * (chest_l[0] - clp_cand[0])
                new_cl = (max(cl_pt[0], x_chord + 2.5), cl_pt[1])
                disp_cl = float(np.hypot(new_cl[0] - cl_pt[0], new_cl[1] - cl_pt[1]))
                cl_pt = new_cl
                pts["collar_left"] = cl_pt
                if disp_cl > 3.5:
                    meta["collar_left"] = ("inferred", "topology_adjusted", 0.62)

        # Verify/select right collar mid along traced right V-neck edge
        if _tri_cross(cc_pt, cr_pt, chest_r) < 12.0 or _tri_cross(cr_pt, crp_cand, chest_r) < 12.0:
            target_yr = 0.5 * (crp_cand[1] + cc_pt[1])
            valid_r_cands = []
            for ry_n, _, rs_n in sleeveless_notch_rows:
                if ry_n <= crp_cand[1] + 4.0 or ry_n >= cc_pt[1] - 4.0:
                    continue
                cand_cr = (float(rs_n[0]), float(ry_n))
                if _tri_cross(cc_pt, cand_cr, chest_r) >= 15.0 and _tri_cross(cand_cr, crp_cand, chest_r) >= 15.0:
                    valid_r_cands.append((abs(float(ry_n) - target_yr), cand_cr))
            if valid_r_cands:
                valid_r_cands.sort(key=lambda t: t[0])
                cr_pt = valid_r_cands[0][1]
                pts["collar_right"] = cr_pt
                occ_cr = bool(hair_dil5[int(np.clip(round(cr_pt[1]), 0, h - 1)), int(np.clip(round(cr_pt[0]), 0, w - 1))])
                meta["collar_right"] = ("inferred", "hair_occluded", 0.58) if occ_cr else ("observed", "", 0.88)
            else:
                dy_pc = max(6.0, chest_r[1] - crp_cand[1])
                t_cr = float(np.clip((cr_pt[1] - crp_cand[1]) / dy_pc, 0.15, 0.85))
                x_chord = crp_cand[0] + t_cr * (chest_r[0] - crp_cand[0])
                new_cr = (min(cr_pt[0], x_chord - 2.5), cr_pt[1])
                disp_cr = float(np.hypot(new_cr[0] - cr_pt[0], new_cr[1] - cr_pt[1]))
                cr_pt = new_cr
                pts["collar_right"] = cr_pt
                if disp_cr > 3.5:
                    meta["collar_right"] = ("inferred", "topology_adjusted", 0.62)

    # -------------------------------------------------------------------------
    # 4. Shoulders (`shoulder_left`, `shoulder_right`) — strictly outside collar peaks & above armpits!
    # -------------------------------------------------------------------------
    def _find_target_shoulder(is_left: bool) -> Tuple[Tuple[float, float], Tuple[str, str, float]]:
        peak = clp_cand if is_left else crp_cand
        ap = ap_l_pt if is_left else ap_r_pt
        s_pose = s_l if is_left else s_r
        sign = -1.0 if is_left else 1.0

        if is_sleeveless:
            # On sleeveless / V-neck strap tops with a traced 2-segment strap notch,
            # trace the actual outer strap contour slightly below the strap peak
            # (matches source sleeveless strap semantics and hugs slanted 3/4 straps cleanly!).
            if use_notch_vneck:
                dy_pa = max(12.0, ap[1] - peak[1])
                y_sh_lo = peak[1] + 1.0
                y_sh_hi = min(ap[1] - 14.0, peak[1] + max(20.0, dy_pa * 0.34))
                best_clean = None
                best_any = None
                for ry_n, ls_n, rs_n in sleeveless_notch_rows:
                    if not (y_sh_lo <= float(ry_n) <= y_sh_hi):
                        continue
                    sx_c = float(ls_n[0] if is_left else rs_n[1])
                    sy_c = float(ry_n)
                    # Check cap-triangle orientation & minimum distance from collar peak
                    t_c = float(np.clip((sy_c - peak[1]) / dy_pa, 0.0, 1.0))
                    line_x_c = peak[0] + (ap[0] - peak[0]) * t_c
                    outside_cap = (sx_c <= line_x_c - 1.5) if is_left else (sx_c >= line_x_c + 1.5)
                    sep_peak = float(np.hypot(sx_c - peak[0], sy_c - peak[1]))
                    if not outside_cap or sep_peak < 3.5:
                        continue
                    # Prefer points near ~18% down the strap (natural shoulder-strap bend)
                    target_sh_y = peak[1] + dy_pa * 0.18
                    score_c = abs(sy_c - target_sh_y)
                    occ_c = _point_near_mask(hair, sx_c, sy_c, radius=7)
                    if not occ_c:
                        if best_clean is None or score_c < best_clean[0]:
                            best_clean = (score_c, (sx_c, sy_c))
                    if best_any is None or score_c < best_any[0]:
                        best_any = (score_c, (sx_c, sy_c), occ_c)
                if best_clean is not None:
                    return best_clean[1], ("observed", "", 0.88)
                if best_any is not None:
                    return best_any[1], (("inferred", "hair_occluded", 0.62) if best_any[2] else ("observed", "", 0.86))

            # Fallback: find outer edge of the specific strap segment containing `peak`
            strap_band_y = int(np.clip(round(peak[1] + max(3.0, (ap[1] - peak[1]) * 0.12)), y0, int(ap[1]) - 10))
            segs_st = _row_segments(raw_mask, strap_band_y)
            strap_seg = None
            for s0, s1 in segs_st:
                if s0 - 6 <= peak[0] <= s1 + 6:
                    strap_seg = (s0, s1)
                    break
            max_strap_w = max(12.0, sh_w * (0.14 if is_spaghetti else 0.24))
            min_sep = max(6.0, sh_w * (0.05 if is_spaghetti else 0.10))
            if strap_seg is not None:
                raw_sx = float(strap_seg[0] if is_left else strap_seg[1])
            else:
                raw_sx = peak[0] + sign * max(8.0, sh_w * (0.07 if is_spaghetti else 0.14))
            if is_left:
                sx = float(np.clip(raw_sx, max(ap[0] - sh_w * 0.10, peak[0] - max_strap_w), peak[0] - min_sep))
            else:
                sx = float(np.clip(raw_sx, peak[0] + min_sep, min(ap[0] + sh_w * 0.10, peak[0] + max_strap_w)))
            sy_top = _col_top(raw_mask, int(round(sx)), max(0, int(peak[1]) - 6), min(int(ap[1]) - 10, int(peak[1] + max(18.0, (ap[1] - peak[1]) * 0.45))))
            if sy_top is not None:
                sy = float(np.clip(sy_top, max(0.0, peak[1] - 4.0), min(ap[1] - 12.0, peak[1] + max(14.0, (ap[1] - peak[1]) * 0.40))))
                occ_h = _point_near_mask(hair, sx, sy, radius=7)
                return (float(sx), float(sy)), (("inferred", "hair_occluded", 0.62) if occ_h else ("observed", "", 0.86))
            sy = min(peak[1] + max(4.0, (ap[1] - peak[1]) * 0.22), ap[1] - 12.0)
            return (float(sx), float(sy)), ("inferred", "pose_inferred", 0.65)

        # Sleeved top: locate the semantic shoulder-to-sleeve bend (acromion corner) along
        # the upper contour `y_top(x)` stepping outward from `peak` instead of probing a deep
        # fixed row (which slides halfway down the outer sleeve slope!).
        min_dx_sh = max(10, int(round(sh_w * 0.10)))
        max_dx_sh = max(min_dx_sh + 12, int(round(sh_w * 0.56)))
        curve_x: List[int] = []
        curve_y: List[int] = []
        curve_hair: List[bool] = []
        for dx_i in range(4, max_dx_sh + 1):
            xx = int(round(peak[0] + sign * dx_i))
            if not (0 <= xx < w):
                break
            ty = _col_top(raw_mask, xx, max(0, y0 - 4), int(ap[1]) - 8)
            if ty is None:
                if curve_x:
                    break
                continue
            curve_x.append(xx)
            curve_y.append(int(ty))
            curve_hair.append(bool(hair_dil5[ty, xx]))

        # Check if hair covers the upper shoulder zone between collar peak and pose shoulder
        sh_hair_box_x0 = max(0, int(round(min(peak[0], s_pose[0] + sign * sh_w * 0.10))))
        sh_hair_box_x1 = min(w, int(round(max(peak[0], s_pose[0] + sign * sh_w * 0.10))) + 1)
        sh_hair_box_y0 = max(0, int(round(peak[1] - 10)))
        sh_hair_box_y1 = min(h, int(round(min(ap[1] - 6, peak[1] + torso_h * 0.18))))
        hair_in_shoulder_zone = bool(
            sh_hair_box_x1 > sh_hair_box_x0
            and sh_hair_box_y1 > sh_hair_box_y0
            and float((hair[sh_hair_box_y0:sh_hair_box_y1, sh_hair_box_x0:sh_hair_box_x1] > 127).mean()) >= 0.18
        )

        # Anchor pose estimate directly at the anatomical shoulder joint (NOT +12% outward on sleeve!)
        pose_sh_x = float(s_pose[0])
        if is_left:
            pose_sh_x = min(pose_sh_x, peak[0] - max(10.0, sh_w * 0.12))
        else:
            pose_sh_x = max(pose_sh_x, peak[0] + max(10.0, sh_w * 0.12))
        pose_sh_y = float(np.clip(peak[1] + max(4.0, torso_h * 0.04), max(0.0, peak[1]), ap[1] - 12.0))

        # Find shoulder-to-sleeve slope knee on clean upper contour curve
        k_win = max(4, int(round(sh_w * 0.045)))
        knee_pt: Optional[Tuple[float, float]] = None
        knee_occ = False
        if len(curve_x) >= 2 * k_win + 3 and not hair_in_shoulder_zone:
            y_arr = np.array(curve_y, dtype=np.float32)
            # 3-tap median smoothing to remove 1px raster stair-steps while preserving sharp corners
            y_sm = y_arr.copy()
            for ii in range(1, len(y_arr) - 1):
                y_sm[ii] = float(np.median(y_arr[ii - 1 : ii + 2]))
            best_idx = None
            for ii in range(k_win, len(curve_x) - k_win):
                dist_from_peak = abs(curve_x[ii] - peak[0])
                if dist_from_peak < min_dx_sh:
                    continue
                if curve_hair[ii]:
                    continue
                slope_bwd = float(y_sm[ii] - y_sm[ii - k_win]) / float(k_win)
                slope_fwd = float(y_sm[ii + k_win] - y_sm[ii]) / float(k_win)
                # Require sustained downward sleeve drop after the knee (ignores local collar wrinkles!)
                far_idx = min(len(curve_x) - 1, ii + 2 * k_win)
                sustained_drop = float(y_sm[far_idx] - y_sm[ii]) >= float(far_idx - ii) * 0.70
                # Shoulder corner: gentle shoulder seam bends sharply downward onto outer sleeve!
                if sustained_drop and ((slope_fwd >= 0.85 and (slope_fwd - slope_bwd) >= 0.30) or (slope_fwd >= 1.05)):
                    # Verify plausible horizontal alignment relative to pose shoulder / ribcage
                    if abs(curve_x[ii] - pose_sh_x) <= sh_w * 0.26:
                        best_idx = ii
                        break
            if best_idx is not None:
                # Advance from the forward-window trigger to the exact start of the downward drop
                # (prevents firing k_win pixels early on flat shoulder seams!)
                while (
                    best_idx + 1 < len(curve_x) - 1
                    and (not curve_hair[best_idx + 1])
                    and (y_sm[best_idx + 1] <= y_sm[best_idx] + 0.5)
                    and abs(curve_x[best_idx + 1] - pose_sh_x) <= sh_w * 0.34
                ):
                    best_idx += 1
                # If the shoulder top drops immediately onto an angled sleeve cap (step >= 3px),
                # step onto the sleeve-shoulder junction rather than hovering above the seam!
                if (
                    best_idx + 1 < len(curve_x)
                    and (not curve_hair[best_idx + 1])
                    and (curve_y[best_idx + 1] - curve_y[best_idx]) >= 3
                    and (curve_y[best_idx + 1] - curve_y[best_idx]) <= 12
                ):
                    best_idx += 1
                sx_k = float(curve_x[best_idx])
                sy_k = float(np.clip(curve_y[best_idx], max(0.0, peak[1] - 6.0), ap[1] - 12.0))
                occ_h = _point_near_mask(hair, sx_k, sy_k, radius=7)
                knee_pt = (sx_k, sy_k)
                knee_occ = occ_h

        if knee_pt is not None:
            return knee_pt, (("inferred", "hair_occluded", 0.62) if knee_occ else ("observed", "", 0.89))

        # Fallback: probe clean upper contour right at pose_sh_x if unobstructed by hair
        if not hair_in_shoulder_zone:
            sy_top = _col_top(raw_mask, int(np.clip(round(pose_sh_x), 0, w - 1)), max(0, y0 - 4), int(ap[1]) - 10)
            if sy_top is not None:
                sy = float(np.clip(sy_top, max(0.0, peak[1] - 6.0), ap[1] - 12.0))
                occ_h = _point_near_mask(hair, pose_sh_x, sy, radius=7)
                return (float(pose_sh_x), sy), (("inferred", "hair_occluded", 0.60) if occ_h else ("observed", "", 0.86))

        return (
            (float(pose_sh_x), float(pose_sh_y)),
            ("inferred", "hair_occluded" if (hair_in_shoulder_zone or _point_near_mask(hair, pose_sh_x, pose_sh_y, radius=8)) else "pose_inferred", 0.62),
        )

    sh_l_pt, sh_l_meta = _find_target_shoulder(True)
    sh_r_pt, sh_r_meta = _find_target_shoulder(False)

    # Symmetry reconstruction for hair/pose-occluded shoulder when opposite shoulder IS observed!
    if (not is_sleeveless):
        sh_tilt_y = float(s_r[1] - s_l[1])
        if sh_l_meta[0] == "inferred" and sh_r_meta[0] == "observed":
            dx_opp = abs(sh_r_pt[0] - sh_mid[0])
            mir_x = float(np.clip(sh_mid[0] - dx_opp, 2.0, clp_cand[0] - max(8.0, sh_w * 0.08)))
            mir_y = float(np.clip(sh_r_pt[1] - sh_tilt_y, max(0.0, clp_cand[1] - 4.0), ap_l_pt[1] - 12.0))
            sh_l_pt = (mir_x, mir_y)
        elif sh_r_meta[0] == "inferred" and sh_l_meta[0] == "observed":
            dx_opp = abs(sh_mid[0] - sh_l_pt[0])
            mir_x = float(np.clip(sh_mid[0] + dx_opp, crp_cand[0] + max(8.0, sh_w * 0.08), float(w - 3)))
            mir_y = float(np.clip(sh_l_pt[1] + sh_tilt_y, max(0.0, crp_cand[1] - 4.0), ap_r_pt[1] - 12.0))
            sh_r_pt = (mir_x, mir_y)

    # Guarantee positive orientation of cap triangles `(collar_left_peak, armpit_left, shoulder_left)`
    # and `(collar_right_peak, shoulder_right, armpit_right)` so shoulders NEVER flip inward!
    def _ensure_shoulder_outside_cap(
        is_left: bool,
        peak: Tuple[float, float],
        ap: Tuple[float, float],
        sh: Tuple[float, float],
        sh_meta: Tuple[str, str, float],
    ) -> Tuple[Tuple[float, float], Tuple[str, str, float]]:
        dy_pa = max(6.0, ap[1] - peak[1])
        t_sh = float(np.clip((sh[1] - peak[1]) / dy_pa, 0.0, 1.0))
        line_x = peak[0] + (ap[0] - peak[0]) * t_sh
        sx, sy = sh
        cap_th = 1.5 if is_sleeveless else 3.5
        cap_pad = 2.0 if is_sleeveless else 4.0
        if is_left and sx > line_x - cap_th:
            new_sx = line_x - cap_pad
            disp = abs(new_sx - sx)
            sx = new_sx
            if disp > 3.5 and sh_meta[0] == "observed":
                sh_meta = ("inferred", "topology_adjusted", 0.60)
        elif (not is_left) and sx < line_x + cap_th:
            new_sx = line_x + cap_pad
            disp = abs(new_sx - sx)
            sx = new_sx
            if disp > 3.5 and sh_meta[0] == "observed":
                sh_meta = ("inferred", "topology_adjusted", 0.60)
        return (float(sx), float(sy)), sh_meta

    sh_l_pt, sh_l_meta = _ensure_shoulder_outside_cap(True, clp_cand, ap_l_pt, sh_l_pt, sh_l_meta)
    sh_r_pt, sh_r_meta = _ensure_shoulder_outside_cap(False, crp_cand, ap_r_pt, sh_r_pt, sh_r_meta)
    pts["shoulder_left"] = sh_l_pt
    pts["shoulder_right"] = sh_r_pt
    meta["shoulder_left"] = sh_l_meta
    meta["shoulder_right"] = sh_r_meta

    # -------------------------------------------------------------------------
    # 5. Hem 5 points (`hem_left`, `hem_mid_left`, `hem_center`, `hem_mid_right`, `hem_right`)
    # -------------------------------------------------------------------------
    # Determine central torso bottom hem from `torso_mask` (ignoring long sleeves & arm notches!)
    rib_w_eff = max(20.0, rib_rx - rib_lx)
    hem_scan_ys = []
    for f in (-0.34, -0.22, -0.11, 0.0, 0.11, 0.22, 0.34):
        hx = int(np.clip(round(rib_cx + f * rib_w_eff), 0, w - 1))
        hy = _col_bottom(torso_mask, hx, int(max(ap_l_pt[1], ap_r_pt[1])) + 10, y_bot_lim)
        if hy is not None:
            hem_scan_ys.append(hy)
    body_hem_y = float(np.median(hem_scan_ys)) if hem_scan_ys else float(pose_pts["hem_center"][1])
    body_hem_y = max(body_hem_y, max(ap_l_pt[1], ap_r_pt[1]) + max(24.0, torso_h * 0.24))

    # Hem horizontal span sampled across a multi-row lower-torso band strictly ABOVE
    # the shallowest side of the hem (`hem_top_y`), so sloped/tucked-in waistbands or
    # asymmetric hems NEVER collapse `hl_x`/`hr_x` inward across the torso!
    hem_top_y = float(np.percentile(hem_scan_ys, 20)) if len(hem_scan_ys) >= 3 else body_hem_y
    hem_top_y = max(max(ap_l_pt[1], ap_r_pt[1]) + 18.0, hem_top_y)
    band_y_lo = max(int(max(ap_l_pt[1], ap_r_pt[1])) + 10, int(round(hem_top_y - max(18.0, torso_h * 0.14))))
    band_y_hi = max(band_y_lo + 2, int(round(hem_top_y - max(4.0, torso_h * 0.03))))
    valid_hem_spans: List[Tuple[int, int]] = []
    for ry_h in np.linspace(band_y_lo, band_y_hi, 5):
        ry_i = int(np.clip(round(float(ry_h)), 0, h - 1))
        sp_h = _central_row_span(torso_mask, ry_i, rib_cx)
        if (
            sp_h is not None
            and float(sp_h[0]) < rib_cx - rib_w_eff * 0.18
            and float(sp_h[1]) > rib_cx + rib_w_eff * 0.18
        ):
            valid_hem_spans.append(sp_h)

    if valid_hem_spans:
        hl_x = float(np.median([s[0] for s in valid_hem_spans]))
        hr_x = float(np.median([s[1] for s in valid_hem_spans]))
    else:
        hl_x, hr_x = rib_lx, rib_rx

    # Guard against single-side hem collapse on tilted tucked-in waistbands or curved hems
    max_inward_taper = rib_w_eff * (0.35 if is_dress else 0.26)
    max_outward_flare = rib_w_eff * (0.65 if is_dress else 0.30)
    hl_x = float(np.clip(hl_x, rib_lx - max_outward_flare, min(rib_lx + max_inward_taper, rib_cx - max(16.0, sh_w * 0.22))))
    hr_x = float(np.clip(hr_x, max(rib_rx - max_inward_taper, rib_cx + max(16.0, sh_w * 0.22)), rib_rx + max_outward_flare))

    for nm, t in (
        ("hem_left", 0.0),
        ("hem_mid_left", 0.25),
        ("hem_center", 0.50),
        ("hem_mid_right", 0.75),
        ("hem_right", 1.0),
    ):
        hx = hl_x + t * (hr_x - hl_x)
        # Query clean_mask bottom; check if raw_mask bottom matches or is arm-occluded
        hx_i = int(np.clip(round(hx), 0, w - 1))
        y_col_start = int(max(ap_l_pt[1], ap_r_pt[1])) + 10
        hy_clean = _col_bottom(torso_mask, hx_i, y_col_start, y_bot_lim)
        # For outer hem corners, probe 2..4px inward if the outer corner column sits right on a slight taper
        if hy_clean is None and nm in ("hem_left", "hem_right"):
            in_dir = 1 if nm == "hem_left" else -1
            for dx_in in (2, 4, 6):
                hy_try = _col_bottom(torso_mask, int(np.clip(hx_i + in_dir * dx_in, 0, w - 1)), y_col_start, y_bot_lim)
                if hy_try is not None:
                    hy_clean = hy_try
                    break
        hy_raw = _col_bottom(raw_mask, hx_i, y_col_start, y_bot_lim)
        if hy_clean is not None:
            hy = float(hy_clean)
            if hy_raw is None or abs(hy_clean - hy_raw) > 8:
                st, rsn, cf = "inferred", "arm_occluded", 0.60
            else:
                st, rsn, cf = "observed", "", 0.88
        else:
            hy = body_hem_y
            st, rsn, cf = "inferred", "pose_inferred", 0.58
        # Allow natural gentle hem curve while clamping arm cutouts / bloused tucked folds
        # so side_upper->waist->hem triangles never pinch below V5 0.20x compression!
        ap_side_y = ap_l_pt[1] if t < 0.5 else ap_r_pt[1]
        hem_dev_frac = 0.11 if analysis.tucked_in_detected else 0.125
        hy_min_allow = max(ap_side_y + 24.0, body_hem_y - torso_h * hem_dev_frac)
        hy_max_allow = min(float(h - 2), body_hem_y + torso_h * hem_dev_frac)
        hy = float(np.clip(hy, hy_min_allow, max(hy_min_allow, hy_max_allow)))
        pts[nm] = (float(hx), hy)
        meta[nm] = (st, rsn, cf)

    # -------------------------------------------------------------------------
    # 6. Side seams (`side_upper_*`, `waist_*`, and `hip_*`/`skirt_mid_*` for dress)
    #    Computed per-side between each side's own armpit and hem so asymmetric
    #    poses never pinch `armpit -> side_upper` or `waist -> hem` below 0.20x!
    # -------------------------------------------------------------------------
    span_h_l = max(28.0, pts["hem_left"][1] - ap_l_pt[1])
    span_h_r = max(28.0, pts["hem_right"][1] - ap_r_pt[1])

    def _extract_side_pair(frac: float, l_name: str, r_name: str) -> None:
        ry_l = int(np.clip(round(ap_l_pt[1] + span_h_l * frac), int(ap_l_pt[1]) + 8, int(pts["hem_left"][1]) - 8))
        ry_r = int(np.clip(round(ap_r_pt[1] + span_h_r * frac), int(ap_r_pt[1]) + 8, int(pts["hem_right"][1]) - 8))
        interp_lx = ap_l_pt[0] + frac * (pts["hem_left"][0] - ap_l_pt[0])
        interp_rx = ap_r_pt[0] + frac * (pts["hem_right"][0] - ap_r_pt[0])

        # Left side
        max_side_dev = max(sh_w * 0.34, (rib_rx - rib_lx) * 0.32)
        sp_raw_l = _central_row_span(cv2.bitwise_and(raw_mask, torso_corridor), ry_l, rib_cx)
        sp_clean_l = _central_row_span(torso_mask, ry_l, rib_cx)
        if sp_clean_l is not None and abs(sp_clean_l[0] - interp_lx) <= max_side_dev:
            lx = float(sp_clean_l[0])
            lx_out_i = int(np.clip(round(lx) - 3, 0, w - 1))
            on_internal_split_l = bool(is_long and raw_b[ry_l, lx_out_i])
            occ_arm = _point_near_mask(arms_hands, lx, ry_l, radius=7) or (
                sp_raw_l is None or abs(sp_raw_l[0] - sp_clean_l[0]) > 8
            )
            if on_internal_split_l:
                meta[l_name] = ("inferred", "sleeve_merged_with_torso", 0.64)
            elif occ_arm:
                lx = 0.5 * lx + 0.5 * interp_lx if sp_raw_l is not None else interp_lx
                meta[l_name] = ("inferred", "arm_occluded", 0.62)
            else:
                meta[l_name] = ("observed", "", 0.87)
        else:
            lx = interp_lx
            meta[l_name] = ("inferred", "arm_occluded" if analysis.arm_occlusion_detected else "pose_inferred", 0.60)
        pts[l_name] = (float(lx), float(ry_l))

        # Right side
        sp_raw_r = _central_row_span(cv2.bitwise_and(raw_mask, torso_corridor), ry_r, rib_cx)
        sp_clean_r = _central_row_span(torso_mask, ry_r, rib_cx)
        if sp_clean_r is not None and abs(sp_clean_r[1] - interp_rx) <= max_side_dev:
            rx = float(sp_clean_r[1])
            rx_out_i = int(np.clip(round(rx) + 3, 0, w - 1))
            on_internal_split_r = bool(is_long and raw_b[ry_r, rx_out_i])
            occ_arm = _point_near_mask(arms_hands, rx, ry_r, radius=7) or (
                sp_raw_r is None or abs(sp_raw_r[1] - sp_clean_r[1]) > 8
            )
            if on_internal_split_r:
                meta[r_name] = ("inferred", "sleeve_merged_with_torso", 0.64)
            elif occ_arm:
                rx = 0.5 * rx + 0.5 * interp_rx if sp_raw_r is not None else interp_rx
                meta[r_name] = ("inferred", "arm_occluded", 0.62)
            else:
                meta[r_name] = ("observed", "", 0.87)
        else:
            rx = interp_rx
            meta[r_name] = ("inferred", "arm_occluded" if analysis.arm_occlusion_detected else "pose_inferred", 0.60)
        pts[r_name] = (float(rx), float(ry_r))

    if is_dress:
        _extract_side_pair(0.16, "side_upper_left", "side_upper_right")
        _extract_side_pair(0.32, "waist_left", "waist_right")
        _extract_side_pair(0.54, "hip_left", "hip_right")
        _extract_side_pair(0.76, "skirt_mid_left", "skirt_mid_right")
    else:
        _extract_side_pair(0.32, "side_upper_left", "side_upper_right")
        _extract_side_pair(0.64, "waist_left", "waist_right")

        # A narrow sleeve gap can start just below the nominal side node.
        # Follow the torso flank toward a visible waist. RGB alone cannot
        # certify a seam, so keep this adjustment out of ground truth.
        if is_long:
            for side, inward in (("left", 1), ("right", -1)):
                key, waist = "side_upper_" + side, "waist_" + side
                if meta[key][1] != "sleeve_merged_with_torso" or meta[waist][0] != "observed":
                    continue
                x, y = map(round, pts[key])
                wx, wy = map(round, pts[waist])
                radius = max(6, round(.12 * sh_w))
                lo, hi = max(0, x-radius), min(w, x+radius)
                if hi-lo < 14 or y < 0 or wy-y < 24:
                    continue
                trace = []
                for row in range(y, min(y+radius+8, (y+wy)//2, h)):
                    line = gray[row, lo:hi]
                    bright = np.flatnonzero(line > 155)
                    if (2 <= bright.size <= radius//2 and bright[-1]-bright[0]+1 == bright.size
                            and bright[0] >= 5 and bright[-1]+5 < len(line)
                            and max(line[bright[0]-5], line[bright[-1]+5]) < 95):
                        px = lo + int(bright[-1] if inward == 1 else bright[0]) + inward
                        if (abs(px-wx) < radius and not analysis.occluder_masks["gt_excluded"][row, px]
                                and (not trace or abs(px-trace[-1][0]) <= 2)):
                            trace.append((px, row))
                            if len(trace) == 8:
                                pts[key] = tuple(map(float, trace[0]))
                                meta[key] = ("inferred", "rgb_sleeve_gap", .64)
                                break
                            continue
                    trace.clear()

    # -------------------------------------------------------------------------
    # 7. Sleeves (ONLY when schema has sleeves: `short_sleeve`, `long_sleeve`, `dress`)
    # -------------------------------------------------------------------------
    def _build_torso_chain(side: str) -> List[Tuple[float, float]]:
        keys_c = (
            [f"armpit_{side}", f"side_upper_{side}", f"waist_{side}", f"hip_{side}", f"skirt_mid_{side}", f"hem_{side}"]
            if is_dress
            else [f"armpit_{side}", f"side_upper_{side}", f"waist_{side}", f"hem_{side}"]
        )
        chain = [pts[k] for k in keys_c if k in pts]
        chain.sort(key=lambda p: p[1])
        return chain

    if not is_sleeveless:
        torso_chain_l = _build_torso_chain("left")
        torso_chain_r = _build_torso_chain("right")
        sl_l, sl_l_meta = _trace_pose_arm_sleeve(
            raw_mask=raw_mask,
            arms_hands=arms_hands,
            side="left",
            s_pt=s_l,
            e_pt=e_l,
            w_pt=w_l,
            armpit_pt=pts["armpit_left"],
            shoulder_pt=pts["shoulder_left"],
            garment_type=gt,
            torso_chain=torso_chain_l,
            sh_w=sh_w,
            vis_elbow=vis_el_l,
            vis_wrist=vis_wr_l,
            u_x=u_x,
            u_y=u_y,
        )
        sl_r, sl_r_meta = _trace_pose_arm_sleeve(
            raw_mask=raw_mask,
            arms_hands=arms_hands,
            side="right",
            s_pt=s_r,
            e_pt=e_r,
            w_pt=w_r,
            armpit_pt=pts["armpit_right"],
            shoulder_pt=pts["shoulder_right"],
            garment_type=gt,
            torso_chain=torso_chain_r,
            sh_w=sh_w,
            vis_elbow=vis_el_r,
            vis_wrist=vis_wr_r,
            u_x=u_x,
            u_y=u_y,
        )
        pts.update(sl_l)
        pts.update(sl_r)
        meta.update(sl_l_meta)
        meta.update(sl_r_meta)

    # -------------------------------------------------------------------------
    # 8. Piecewise-Linear Non-Crossing Sleeve Guard (ZERO linear ray extrapolation!)
    #    Keeps sleeves anchored tightly to arms while preserving V5 mesh orientation.
    # -------------------------------------------------------------------------
    pts = {k: pts[k] for k in order}
    pre_guard_pts = dict(pts)

    if not is_sleeveless:
        torso_chain_l = _build_torso_chain("left")
        torso_chain_r = _build_torso_chain("right")
        pad_sep = max(3.5, sh_w * 0.025)
        min_w_sl = max(9.0, sh_w * 0.085)

        def _guard_sleeve_side(side: str, chain: Sequence[Tuple[float, float]]) -> None:
            is_l = (side == "left")
            sh = pts[f"shoulder_{side}"]
            ap = pts[f"armpit_{side}"]
            dy_sa = max(6.0, ap[1] - sh[1])
            dx_sa = ap[0] - sh[0]
            pairs = (
                ((f"elbow_inner_{side}", f"elbow_outer_{side}"), (f"cuff_inner_{side}", f"cuff_outer_{side}"))
                if is_long
                else ((f"cuff_inner_{side}", f"cuff_outer_{side}"),)
            )
            for idx_p, (in_k, out_k) in enumerate(pairs):
                if in_k not in pts or out_k not in pts:
                    continue
                ix, iy = pts[in_k]
                ox, oy = pts[out_k]
                # 1) Piecewise-linear torso boundary AT row `iy` (never global min/max or extrapolated ray!)
                tx = _torso_edge_at_y(iy, chain)
                lim_x = (tx - pad_sep) if is_l else (tx + pad_sep)
                # Below the hem there is no torso wall. The segment checks
                # below still protect the actual elbow-to-cuff path.
                if idx_p and iy > chain[-1][1] + pad_sep:
                    lim_x = ix
                # 2) ONLY for the upper sleeve joint directly connected to `(shoulder, armpit)` triangle,
                #    ensure positive orientation on the arm side of segment `shoulder -> armpit`!
                if idx_p == 0:
                    # Clamp effective slope so a slightly narrow shoulder never shoots elbow far outward
                    clamped_slope = float(np.clip(dx_sa / dy_sa, -0.35, 0.35))
                    ray_x = ap[0] + clamped_slope * max(0.0, iy - ap[1])
                    if is_l:
                        # Left triangle `(sh_l, ap_l, in_l)` requires `in_l` strictly left of `sh_l -> ap_l`
                        exact_ray = sh[0] + dx_sa * ((iy - sh[1]) / dy_sa)
                        if exact_ray > tx - sh_w * 0.35:
                            lim_x = min(lim_x, exact_ray - 3.0)
                        else:
                            lim_x = min(lim_x, ray_x - 3.0)
                    else:
                        exact_ray = sh[0] + dx_sa * ((iy - sh[1]) / dy_sa)
                        if exact_ray < tx + sh_w * 0.35:
                            lim_x = max(lim_x, exact_ray + 3.0)
                        else:
                            lim_x = max(lim_x, ray_x + 3.0)

                if is_l:
                    if ix > lim_x:
                        ix = lim_x
                    if ox > ix - min_w_sl:
                        ox = ix - min_w_sl
                else:
                    if ix < lim_x:
                        ix = lim_x
                    if ox < ix + min_w_sl:
                        ox = ix + min_w_sl
                pts[in_k] = (ix, iy)
                pts[out_k] = (ox, oy)

            # For long_sleeve, verify lower quad `(el_out, el_in, cu_in, cu_out)` and upper quad
            # `(sh, ap, el_in, el_out)` are non-crossing and non-flipped
            if is_long:
                eo_k, ei_k = f"elbow_outer_{side}", f"elbow_inner_{side}"
                co_k, ci_k = f"cuff_outer_{side}", f"cuff_inner_{side}"
                if all(k in pts for k in (eo_k, ei_k, co_k, ci_k)):
                    # Keep outer sleeve points strictly outside inner sleeve points along X
                    for ok_k, ik_k in ((eo_k, ei_k), (co_k, ci_k)):
                        ox, oy = pts[ok_k]
                        ix, iy = pts[ik_k]
                        if is_l and ox > ix - min_w_sl:
                            pts[ok_k] = (ix - min_w_sl, oy)
                        elif (not is_l) and ox < ix + min_w_sl:
                            pts[ok_k] = (ix + min_w_sl, oy)
                    # Exact segment-intersection check between sleeve inner edges and ALL torso
                    # side edges (`armpit -> side_upper -> waist -> hem`): nudge ONLY the
                    # colliding sleeve joint outward by the minimal step until 0 crossings remain!
                    torso_segs = [
                        (np.array(chain[i], dtype=np.float32), np.array(chain[i + 1], dtype=np.float32))
                        for i in range(len(chain) - 1)
                    ]
                    sign_s = -1.0 if is_l else 1.0
                    for _ in range(18):
                        ap_arr = np.array(pts[f"armpit_{side}"], dtype=np.float32)
                        el_in_arr = np.array(pts[ei_k], dtype=np.float32)
                        cu_in_arr = np.array(pts[ci_k], dtype=np.float32)
                        hit_upper = any(
                            _segments_intersect(ap_arr, el_in_arr, ta, tb)
                            for ta, tb in torso_segs[1:]  # skip segment sharing armpit endpoint
                        )
                        hit_lower = any(
                            _segments_intersect(el_in_arr, cu_in_arr, ta, tb)
                            for ta, tb in torso_segs
                        )
                        if not hit_upper and not hit_lower:
                            break
                        if hit_upper:
                            pts[ei_k] = (pts[ei_k][0] + sign_s * 3.5, pts[ei_k][1])
                            pts[eo_k] = (pts[eo_k][0] + sign_s * 3.5, pts[eo_k][1])
                        if hit_lower:
                            pts[ci_k] = (pts[ci_k][0] + sign_s * 3.5, pts[ci_k][1])
                            pts[co_k] = (pts[co_k][0] + sign_s * 3.5, pts[co_k][1])
                            # Also nudge elbow slightly if cuff alone didn't clear a middle bulge
                            if not hit_upper:
                                el_in_arr2 = np.array(pts[ei_k], dtype=np.float32)
                                cu_in_arr2 = np.array(pts[ci_k], dtype=np.float32)
                                if any(_segments_intersect(el_in_arr2, cu_in_arr2, ta, tb) for ta, tb in torso_segs):
                                    pts[ei_k] = (pts[ei_k][0] + sign_s * 2.0, pts[ei_k][1])
                                    pts[eo_k] = (pts[eo_k][0] + sign_s * 2.0, pts[eo_k][1])

        _guard_sleeve_side("left", torso_chain_l)
        _guard_sleeve_side("right", torso_chain_r)

        if gt == "long_sleeve":
            for side, elbow, wrist, chain in (
                ("left", e_l, w_l, torso_chain_l), ("right", e_r, w_r, torso_chain_r)
            ):
                outer, inner = (f"cuff_{edge}_{side}" for edge in ("outer", "inner"))
                sign = -1 if side == "left" else 1
                crossed = meta[outer][1] == "arm_occluded"
                if not crossed and meta[outer][1] != "weak_cuff":
                    continue
                # A crossed sleeve cannot extend through the torso polygon.
                # Terminate the mesh at the last exposed section, never as GT.
                if crossed:
                    if sign * (wrist[0]-elbow[0]) > -.45*sh_w:
                        continue
                    start = int(elbow[1] + .1*sh_w)
                    stop = min(raw_mask.shape[0], int(start + .35*sh_w))
                else:
                    start = int(wrist[1])
                    stop = min(raw_mask.shape[0], int(start + .085*sh_w))
                for row in reversed(range(max(0, start), stop)):
                    xs = np.flatnonzero(raw_mask[row] > 127)
                    if crossed:
                        xs = xs[sign*(xs-_torso_edge_at_y(row, chain)) > pad_sep]
                    for run in np.split(xs, np.flatnonzero(np.diff(xs)>1)+1):
                        if len(run) < (.1 if crossed else .05)*sh_w or len(run) > .25*sh_w:
                            continue
                        if not crossed and (abs(run.mean()-wrist[0]) > .08*sh_w
                                            or len(run) >= min_w_sl):
                            continue
                        a, b = (run[-1], run[0]) if sign > 0 else (run[0], run[-1])
                        candidate = dict(pts)
                        if crossed:
                            joint = f"elbow_outer_{side}"
                            jx, jy = pts[joint]
                            candidate[joint] = (jx, min(jy, float(elbow[1] + .04*sh_w)))
                        candidate[outer], candidate[inner] = (float(a), float(row)), (float(b), float(row))
                        if _check_polygon_self_intersections(candidate, gt):
                            continue
                        pts = candidate
                        meta[outer] = meta[inner] = ("inferred", "arm_occluded" if crossed else "narrow_cuff", .45)
                        break
                    else:
                        continue
                    break

        # For short sleeves / dress sleeves:
        # 1) Prevent `armpit -> cuff_inner` from crossing torso side edges (`side_upper -> waist -> hem`)
        # 2) Ensure `cuff_inner` stays strictly below `armpit -> cuff_outer` chord by >= 1.5 px so
        #    anatomical triangle `(armpit_right, cuff_outer_right, cuff_inner_right)` NEVER flips,
        #    while staying tight on the cuff hem (never pushing far downward onto bare arm!).
        if gt in ("short_sleeve", *DRESS_TYPES):
            for side, chain in (("left", torso_chain_l), ("right", torso_chain_r)):
                ap_k, co_k, ci_k = f"armpit_{side}", f"cuff_outer_{side}", f"cuff_inner_{side}"
                if ap_k in pts and co_k in pts and ci_k in pts:
                    sign_s = -1.0 if side == "left" else 1.0
                    torso_segs = [
                        (np.array(chain[i], dtype=np.float32), np.array(chain[i + 1], dtype=np.float32))
                        for i in range(len(chain) - 1)
                    ]
                    for _ in range(28):
                        ap_arr = np.array(pts[ap_k], dtype=np.float32)
                        ci_arr = np.array(pts[ci_k], dtype=np.float32)
                        co_arr = np.array(pts[co_k], dtype=np.float32)
                        hit_ap = any(_segments_intersect(ap_arr, ci_arr, ta, tb) for ta, tb in torso_segs[1:])
                        hit_cuff = any(_segments_intersect(ci_arr, co_arr, ta, tb) for ta, tb in torso_segs)
                        if not hit_ap and not hit_cuff:
                            break
                        # If `cuff_inner` hangs below a wide `side_upper` bulge, raising `ci_y`
                        # toward armpit height clears the torso segment directly without shooting
                        # the cuff horizontally off the arm!
                        cur_ci_x, cur_ci_y = pts[ci_k]
                        cur_co_x, cur_co_y = pts[co_k]
                        if cur_ci_y > pts[ap_k][1] + 6.0:
                            dy_up = min(5.0, cur_ci_y - (pts[ap_k][1] + 4.0))
                            pts[ci_k] = (cur_ci_x + sign_s * 1.5, cur_ci_y - dy_up)
                            pts[co_k] = (cur_co_x + sign_s * 1.5, max(pts[f"shoulder_{side}"][1] + 14.0, cur_co_y - dy_up * 0.8))
                        else:
                            pts[ci_k] = (cur_ci_x + sign_s * 3.5, cur_ci_y)
                            pts[co_k] = (cur_co_x + sign_s * 3.5, cur_co_y)

                    ax, ay = pts[ap_k]
                    ox, oy = pts[co_k]
                    ix, iy = pts[ci_k]
                    # Prevent duplicate/near-coincident points between cuff_inner and side_upper
                    su_k = f"side_upper_{side}"
                    if su_k in pts:
                        sux, suy = pts[su_k]
                        if float(np.hypot(ix - sux, iy - suy)) < 8.5:
                            ix = sux + sign_s * 9.5
                            if side == "left":
                                ox = min(ox, ix - min_w_sl)
                            else:
                                ox = max(ox, ix + min_w_sl)
                            pts[ci_k] = (ix, iy)
                            pts[co_k] = (ox, oy)
                    denom = (ox - ax) if side == "right" else (ax - ox)
                    if denom > 2.0:
                        t_c = float(np.clip(abs(ix - ax) / denom, 0.0, 1.0))
                        chord_y = ay + t_c * (oy - ay)
                        if iy < chord_y + 1.5:
                            pts[ci_k] = (ix, chord_y + 1.5)

        # Downgrade provenance of ANY point moved > 3.5 px by the topology guard so
        # guard-adjusted points NEVER masquerade as observed contour GT!
        for k in order:
            if k in pre_guard_pts and k in meta and meta[k][0] == "observed":
                disp = float(
                    np.hypot(pts[k][0] - pre_guard_pts[k][0], pts[k][1] - pre_guard_pts[k][1])
                )
                if disp > 3.5:
                    meta[k] = ("inferred", "topology_adjusted", 0.58)

    # -------------------------------------------------------------------------
    # 9. Final per-landmark occlusion & boundary-clarity audit (NEVER mark occluded as GT!)
    # -------------------------------------------------------------------------
    max_obs_contour_dist = min(7.5, max(4.5, sh_w * 0.032))
    landmarks = {}
    for sp in specs:
        px, py = pts[sp.id]
        st, rsn, conf = meta.get(sp.id, ("inferred", "pose_inferred", 0.55))
        occ_rsn, occ_pen = _check_point_occlusion(px, py, sp.region, analysis)
        # A shoulder seam may be supported by a visible edge beside the
        # exclusion margin. Keep the fit anchor at the anatomical junction
        # (moving it onto a narrow strap can flip a triangle), never as GT.
        if (st == "observed" and sp.region == "shoulder" and occ_rsn == "gt_excluded_boundary"
                and not analysis.occluder_masks["combined"][round(py), round(px)]):
            edge = analysis.observed_contour_points
            d2 = (edge[:, 0] - px)**2 + (edge[:, 1] - py)**2
            for cx, cy in edge[d2 <= min(7.5, 0.08 * sh_w)**2].astype(int):
                if (analysis.observed_valid_mask[cy, cx]
                        and not _check_point_occlusion(cx, cy, sp.region, analysis)[0]):
                    occ_rsn = ""
                    rsn = "shoulder_exclusion_margin"
                    break
        if occ_rsn:
            # Always downgrade to inferred if sitting on an occluded / tucked / unclear boundary!
            st = "inferred"
            if not rsn:
                rsn = occ_rsn
            conf = max(0.32, min(conf, 0.90 - occ_pen))

        dist = (
            _nearest_point_distance(analysis.observed_contour_points, px, py)
            if st == "observed"
            else None
        )
        # If claimed observed but far from any unoccluded observed contour pixel, downgrade!
        if st == "observed" and (dist is None or dist > max_obs_contour_dist):
            st = "inferred"
            rsn = rsn or "far_from_observed_contour"
            conf = min(conf, 0.60)
            dist = None

        landmarks[sp.id] = SemanticLandmarkPoint(
            name=sp.id,
            region=sp.region,
            x=float(px),
            y=float(py),
            status=st,
            confidence=conf,
            occlusion_reason=rsn,
            is_ground_truth_valid=(st == "observed" and rsn == ""),
            boundary_dist_px=dist,
        )

    crosses = _check_polygon_self_intersections(pts, gt, prefix="target")
    contour_keys = [k for k in get_contour_order(gt) if k in pts]
    sem_poly = np.array([pts[k] for k in contour_keys], dtype=np.float32)

    obs_cnt = sum(1 for lm in landmarks.values() if lm.status == "observed")
    inf_cnt = sum(1 for lm in landmarks.values() if lm.status == "inferred")
    gt_cnt = sum(1 for lm in landmarks.values() if lm.is_ground_truth_valid)
    errors = [f"target_self_intersections:{len(crosses)}"] if crosses else []

    return TargetGeometryResult(
        garment_type=gt,
        category=category,
        mask_analysis=analysis,
        semantic_polygon=sem_poly,
        landmarks=landmarks,
        points_dict=pts,
        bbox=analysis.bbox,
        observed_count=obs_cnt,
        inferred_count=inf_cnt,
        ground_truth_valid_count=gt_cnt,
        valid_topology=(len(crosses) == 0),
        self_intersections=crosses,
        flags=list(analysis.flags),
        errors=errors,
    )


# =============================================================================
# End-to-End M02.3 Bundle (Reuses M02.2 Gate + Geometry Validation V5)
# =============================================================================
def extract_target_geometry_bundle(
    person_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    pose: PoseResult,
    parsing: Optional[HumanParsingResult],
    soft_alpha: Optional[np.ndarray] = None,
    segmentation_info: Optional[SegmentationResult] = None,
    compatibility: Optional[CompatibilityDecision] = None,
    enforce_compatibility_gate: bool = True,
    adjustments: Optional[ManualAdjustments] = None,
    garment_type_override: Optional[str] = None,
) -> GeometryExtractionBundle:
    """Run complete M02.3 source + target geometry extraction with M02.2 gating and V5 validation."""
    t0 = time.perf_counter()

    if compatibility is None:
        compatibility = assess_garment_compatibility(
            person_rgb=person_rgb,
            garment_rgb=garment_rgb,
            garment_mask=garment_mask,
            pose=pose,
            parsing=parsing if (parsing is not None and parsing.available) else None,
            soft_alpha=soft_alpha,
            segmentation_info=segmentation_info,
        )

    blocked = bool(
        enforce_compatibility_gate
        and adjustments is None
        and not compatibility.auto_fit_allowed
    )

    gt = (
        garment_type_override
        or compatibility.recommended_garment_type
        or "short_sleeve"
    ).lower().strip()
    if gt == "unknown":
        gt = "short_sleeve"

    source_res = extract_source_geometry(
        garment_rgb=garment_rgb,
        garment_mask=garment_mask,
        garment_type=gt,
        product_profile=compatibility.product_profile,
    )
    target_res = extract_target_geometry(
        person_rgb=person_rgb,
        pose=pose,
        parsing=parsing,
        garment_type=gt,
        garment_dict=source_res.points_dict,
        person_profile=compatibility.person_profile,
    )

    # Build MatchedLandmarks preserving exact global+local manual edit semantics
    specs = get_schema(gt)
    order = [s.id for s in specs]
    adj = adjustments or ManualAdjustments()
    gh, gw = garment_mask.shape[:2]
    ih, iw = pose.image_shape

    garment_dict: Dict[str, Tuple[float, float]] = {}
    for name in order:
        gx, gy = source_res.points_dict[name]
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

    auto_arr = np.array([target_res.points_dict[n] for n in order], dtype=np.float32)
    center = (float(auto_arr[:, 0].mean()), float(auto_arr[:, 1].mean()))

    body_dict: Dict[str, Tuple[float, float]] = {}
    for name in order:
        ax, ay = target_res.points_dict[name]
        if adj.point_deltas and name in adj.point_deltas:
            dlx, dly = adj.point_deltas[name]
            if np.isfinite(dlx) and np.isfinite(dly):
                ax += float(dlx)
                ay += float(dly)
        tx, ty = apply_global_transform_point((ax, ay), name, center, adj)
        if adj.point_overrides and name in adj.point_overrides:
            ox, oy = adj.point_overrides[name]
            if np.isfinite(ox) and np.isfinite(oy):
                tx, ty = float(ox), float(oy)
        body_dict[name] = (
            float(np.clip(tx, -0.35 * iw, 1.35 * iw)),
            float(np.clip(ty, -0.35 * ih, 1.35 * ih)),
        )

    matched = MatchedLandmarks(
        names=order,
        garment_points=np.array([garment_dict[n] for n in order], dtype=np.float32),
        body_points=np.array([body_dict[n] for n in order], dtype=np.float32),
        garment_dict=garment_dict,
        body_dict=body_dict,
        garment_bbox=source_res.bbox,
        garment_type=gt,
        fit_preset="match_old_garment",
        specs=specs,
        body_auto_dict=dict(target_res.points_dict),
        garment_auto_dict=dict(source_res.points_dict),
        transform_center=center,
        hem_clipped=target_res.mask_analysis.hem_border_clipped,
        warning="",
    )

    # Unmodified Geometry Validation V5 check!
    validation = validate_warp_mesh(matched)

    # Compute transparent extraction quality metrics (NEVER using occluded pixels as GT!)
    poly_mask = np.zeros((ih, iw), dtype=np.uint8)
    if gt in PANTS_TYPES:
        # Pants/shorts have a two-leg topology whose `CONTOUR_ORDERS` is not a simple
        # single polygon; rasterize the anatomical mesh triangles directly for true area!
        _, dst_mesh_pts, mesh_tris, _ = build_anatomical_mesh(matched)
        for i0, i1, i2 in mesh_tris:
            tri_poly = np.rint(dst_mesh_pts[[i0, i1, i2]]).astype(np.int32)
            cv2.fillConvexPoly(poly_mask, tri_poly, 255)
    elif target_res.semantic_polygon.shape[0] >= 3:
        cv2.fillPoly(poly_mask, [np.rint(target_res.semantic_polygon).astype(np.int32)], 255)
    poly_b = poly_mask > 127
    raw_b = target_res.mask_analysis.raw_target_mask > 127
    obs_b = target_res.mask_analysis.observed_valid_mask > 127
    gt_exc_b = target_res.mask_analysis.occluder_masks.get(
        "gt_excluded", target_res.mask_analysis.occluder_masks["combined"]
    ) > 127

    # Polygon IoU against raw target mask AND strictly unoccluded region
    # (excluding ALL occluders, unclear boundaries, and frame borders!)
    unocc_domain = ~gt_exc_b
    inter_raw = int((poly_b & raw_b).sum())
    union_raw = max(1, int((poly_b | raw_b).sum()))
    poly_iou_raw = float(inter_raw) / float(union_raw) if int(raw_b.sum()) > 0 else 0.0

    inter_unocc = int((poly_b & obs_b & unocc_domain).sum())
    union_unocc = max(1, int(((poly_b & unocc_domain) | (obs_b & unocc_domain)).sum()))
    poly_iou_unoccluded = float(inter_unocc) / float(union_unocc) if int(obs_b.sum()) > 0 else 0.0

    # Observed target landmark distance to unoccluded observed boundary (CONTOUR error only!)
    torso = pose.get_image_ordered_torso() if pose.detected else {}
    sh_w_px = max(
        20.0,
        float(
            np.linalg.norm(
                np.array(torso.get("shoulder_right", (iw * 0.7, ih * 0.25)))
                - np.array(torso.get("shoulder_left", (iw * 0.3, ih * 0.25)))
            )
        ),
    )
    obs_dists = [
        lm.boundary_dist_px
        for lm in target_res.landmarks.values()
        if lm.is_ground_truth_valid and lm.boundary_dist_px is not None
    ]
    mean_obs_boundary_err_px = float(np.mean(obs_dists)) if obs_dists else None
    median_obs_boundary_err_px = float(np.median(obs_dists)) if obs_dists else None
    obs_boundary_nme = (
        float(mean_obs_boundary_err_px / sh_w_px) if mean_obs_boundary_err_px is not None else None
    )

    # Independent Pose-based sleeve-to-arm-bone alignment metric (independent of parsing contour!)
    sleeve_drifts_px: List[float] = []
    if pose.detected and gt in ("short_sleeve", "long_sleeve", *DRESS_TYPES):
        t_pts = target_res.points_dict
        for side in ("left", "right"):
            s_p = np.array(torso[f"shoulder_{side}"], dtype=np.float32)
            e_p = np.array(torso[f"elbow_{side}"], dtype=np.float32)
            w_p = np.array(torso[f"wrist_{side}"], dtype=np.float32)
            if gt == "long_sleeve":
                if f"elbow_outer_{side}" in t_pts and f"elbow_inner_{side}" in t_pts:
                    el_m = 0.5 * (np.array(t_pts[f"elbow_outer_{side}"]) + np.array(t_pts[f"elbow_inner_{side}"]))
                    sleeve_drifts_px.append(float(np.linalg.norm(el_m - e_p)))
                if f"cuff_outer_{side}" in t_pts and f"cuff_inner_{side}" in t_pts:
                    cu_m = 0.5 * (np.array(t_pts[f"cuff_outer_{side}"]) + np.array(t_pts[f"cuff_inner_{side}"]))
                    # Distance to forearm segment e_p -> w_p (allows slightly shorter 3/4-to-wrist sleeve)
                    ew = w_p - e_p
                    t_proj = float(np.clip(np.dot(cu_m - e_p, ew) / max(1.0, float(np.dot(ew, ew))), 0.0, 1.0))
                    sleeve_drifts_px.append(float(np.linalg.norm(cu_m - (e_p + t_proj * ew))))
            else:
                if f"cuff_outer_{side}" in t_pts and f"cuff_inner_{side}" in t_pts:
                    cu_m = 0.5 * (np.array(t_pts[f"cuff_outer_{side}"]) + np.array(t_pts[f"cuff_inner_{side}"]))
                    se = e_p - s_p
                    t_proj = float(np.clip(np.dot(cu_m - s_p, se) / max(1.0, float(np.dot(se, se))), 0.0, 1.0))
                    sleeve_drifts_px.append(float(np.linalg.norm(cu_m - (s_p + t_proj * se))))
    mean_sleeve_arm_drift_px = float(np.mean(sleeve_drifts_px)) if sleeve_drifts_px else None
    max_sleeve_arm_drift_px = float(np.max(sleeve_drifts_px)) if sleeve_drifts_px else None
    max_sleeve_arm_drift_norm = (
        float(max_sleeve_arm_drift_px / sh_w_px) if max_sleeve_arm_drift_px is not None else None
    )

    # Region breakdown of observed vs inferred target landmarks
    region_counts: Dict[str, Dict[str, int]] = {}
    for lm in target_res.landmarks.values():
        rc = region_counts.setdefault(lm.region, {"observed": 0, "inferred": 0})
        rc[lm.status] = rc.get(lm.status, 0) + 1

    obs_ratio = float(target_res.observed_count) / float(max(1, len(target_res.landmarks)))

    # Keep Geometry Validation V5 unmodified; route cases with insufficient geometric
    # evidence or V5 INVALID explicitly to manual editing!
    manual_edit_reasons: List[str] = []
    if compatibility.decision == "manual_edit_required":
        manual_edit_reasons.append("m02_2_manual_edit_required")
    if int((target_res.mask_analysis.raw_target_mask > 127).sum()) < 200:
        manual_edit_reasons.append("target_mask_unavailable")
    if not target_res.valid_topology or not source_res.valid_topology:
        manual_edit_reasons.append("invalid_contour_topology")
    if not validation.is_valid:
        manual_edit_reasons.append(f"v5_invalid:{validation.warning}")
    if target_res.mask_analysis.unclear_boundary_detected and obs_ratio < 0.40:
        manual_edit_reasons.append(
            f"unclear_boundary_insufficient_evidence(clarity={target_res.mask_analysis.boundary_clarity_score:.2f},obs={obs_ratio:.2f})"
        )
    elif obs_ratio < 0.25 or target_res.observed_count < 4:
        manual_edit_reasons.append(
            f"insufficient_observed_landmarks(obs={obs_ratio:.2f},cnt={target_res.observed_count})"
        )

    # Calibrated semantic-fit & local-anchor gates (independent of V5, which stays unmodified!)
    is_bottom_gt = gt in (PANTS_TYPES + ("skirt",))
    min_unocc_iou_hard = 0.72 if is_bottom_gt else 0.80
    if poly_iou_unoccluded < min_unocc_iou_hard:
        manual_edit_reasons.append(
            f"poor_unoccluded_mask_fit(iou={poly_iou_unoccluded:.2f}<{min_unocc_iou_hard:.2f})"
        )
    elif (not is_bottom_gt) and obs_ratio < 0.42 and poly_iou_unoccluded < 0.84:
        manual_edit_reasons.append(
            f"low_observed_and_poor_mask_fit(obs={obs_ratio:.2f},iou={poly_iou_unoccluded:.2f})"
        )

    if max_sleeve_arm_drift_norm is not None and max_sleeve_arm_drift_norm > 0.24:
        manual_edit_reasons.append(
            f"excessive_sleeve_arm_drift(max={max_sleeve_arm_drift_norm:.2f}sh,px={max_sleeve_arm_drift_px:.1f})"
        )

    # Upper-body / dress local geometric anchor & hem-sanity checks
    if not is_bottom_gt:
        sh_obs = sum(
            1
            for k in ("shoulder_left", "shoulder_right")
            if k in target_res.landmarks and target_res.landmarks[k].status == "observed"
        )
        col_obs = sum(
            1
            for k in ("collar_left_peak", "collar_left", "collar_center", "collar_right", "collar_right_peak")
            if k in target_res.landmarks and target_res.landmarks[k].status == "observed"
        )
        if col_obs < 2 or (sh_obs == 0 and col_obs < 3):
            manual_edit_reasons.append(
                f"missing_upper_anchor_evidence(sh_obs={sh_obs},col_obs={col_obs})"
            )

        # Hem collapse / severe diagonal skew guard (prevents skewed tucked-in hems from auto-accepting!)
        t_pts = target_res.points_dict
        if "hem_left" in t_pts and "hem_right" in t_pts:
            hl_p, hr_p = t_pts["hem_left"], t_pts["hem_right"]
            hem_w = abs(hr_p[0] - hl_p[0])
            hem_cx = 0.5 * (hl_p[0] + hr_p[0])
            if pose.detected and "hip_left" in torso and "hip_right" in torso:
                ref_cx = 0.5 * (torso["hip_left"][0] + torso["hip_right"][0])
            else:
                ref_cx = 0.5 * (t_pts.get("shoulder_left", hl_p)[0] + t_pts.get("shoulder_right", hr_p)[0])
            if hem_w < sh_w_px * 0.45 or abs(hem_cx - ref_cx) > sh_w_px * 0.30:
                manual_edit_reasons.append(
                    f"skewed_or_collapsed_hem(w={hem_w/sh_w_px:.2f}sh,cx_off={abs(hem_cx-ref_cx)/sh_w_px:.2f}sh)"
                )

        # Mid-torso (armpit, side seams, waist) and lower-torso anchor sufficiency checks:
        # route to manual edit when armpit/side/waist anchors are completely absent and
        # complementary garment zones lack sufficient observed geometric support!
        ap_obs = region_counts.get("armpit", {}).get("observed", 0)
        side_l_obs = region_counts.get("side_left", {}).get("observed", 0)
        side_r_obs = region_counts.get("side_right", {}).get("observed", 0)
        side_obs = side_l_obs + side_r_obs
        waist_obs = region_counts.get("waist", {}).get("observed", 0)
        hem_obs = region_counts.get("hem", {}).get("observed", 0)
        mid_torso_obs = ap_obs + side_obs + waist_obs
        lower_torso_obs = mid_torso_obs + hem_obs

        if lower_torso_obs == 0:
            manual_edit_reasons.append(
                "missing_armpit_side_and_hem_anchors(ap=0,side=0,waist=0,hem=0)"
            )
        elif gt == "sleeveless" and mid_torso_obs == 0:
            manual_edit_reasons.append(
                "missing_sleeveless_armpit_and_side_anchors(ap=0,side=0,waist=0)"
            )
        elif gt == "long_sleeve" and mid_torso_obs == 0 and sh_obs == 0:
            manual_edit_reasons.append(
                "missing_shoulder_and_torso_anchors(sh=0,ap=0,side=0,waist=0)"
            )

        # Local sleeve-anchor check for sleeved tops (`long_sleeve` and `short_sleeve`)
        if gt == "long_sleeve":
            sl_l_obs = region_counts.get("sleeve_left", {}).get("observed", 0)
            sl_r_obs = region_counts.get("sleeve_right", {}).get("observed", 0)
            if sl_l_obs == 0 and sl_r_obs == 0:
                manual_edit_reasons.append("missing_both_sleeve_anchors(sl_l=0,sl_r=0)")
            elif (sl_l_obs == 0 or sl_r_obs == 0) and (max_sleeve_arm_drift_norm or 0.0) > 0.20:
                manual_edit_reasons.append(
                    f"unanchored_drifting_sleeve(sl_l={sl_l_obs},sl_r={sl_r_obs},drift={max_sleeve_arm_drift_norm:.2f}sh)"
                )
        elif gt == "short_sleeve":
            sl_l_obs = region_counts.get("sleeve_left", {}).get("observed", 0)
            sl_r_obs = region_counts.get("sleeve_right", {}).get("observed", 0)
            if sl_l_obs == 0 and sl_r_obs == 0 and lower_torso_obs == 0:
                manual_edit_reasons.append("missing_sleeve_and_lower_anchors(sl_l=0,sl_r=0,low=0)")
            elif sl_l_obs == 0 and sl_r_obs == 0 and mid_torso_obs == 0:
                manual_edit_reasons.append("missing_armpit_side_and_sleeve_anchors(ap=0,side=0,sl_l=0,sl_r=0)")

        # Lower-torso local anchor check when untucked & arm-occluded
        if (not target_res.mask_analysis.tucked_in_detected) and target_res.mask_analysis.arm_occlusion_detected:
            if hem_obs == 0 and waist_obs == 0:
                manual_edit_reasons.append("missing_lower_torso_anchors(hem_obs=0,waist_obs=0)")

    if compatibility.decision == "reject":
        extraction_status = "blocked_incompatible"
        requires_manual_edit = False
    elif manual_edit_reasons:
        extraction_status = "manual_edit_required"
        requires_manual_edit = True
    else:
        extraction_status = "extracted_ok"
        requires_manual_edit = False

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = {
        "poly_iou_raw_target": round(poly_iou_raw, 4),
        "poly_iou_unoccluded_target": round(poly_iou_unoccluded, 4),
        "mean_obs_boundary_err_px": round(mean_obs_boundary_err_px, 2) if mean_obs_boundary_err_px is not None else None,
        "median_obs_boundary_err_px": round(median_obs_boundary_err_px, 2) if median_obs_boundary_err_px is not None else None,
        "obs_boundary_nme": round(obs_boundary_nme, 4) if obs_boundary_nme is not None else None,
        "mean_sleeve_arm_drift_px": round(mean_sleeve_arm_drift_px, 2) if mean_sleeve_arm_drift_px is not None else None,
        "max_sleeve_arm_drift_px": round(max_sleeve_arm_drift_px, 2) if max_sleeve_arm_drift_px is not None else None,
        "max_sleeve_arm_drift_norm": round(max_sleeve_arm_drift_norm, 4) if max_sleeve_arm_drift_norm is not None else None,
        "shoulder_width_px": round(sh_w_px, 1),
        "target_observed_ratio": round(obs_ratio, 4),
        "region_observed_inferred": region_counts,
    }

    return GeometryExtractionBundle(
        compatibility=compatibility,
        blocked_by_compatibility=blocked,
        garment_type=gt,
        source=source_res,
        target=target_res,
        matched=matched,
        validation=validation,
        metrics=metrics,
        elapsed_ms=elapsed_ms,
        extraction_status=extraction_status,
        requires_manual_edit=requires_manual_edit,
        manual_edit_reasons=manual_edit_reasons,
    )


# =============================================================================
# Diagnostic Overlay Visualization (M02.3 Acceptance Evidence)
# =============================================================================
def _ascii_safe(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).encode("ascii", "ignore").decode("ascii")


def visualize_target_geometry_overlay(
    person_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    bundle: GeometryExtractionBundle,
    case_label: str = "",
) -> np.ndarray:
    """Create 4-panel M02.3 geometry extraction diagnostic image (RGB uint8):
    [1. Source Product Mask + Landmarks | 2. Target Mask & Occluder Map |
     3. Target Contour + Observed vs Inferred Landmarks | 4. Diagnostics & V5 Card].
    """
    panel_h = 540
    panel_w = 340

    def _fit(img_rgb: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h0, w0 = img_rgb.shape[:2]
        sc = min(panel_w / float(max(1, w0)), (panel_h - 28) / float(max(1, h0)))
        nw, nh = max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))
        res = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((panel_h, panel_w, 3), 240, dtype=np.uint8)
        ox = (panel_w - nw) // 2
        oy = 28 + ((panel_h - 28) - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = res
        return canvas, sc, ox, oy

    def _banner(canvas: np.ndarray, title: str, bg: Tuple[int, int, int] = (35, 38, 46)) -> None:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), bg, -1)
        cv2.putText(canvas, _ascii_safe(title), (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Panel 1: Source garment mask contour + semantic polygon + observed/inferred landmarks
    src_vis = garment_rgb.copy()
    s_cnts, _ = cv2.findContours(bundle.source.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(src_vis, s_cnts, -1, (0, 190, 90), 2)
    p1, sc1, ox1, oy1 = _fit(src_vis)
    if bundle.source.semantic_polygon.shape[0] >= 3:
        poly1 = np.rint(bundle.source.semantic_polygon * sc1 + np.array([ox1, oy1])).astype(np.int32)
        cv2.polylines(p1, [poly1], True, (0, 190, 255), 2, cv2.LINE_AA)
    for lm in bundle.source.landmarks.values():
        px, py = int(round(lm.x * sc1 + ox1)), int(round(lm.y * sc1 + oy1))
        if lm.status == "observed":
            cv2.circle(p1, (px, py), 4, (30, 200, 70), -1, cv2.LINE_AA)
            cv2.circle(p1, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            pts_d = np.array([[px, py - 5], [px + 5, py], [px, py + 5], [px - 5, py]], dtype=np.int32)
            cv2.fillPoly(p1, [pts_d], (255, 165, 0))
            cv2.polylines(p1, [pts_d], True, (180, 40, 20), 1, cv2.LINE_AA)
    _banner(p1, f"1. Source ({bundle.garment_type}) obs={bundle.source.observed_count} inf={bundle.source.inferred_count}")

    # Panel 2: Target Mask & Occlusion Decomposition
    ma = bundle.target.mask_analysis
    occ_vis = person_rgb.astype(np.float32)
    obs_m = ma.observed_valid_mask > 127
    raw_m = ma.raw_target_mask > 127
    occ_vis[raw_m] = occ_vis[raw_m] * 0.65 + np.array([60, 130, 240], dtype=np.float32) * 0.35
    occ_vis[obs_m] = occ_vis[obs_m] * 0.72 + np.array([40, 210, 130], dtype=np.float32) * 0.28
    # Tint occluders near target
    arm_m = ma.occluder_masks["arms_hands"] > 127
    hair_m = ma.occluder_masks["hair"] > 127
    wb_m = ma.occluder_masks["waistband_bottom"] > 127
    occ_vis[arm_m] = occ_vis[arm_m] * 0.72 + np.array([255, 130, 30], dtype=np.float32) * 0.28
    occ_vis[hair_m] = occ_vis[hair_m] * 0.75 + np.array([170, 60, 220], dtype=np.float32) * 0.25
    occ_vis[wb_m] = occ_vis[wb_m] * 0.80 + np.array([240, 220, 40], dtype=np.float32) * 0.20
    occ_vis_u8 = np.clip(occ_vis, 0, 255).astype(np.uint8)
    # Draw observed boundary (green) vs occluded boundary (red) vs unclear edge (magenta)
    occ_vis_u8[ma.observed_boundary_mask > 127] = (30, 240, 80)
    occ_vis_u8[ma.occluded_boundary_mask > 127] = (240, 40, 50)
    occ_vis_u8[ma.occluder_masks["unclear_edge"] > 127] = (240, 40, 220)
    p2, _, _, _ = _fit(occ_vis_u8)
    _banner(p2, f"2. Target Mask & Occluders (tuck={ma.tucked_in_detected} arm={ma.arm_occlusion_detected})")

    # Panel 3: Target Semantic Contour + Observed (green circle) vs Inferred (amber square)
    p3_base = person_rgb.copy()
    p3, sc3, ox3, oy3 = _fit(p3_base)
    # Draw observed boundary faint lime
    if ma.observed_contour_points.shape[0] > 0:
        pts_ob = np.rint(ma.observed_contour_points * sc3 + np.array([ox3, oy3])).astype(np.int32)
        for px, py in pts_ob[::2]:
            if 26 <= py < panel_h and 0 <= px < panel_w:
                p3[py, px] = (90, 235, 110)
    if bundle.target.semantic_polygon.shape[0] >= 3:
        poly3 = np.rint(bundle.target.semantic_polygon * sc3 + np.array([ox3, oy3])).astype(np.int32)
        cv2.polylines(p3, [poly3], True, (0, 200, 255), 2, cv2.LINE_AA)

    bad_set = set(bundle.validation.bad_point_names)
    reason_short = {
        "arm_occluded": "arm",
        "hair_occluded": "hair",
        "tucked_in_waistband": "tuck",
        "unclear_boundary": "edge",
        "border_clipped": "clip",
        "pose_inferred": "pose",
        "sleeve_merged_with_torso": "slv",
        "top_occludes_waistband": "top",
        "topology_adjusted": "adj",
    }
    for lm in bundle.target.landmarks.values():
        px, py = int(round(lm.x * sc3 + ox3)), int(round(lm.y * sc3 + oy3))
        if lm.name in bad_set:
            cv2.circle(p3, (px, py), 8, (230, 30, 30), 2, cv2.LINE_AA)
        if lm.status == "observed":
            color = (30, 220, 75) if lm.is_ground_truth_valid else (175, 85, 255)
            cv2.circle(p3, (px, py), 4, color, -1, cv2.LINE_AA)
            cv2.circle(p3, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(p3, (px - 4, py - 4), (px + 4, py + 4), (255, 165, 0), -1)
            cv2.rectangle(p3, (px - 5, py - 5), (px + 5, py + 5), (180, 40, 20), 1)
            tag = reason_short.get(lm.occlusion_reason, "inf")
            cv2.putText(p3, tag, (px + 6, py + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 230, 120), 1, cv2.LINE_AA)
    _banner(p3, f"3. GT={bundle.target.ground_truth_valid_count} fit-only={bundle.target.observed_count - bundle.target.ground_truth_valid_count} inf={bundle.target.inferred_count}")

    # Panel 4: Structured Diagnostics Card
    card_w = 430
    card = np.full((panel_h, card_w, 3), 248, dtype=np.uint8)
    v5_ok = bundle.validation.is_valid
    if bundle.blocked_by_compatibility:
        hdr_col = (195, 50, 55)
        hdr_txt = f"M02.2 BLOCKED ({bundle.compatibility.decision.upper()})"
    elif bundle.requires_manual_edit:
        hdr_col = (205, 115, 20)
        hdr_txt = f"MANUAL EDIT REQ | V5: {'VALID' if v5_ok else 'INVALID'}"
    elif v5_ok:
        hdr_col = (34, 140, 70)
        hdr_txt = "M02.3 EXTRACTED | GEO VAL V5: VALID"
    else:
        hdr_col = (205, 115, 20)
        hdr_txt = "M02.3 EXTRACTED | GEO VAL V5: INVALID"
    cv2.rectangle(card, (0, 0), (card_w, 42), hdr_col, -1)
    cv2.putText(card, hdr_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

    y_cur = 62

    def _put(text: str, col: Tuple[int, int, int] = (30, 30, 35), sc: float = 0.40, bold: bool = False) -> None:
        nonlocal y_cur
        txt = _ascii_safe(text)
        max_c = 54
        words = txt.split(" ")
        line = ""
        for wt in words:
            if len(line) + len(wt) + 1 > max_c:
                if y_cur < panel_h - 10:
                    cv2.putText(card, line, (10, y_cur), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2 if bold else 1, cv2.LINE_AA)
                y_cur += 16
                line = wt
            else:
                line = (line + " " + wt).strip()
        if line and y_cur < panel_h - 10:
            cv2.putText(card, line, (10, y_cur), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2 if bold else 1, cv2.LINE_AA)
            y_cur += 17

    if case_label:
        _put(f"Case: {case_label}", (20, 45, 100), 0.43, bold=True)
    _put(
        f"M02.2: {bundle.compatibility.decision} | type={bundle.garment_type} | conf={bundle.compatibility.confidence:.2f}",
        (35, 35, 40),
        0.39,
    )
    _put(
        f"Source: obs={bundle.source.observed_count} inf={bundle.source.inferred_count} gt={bundle.source.ground_truth_valid_count} topo_ok={bundle.source.valid_topology}",
        (30, 85, 130),
        0.39,
    )
    _put(
        f"Target: obs={bundle.target.observed_count} inf={bundle.target.inferred_count} gt={bundle.target.ground_truth_valid_count} topo_ok={bundle.target.valid_topology}",
        (130, 45, 75),
        0.39,
    )
    y_cur += 3
    _put("Occlusion & Boundary Analysis:", (20, 20, 20), 0.42, bold=True)
    _put(f"  Arm occlusion : {ma.arm_occlusion_detected} (ratio={ma.arm_occlusion_ratio:.3f}, cc={ma.split_components_count})", (50, 50, 55), 0.38)
    _put(f"  Tucked-in hem : {ma.tucked_in_detected} (waistband_ratio={ma.tucked_in_ratio:.3f})", (50, 50, 55), 0.38)
    _put(f"  Hair occlusion: {ma.hair_occlusion_detected} (ratio={ma.hair_occlusion_ratio:.3f})", (50, 50, 55), 0.38)
    _put(f"  Edge clarity  : {ma.boundary_clarity_score:.3f} (unclear={ma.unclear_boundary_detected}, clip={ma.hem_border_clipped})", (50, 50, 55), 0.38)
    y_cur += 3
    _put("Geometry Metrics (Observed GT only):", (20, 20, 20), 0.42, bold=True)
    m = bundle.metrics
    _put(
        f"  Poly IoU raw={m.get('poly_iou_raw_target', 0):.3f} | unoccluded={m.get('poly_iou_unoccluded_target', 0):.3f}",
        (30, 110, 60),
        0.39,
    )
    err_px = m.get("mean_obs_boundary_err_px")
    nme = m.get("obs_boundary_nme")
    drift_px = m.get("mean_sleeve_arm_drift_px")
    _put(
        f"  Obs contour err: {err_px if err_px is not None else 'N/A'} px (NME={nme if nme is not None else 'N/A'})",
        (30, 110, 60),
        0.39,
    )
    if drift_px is not None:
        _put(
            f"  Sleeve-arm drift: mean={drift_px} px | max={m.get('max_sleeve_arm_drift_px')} px ({m.get('max_sleeve_arm_drift_norm')} sh)",
            (30, 95, 130),
            0.38,
        )
    if bundle.requires_manual_edit and bundle.manual_edit_reasons:
        _put(
            f"  Manual routing: {'; '.join(bundle.manual_edit_reasons[:2])}",
            (185, 95, 15),
            0.36,
        )
    y_cur += 3
    _put("Geometry Validation V5 (Unmodified):", (20, 20, 20), 0.42, bold=True)
    v = bundle.validation
    v_col = (30, 130, 60) if v.is_valid else (195, 45, 50)
    _put(
        f"  valid={v.is_valid} | flip={len(v.flipped_triangles)} deg={len(v.degenerate_triangles)} dup={len(v.duplicate_point_pairs)} X={len(v.self_intersections)}",
        v_col,
        0.38,
        bold=True,
    )
    _put(
        f"  stretch=[{v.min_stretch:.2f}x, {v.max_stretch:.2f}x] | elapsed={bundle.elapsed_ms:.1f}ms",
        v_col,
        0.38,
    )
    if v.warning:
        _put(f"  warn: {v.warning}", (175, 45, 45), 0.36)
    y_cur += 3
    _put("Observed: green=GT | purple=fit only", (30, 140, 60), 0.36)
    _put("        Amber square=inferred | red ring=V5 warning", (195, 115, 15), 0.36)
    _put("        Red Edge=Occluded | Magenta=Unclear Edge", (175, 40, 70), 0.36)

    return np.concatenate([p1, p2, p3, card], axis=1)
