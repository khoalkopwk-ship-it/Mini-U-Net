"""Geometric garment warping: Affine, Perspective, Piecewise Affine, Contour Mesh, and TPS.

Upgraded V3 warping engine:
- Supports 5 synchronized warp modes:
  1. `tps`: Thin Plate Spline inverse mapping (`cv2.remap`) with Jacobian fold check.
  2. `mesh` (Contour-Constrained Mesh): fixed anatomical triangulation whose edges
     follow the garment contour (collar, shoulders, sleeves, armpits, sides, hem)
     with identical topology between source and target — strictly localized control
     (editing cuffs affects only that sleeve; editing hem never pulls the collar).
  3. `piecewise_affine`: Delaunay triangulation baseline.
  4. `perspective`: 8-DOF Homography baseline.
  5. `affine`: 6-DOF Affine baseline.
- Validates deformation quality (`MeshValidationResult`): detects duplicate points,
  degenerate triangles, orientation-flipped triangles, self-intersecting contour
  edges, and excessive local stretch, returning exact offending landmark names so
  the UI can retain the last valid preview and highlight bad nodes.
- Guarantees synchronized warping through the exact same mapping:
  * Garment RGB: `INTER_LINEAR`
  * Binary mask: `INTER_NEAREST` (strictly {0, 255})
  * Soft alpha: `INTER_LINEAR`
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial import Delaunay

from processing.landmark_matching import (
    MatchedLandmarks,
    get_contour_order,
)


@dataclass
class MeshValidationResult:
    """Geometry & deformation sanity diagnostics for a source -> target warp."""

    is_valid: bool
    flipped_triangles: List[Tuple[int, int, int]] = field(default_factory=list)
    degenerate_triangles: List[Tuple[int, int, int]] = field(default_factory=list)
    duplicate_point_pairs: List[Tuple[str, str]] = field(default_factory=list)
    self_intersections: List[Tuple[str, str]] = field(default_factory=list)
    max_stretch: float = 1.0
    min_stretch: float = 1.0
    tps_fold_ratio: float = 0.0
    bad_point_names: List[str] = field(default_factory=list)
    warning: str = ""


@dataclass
class WarpResult:
    """Synchronized outputs from warping a garment onto target person canvas."""

    warped_rgb: np.ndarray  # (H, W, 3) uint8
    warped_mask: np.ndarray  # (H, W) uint8 {0, 255}
    warped_alpha: np.ndarray  # (H, W) float32 [0, 1]
    method_used: str
    elapsed_ms: float
    validation: Optional[MeshValidationResult] = None
    fallback_history: List[str] = field(default_factory=list)


def _ensure_soft_alpha(
    garment_mask: np.ndarray, garment_alpha: np.ndarray | None
) -> np.ndarray:
    if garment_alpha is not None:
        return np.clip(garment_alpha.astype(np.float32), 0.0, 1.0)
    return (garment_mask > 127).astype(np.float32)


def _points_are_degenerate(pts: np.ndarray, min_span: float = 4.0) -> bool:
    """Return True if landmarks contain NaN/Inf or collapse to a line/point."""
    if pts.ndim != 2 or pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        return True
    span_x = float(pts[:, 0].max() - pts[:, 0].min())
    span_y = float(pts[:, 1].max() - pts[:, 1].min())
    return span_x < min_span or span_y < min_span


def _identity_fallback(
    target_hw: Tuple[int, int],
    method: str,
    elapsed_ms: float,
    validation: Optional[MeshValidationResult] = None,
) -> WarpResult:
    h, w = target_hw
    return WarpResult(
        warped_rgb=np.zeros((h, w, 3), dtype=np.uint8),
        warped_mask=np.zeros((h, w), dtype=np.uint8),
        warped_alpha=np.zeros((h, w), dtype=np.float32),
        method_used=f"{method}_degenerate_fallback",
        elapsed_ms=elapsed_ms,
        validation=validation,
    )


# =============================================================================
# Contour-Constrained Mesh Topology & Validation
# =============================================================================
def _segments_intersect(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, eps: float = 1e-6
) -> bool:
    """Return True if closed 2D segments AB and CD strictly cross each other."""
    def orient(p, q, r):
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def build_anatomical_mesh(
    matched: MatchedLandmarks,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int]], List[str]]:
    """Build a consistent source/target triangulated mesh with contour-aligned edges.

    Adds synthetic interior spine vertices computed as convex combinations of
    corresponding boundary landmarks so triangles remain well-shaped across
    chest, waist, hips, and sleeves without bridging outside the garment contour.
    """
    names = list(matched.names)
    idx_of: Dict[str, int] = {n: i for i, n in enumerate(names)}
    src_list = [matched.garment_dict[n] for n in names]
    dst_list = [matched.body_dict[n] for n in names]

    def _add_mid(synth_name: str, refs: Sequence[str], weights: Optional[Sequence[float]] = None) -> int:
        present = [(r, weights[i] if weights else 1.0) for i, r in enumerate(refs) if r in idx_of]
        if not present:
            return 0
        w_sum = sum(w for _, w in present)
        sx = sum(src_list[idx_of[r]][0] * w for r, w in present) / w_sum
        sy = sum(src_list[idx_of[r]][1] * w for r, w in present) / w_sum
        dx = sum(dst_list[idx_of[r]][0] * w for r, w in present) / w_sum
        dy = sum(dst_list[idx_of[r]][1] * w for r, w in present) / w_sum
        new_idx = len(names)
        names.append(synth_name)
        idx_of[synth_name] = new_idx
        src_list.append((float(sx), float(sy)))
        dst_list.append((float(dx), float(dy)))
        return new_idx

    triangles: List[Tuple[int, int, int]] = []

    def _add_tri(a: str, b: str, c: str) -> None:
        if a in idx_of and b in idx_of and c in idx_of:
            triangles.append((idx_of[a], idx_of[b], idx_of[c]))

    def _add_quad(a: str, b: str, c: str, d: str) -> None:
        # Quad (a, b, c, d) -> two triangles (a, b, c) and (a, c, d)
        _add_tri(a, b, c)
        _add_tri(a, c, d)

    gt = matched.garment_type

    if gt in ("pants", "shorts"):
        if gt == "pants":
            left_boundary = [
                "waist_outer_left", "waist_inner_left", "crotch_left",
                "knee_inner_left", "knee_outer_left",
            ]
            right_boundary = [
                "waist_inner_right", "waist_outer_right", "knee_outer_right",
                "knee_inner_right", "crotch_right",
            ]
            _add_quad("knee_outer_left", "knee_inner_left", "hem_inner_left", "hem_outer_left")
            _add_quad("knee_inner_right", "knee_outer_right", "hem_outer_right", "hem_inner_right")
        else:
            left_boundary = [
                "waist_outer_left", "waist_inner_left", "crotch_left",
                "hem_inner_left", "hem_outer_left",
            ]
            right_boundary = [
                "waist_inner_right", "waist_outer_right", "crotch_right",
                "hem_inner_right", "hem_outer_right",
            ]

        for side, boundary in (("left", left_boundary), ("right", right_boundary)):
            center_name = f"_{side}_leg_center"
            _add_mid(center_name, boundary)
            for index, name in enumerate(boundary):
                _add_tri(name, boundary[(index + 1) % len(boundary)], center_name)
    elif gt == "skirt":
        _add_mid("_waist_c", ["waist_left", "waist_right"])
        _add_mid("_hip_c", ["hip_left", "hip_right"])
        _add_mid("_skirt_c", ["skirt_mid_left", "skirt_mid_right"])
        _add_quad("waist_left", "_waist_c", "_hip_c", "hip_left")
        _add_quad("_waist_c", "waist_right", "hip_right", "_hip_c")
        _add_quad("hip_left", "_hip_c", "_skirt_c", "skirt_mid_left")
        _add_quad("_hip_c", "hip_right", "skirt_mid_right", "_skirt_c")
        _add_tri("skirt_mid_left", "_skirt_c", "hem_mid_left")
        _add_tri("skirt_mid_left", "hem_mid_left", "hem_left")
        _add_tri("_skirt_c", "hem_center", "hem_mid_left")
        _add_tri("_skirt_c", "hem_mid_right", "hem_center")
        _add_tri("_skirt_c", "skirt_mid_right", "hem_mid_right")
        _add_tri("skirt_mid_right", "hem_right", "hem_mid_right")

    if gt in ("pants", "shorts", "skirt"):
        return (
            np.array(src_list, dtype=np.float32),
            np.array(dst_list, dtype=np.float32),
            triangles,
            names,
        )

    if gt == "legacy_12":
        _add_mid("_chest", ["armpit_left", "armpit_right", "collar_center"], [0.35, 0.35, 0.30])
        _add_mid("_waist_c", ["waist_left", "waist_right"], [0.5, 0.5])
        _add_tri("collar_left", "collar_center", "_chest")
        _add_tri("collar_center", "collar_right", "_chest")
        _add_tri("collar_left", "_chest", "armpit_left")
        _add_tri("collar_left", "armpit_left", "shoulder_left")
        _add_tri("collar_right", "shoulder_right", "armpit_right")
        _add_tri("collar_right", "armpit_right", "_chest")
        _add_quad("armpit_left", "_chest", "_waist_c", "waist_left")
        _add_quad("_chest", "armpit_right", "waist_right", "_waist_c")
        _add_quad("waist_left", "_waist_c", "hem_center", "hem_left")
        _add_quad("_waist_c", "waist_right", "hem_right", "hem_center")
    else:
        # Spine nodes along body centerline
        _add_mid("_chest_c", ["armpit_left", "armpit_right"], [0.5, 0.5])
        _add_mid("_chest_l", ["armpit_left", "_chest_c"], [0.5, 0.5])
        _add_mid("_chest_r", ["armpit_right", "_chest_c"], [0.5, 0.5])
        _add_mid("_su_c", ["side_upper_left", "side_upper_right"], [0.5, 0.5])
        _add_mid("_wa_c", ["waist_left", "waist_right"], [0.5, 0.5])

        # Upper chest & neckline fan (follows all 5 collar points cleanly)
        _add_tri("collar_left_peak", "collar_left", "_chest_l")
        _add_tri("collar_left", "collar_center", "_chest_l")
        _add_tri("collar_center", "_chest_c", "_chest_l")
        _add_tri("collar_center", "collar_right", "_chest_r")
        _add_tri("collar_center", "_chest_r", "_chest_c")
        _add_tri("collar_right", "collar_right_peak", "_chest_r")

        # Left & right shoulder caps connecting collar peaks -> shoulders -> armpits
        _add_tri("collar_left_peak", "_chest_l", "armpit_left")
        _add_tri("collar_left_peak", "armpit_left", "shoulder_left")
        _add_tri("collar_right_peak", "shoulder_right", "armpit_right")
        _add_tri("collar_right_peak", "armpit_right", "_chest_r")

        # Left & right sleeves (strictly localized to each arm!)
        if gt == "sleeveless":
            # Armhole boundary joins shoulder directly to armpit; do not add
            # synthetic cuff cells that would warp background as garment.
            pass
        elif gt == "long_sleeve":
            _add_quad("shoulder_left", "armpit_left", "elbow_inner_left", "elbow_outer_left")
            _add_quad("elbow_outer_left", "elbow_inner_left", "cuff_inner_left", "cuff_outer_left")
            _add_quad("armpit_right", "shoulder_right", "elbow_outer_right", "elbow_inner_right")
            _add_quad("elbow_inner_right", "elbow_outer_right", "cuff_outer_right", "cuff_inner_right")
        else:
            _add_quad("shoulder_left", "armpit_left", "cuff_inner_left", "cuff_outer_left")
            _add_quad("armpit_right", "shoulder_right", "cuff_outer_right", "cuff_inner_right")

        # Upper torso strip: armpit -> side_upper -> waist
        _add_quad("armpit_left", "_chest_l", "_su_c", "side_upper_left")
        _add_tri("_chest_l", "_chest_c", "_su_c")
        _add_tri("_chest_c", "_chest_r", "_su_c")
        _add_quad("_chest_r", "armpit_right", "side_upper_right", "_su_c")

        _add_quad("side_upper_left", "_su_c", "_wa_c", "waist_left")
        _add_quad("_su_c", "side_upper_right", "waist_right", "_wa_c")

        if gt in ("dress", "short_dress", "long_dress"):
            _add_mid("_hip_c", ["hip_left", "hip_right"], [0.5, 0.5])
            _add_mid("_sk_c", ["skirt_mid_left", "skirt_mid_right"], [0.5, 0.5])
            _add_quad("waist_left", "_wa_c", "_hip_c", "hip_left")
            _add_quad("_wa_c", "waist_right", "hip_right", "_hip_c")
            _add_quad("hip_left", "_hip_c", "_sk_c", "skirt_mid_left")
            _add_quad("_hip_c", "hip_right", "skirt_mid_right", "_sk_c")
            # Bottom dress hem fan (5 hem points)
            _add_tri("skirt_mid_left", "_sk_c", "hem_mid_left")
            _add_tri("skirt_mid_left", "hem_mid_left", "hem_left")
            _add_tri("_sk_c", "hem_center", "hem_mid_left")
            _add_tri("_sk_c", "hem_mid_right", "hem_center")
            _add_tri("_sk_c", "skirt_mid_right", "hem_mid_right")
            _add_tri("skirt_mid_right", "hem_right", "hem_mid_right")
        else:
            # Bottom shirt hem fan (5 hem points)
            _add_tri("waist_left", "_wa_c", "hem_mid_left")
            _add_tri("waist_left", "hem_mid_left", "hem_left")
            _add_tri("_wa_c", "hem_center", "hem_mid_left")
            _add_tri("_wa_c", "hem_mid_right", "hem_center")
            _add_tri("_wa_c", "waist_right", "hem_mid_right")
            _add_tri("waist_right", "hem_right", "hem_mid_right")

    src_arr = np.array(src_list, dtype=np.float32)
    dst_arr = np.array(dst_list, dtype=np.float32)
    return src_arr, dst_arr, triangles, names


def validate_warp_mesh(
    matched: MatchedLandmarks,
    max_allowed_stretch: float = 4.0,
    min_allowed_stretch: float = 0.20,
    min_point_dist: float = 2.0,
) -> MeshValidationResult:
    """Check mesh & contour points for flips, degeneracy, duplicates, self-intersections, and stretch."""
    src_pts, dst_pts, triangles, names = build_anatomical_mesh(matched)
    n_real = len(matched.names)
    bad_points = set()

    # 1. Duplicate / near-coincident control points on source and destination
    dup_pairs: List[Tuple[str, str]] = []
    for pts in (src_pts, dst_pts):
        for i in range(n_real):
            for j in range(i + 1, n_real):
                d = float(np.linalg.norm(pts[i] - pts[j]))
                if d < min_point_dist:
                    pair = (names[i], names[j])
                    if pair not in dup_pairs:
                        dup_pairs.append(pair)
                    bad_points.add(names[i])
                    bad_points.add(names[j])

    # 2. Triangle orientation flips, degeneracy, and local stretch ratio
    flipped: List[Tuple[int, int, int]] = []
    degen: List[Tuple[int, int, int]] = []
    max_stretch = 0.0
    min_stretch = float("inf")

    for tri in triangles:
        i0, i1, i2 = tri
        s0, s1, s2 = src_pts[i0], src_pts[i1], src_pts[i2]
        d0, d1, d2 = dst_pts[i0], dst_pts[i1], dst_pts[i2]

        cross_s = float((s1[0] - s0[0]) * (s2[1] - s0[1]) - (s1[1] - s0[1]) * (s2[0] - s0[0]))
        cross_d = float((d1[0] - d0[0]) * (d2[1] - d0[1]) - (d1[1] - d0[1]) * (d2[0] - d0[0]))

        if abs(cross_s) < 2.0:
            # A source triangle can be nearly collinear where a sleeve meets
            # the armhole. There is no stable local ratio to measure there;
            # destination degeneracy is still checked below for normal faces.
            continue
        if abs(cross_d) < 2.0:
            degen.append(tri)
            for idx in tri:
                if idx < n_real:
                    bad_points.add(names[idx])
            continue
        if cross_s * cross_d < 0.0:
            flipped.append(tri)
            for idx in tri:
                if idx < n_real:
                    bad_points.add(names[idx])

        # Edge stretch ratio normalized by overall scale
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            ls = float(np.linalg.norm(src_pts[u] - src_pts[v]))
            ld = float(np.linalg.norm(dst_pts[u] - dst_pts[v]))
            if ls > 8.0:
                ratio = ld / ls
                max_stretch = max(max_stretch, ratio)
                min_stretch = min(min_stretch, ratio)

    # Normalize max_stretch by median global scale so zooming the whole garment isn't flagged
    src_span = max(10.0, float(np.linalg.norm(matched.garment_points.max(axis=0) - matched.garment_points.min(axis=0))))
    dst_span = max(10.0, float(np.linalg.norm(matched.body_points.max(axis=0) - matched.body_points.min(axis=0))))
    global_scale = max(0.2, dst_span / src_span)
    rel_stretch = max_stretch / global_scale if max_stretch else 1.0
    rel_compression = min_stretch / global_scale if np.isfinite(min_stretch) else 1.0

    # 3. Reject self-crossing source *and* destination outlines. A warped
    # target can be regularized; a malformed product contour must be rejected.
    contour_ids = [k for k in get_contour_order(matched.garment_type) if k in matched.body_dict]
    self_x: List[Tuple[str, str]] = []
    m = len(contour_ids)
    if m >= 4:
        for label, point_dict in (("source", matched.garment_dict), ("target", matched.body_dict)):
            if any(k not in point_dict for k in contour_ids):
                continue
            c_pts = [np.array(point_dict[k], dtype=np.float32) for k in contour_ids]
            for i in range(m):
                a, b = c_pts[i], c_pts[(i + 1) % m]
                for j in range(i + 2, m):
                    if i == 0 and j == m - 1:
                        continue
                    c, d = c_pts[j], c_pts[(j + 1) % m]
                    if _segments_intersect(a, b, c, d):
                        e1 = f"{label}:{contour_ids[i]}-{contour_ids[(i + 1) % m]}"
                        e2 = f"{label}:{contour_ids[j]}-{contour_ids[(j + 1) % m]}"
                        self_x.append((e1, e2))
                        bad_points.update([
                            contour_ids[i],
                            contour_ids[(i + 1) % m],
                            contour_ids[j],
                            contour_ids[(j + 1) % m],
                        ])

    warnings = []
    if dup_pairs:
        warnings.append(f"{len(dup_pairs)} cặp điểm trùng nhau")
    if flipped:
        warnings.append(f"{len(flipped)} tam giác bị lật hướng")
    if degen:
        warnings.append(f"{len(degen)} tam giác suy biến diện tích ~0")
    if self_x:
        warnings.append(f"{len(self_x)} cạnh biên lưới tự cắt")
    if rel_stretch > max_allowed_stretch:
        warnings.append(f"kéo giãn cục bộ quá mức ({rel_stretch:.1f}x)")
    if rel_compression < min_allowed_stretch:
        warnings.append(f"nén cục bộ quá mức ({rel_compression:.2f}x)")

    is_valid = (
        len(flipped) == 0
        and len(degen) == 0
        and len(self_x) == 0
        and len(dup_pairs) == 0
        and rel_stretch <= max_allowed_stretch
        and rel_compression >= min_allowed_stretch
    )
    return MeshValidationResult(
        is_valid=is_valid,
        flipped_triangles=flipped,
        degenerate_triangles=degen,
        duplicate_point_pairs=dup_pairs,
        self_intersections=self_x,
        max_stretch=round(float(rel_stretch), 3),
        min_stretch=round(float(rel_compression), 3),
        bad_point_names=sorted(bad_points),
        warning="; ".join(warnings),
    )


def regularize_warp_landmarks(
    matched: MatchedLandmarks,
    min_blend: float = 0.20,
) -> Tuple[MatchedLandmarks, MeshValidationResult]:
    """Damp unsafe local landmark motion toward a proper similarity fit.

    The similarity transform preserves the product's torso proportions and
    provides a stable reference. Binary search retains as much of the requested
    body fitting as possible while satisfying mesh topology constraints.
    """
    initial = validate_warp_mesh(matched)
    if initial.is_valid:
        return matched, initial

    src = matched.garment_points.astype(np.float64)
    dst = matched.body_points.astype(np.float64)
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    x, y = src - src_mean, dst - dst_mean
    covariance = x.T @ y
    u, singular, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    scale = float(singular.sum() / max(1e-9, np.sum(x * x)))
    if not np.isfinite(scale) or scale <= 0:
        return matched, initial
    affine = (x @ rotation) * scale + dst_mean

    # Search from the least restrictive safe blend toward the user's requested
    # fit. This avoids arbitrary region-specific pulls when topology is unclear.
    lo, hi = 0.0, 1.0
    best, best_validation = None, None
    for _ in range(12):
        amount = (lo + hi) * 0.5
        points = affine + amount * (dst - affine)
        point_dict = dict(matched.body_dict)
        point_dict.update({name: (float(p[0]), float(p[1])) for name, p in zip(matched.names, points)})
        candidate = MatchedLandmarks(
            names=list(matched.names),
            garment_points=matched.garment_points.copy(),
            body_points=points.astype(np.float32),
            garment_dict=dict(matched.garment_dict),
            body_dict=point_dict,
            garment_bbox=matched.garment_bbox,
            garment_type=matched.garment_type,
            fit_preset=matched.fit_preset,
            specs=matched.specs,
            body_auto_dict=dict(matched.body_auto_dict),
            garment_auto_dict=dict(matched.garment_auto_dict),
            transform_center=matched.transform_center,
            hem_clipped=matched.hem_clipped,
            warning=matched.warning,
        )
        validation = validate_warp_mesh(candidate)
        if validation.is_valid:
            best, best_validation, lo = candidate, validation, amount
        else:
            hi = amount

    if best is None or lo < min_blend:
        return matched, initial
    best.warning = " | ".join(x for x in (matched.warning, f"Landmark safety: limited local fit to {lo:.2f}") if x)
    return best, best_validation


# =============================================================================
# Warp Implementations
# =============================================================================
def warp_affine(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
) -> WarpResult:
    """Global 6-DOF Affine transform fitted to semantic torso landmarks."""
    t0 = time.perf_counter()
    h, w = target_hw
    val = validate_warp_mesh(matched)
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "affine", (time.perf_counter() - t0) * 1000.0, validation=val)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)

    M, _ = cv2.estimateAffine2D(
        matched.garment_points,
        matched.body_points,
        method=cv2.LMEDS,
    )
    if M is None:
        fallback_names = (
            ("waist_outer_left", "waist_outer_right", "hem_outer_left")
            if matched.garment_type in ("pants", "shorts")
            else ("waist_left", "waist_right", "hem_center")
            if matched.garment_type == "skirt"
            else ("shoulder_left", "shoulder_right", "hem_center")
        )
        src3 = np.array(
            [
                matched.garment_dict[name] for name in fallback_names
            ],
            dtype=np.float32,
        )
        dst3 = np.array(
            [
                matched.body_dict[name] for name in fallback_names
            ],
            dtype=np.float32,
        )
        M = cv2.getAffineTransform(src3, dst3)

    warped_rgb = cv2.warpAffine(
        garment_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    warped_mask = cv2.warpAffine(
        ((garment_mask > 127).astype(np.uint8)) * 255,
        M,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_alpha = cv2.warpAffine(
        alpha_src, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    return WarpResult(
        warped_rgb=warped_rgb,
        warped_mask=warped_mask,
        warped_alpha=np.clip(warped_alpha, 0.0, 1.0),
        method_used="affine",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        validation=val,
    )


def warp_perspective(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
) -> WarpResult:
    """Global 8-DOF Perspective (Homography) transform across the torso quad."""
    t0 = time.perf_counter()
    h, w = target_hw
    val = validate_warp_mesh(matched)
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "perspective", (time.perf_counter() - t0) * 1000.0, validation=val)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)

    H_mat, _ = cv2.findHomography(
        matched.garment_points, matched.body_points, method=cv2.RANSAC, ransacReprojThreshold=12.0
    )
    if H_mat is None or not np.all(np.isfinite(H_mat)) or abs(float(np.linalg.det(H_mat))) < 1e-7:
        if matched.garment_type in ("pants", "shorts"):
            fallback_names = (
                "waist_outer_left", "waist_outer_right", "hem_outer_right", "hem_outer_left"
            )
        elif matched.garment_type == "skirt":
            fallback_names = ("waist_left", "waist_right", "hem_right", "hem_left")
        else:
            fallback_names = ("shoulder_left", "shoulder_right", "hem_right", "hem_left")
        src4 = np.array(
            [matched.garment_dict[name] for name in fallback_names],
            dtype=np.float32,
        )
        dst4 = np.array(
            [matched.body_dict[name] for name in fallback_names],
            dtype=np.float32,
        )
        if _points_are_degenerate(src4) or _points_are_degenerate(dst4):
            return warp_affine(garment_rgb, garment_mask, garment_alpha, matched, target_hw)
        H_mat = cv2.getPerspectiveTransform(src4, dst4)
        if not np.all(np.isfinite(H_mat)) or abs(float(np.linalg.det(H_mat))) < 1e-7:
            return warp_affine(garment_rgb, garment_mask, garment_alpha, matched, target_hw)

    warped_rgb = cv2.warpPerspective(
        garment_rgb, H_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    warped_mask = cv2.warpPerspective(
        ((garment_mask > 127).astype(np.uint8)) * 255,
        H_mat,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_alpha = cv2.warpPerspective(
        alpha_src, H_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    return WarpResult(
        warped_rgb=warped_rgb,
        warped_mask=warped_mask,
        warped_alpha=np.clip(warped_alpha, 0.0, 1.0),
        method_used="perspective",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        validation=val,
    )


def _augment_outer_frame_points(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Add 4 affine-projected outer frame anchors around the garment bbox."""
    M, _ = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.LMEDS)
    if M is None:
        return src_pts, dst_pts

    min_x, min_y = src_pts.min(axis=0)
    max_x, max_y = src_pts.max(axis=0)
    pad_x = max(20.0, (max_x - min_x) * 0.45)
    pad_y = max(20.0, (max_y - min_y) * 0.30)

    extra_src = np.array(
        [
            [min_x - pad_x, min_y - pad_y],
            [max_x + pad_x, min_y - pad_y],
            [max_x + pad_x, max_y + pad_y],
            [min_x - pad_x, max_y + pad_y],
        ],
        dtype=np.float32,
    )
    ones = np.ones((4, 1), dtype=np.float32)
    extra_dst = (np.hstack([extra_src, ones]) @ M.T).astype(np.float32)

    return (
        np.vstack([src_pts, extra_src]).astype(np.float32),
        np.vstack([dst_pts, extra_dst]).astype(np.float32),
    )


def _rasterize_triangle_mesh(
    garment_rgb: np.ndarray,
    bin_src: np.ndarray,
    alpha_src: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    triangles: Sequence[Tuple[int, int, int]],
    target_hw: Tuple[int, int],
    expand_dst_px: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build unified inverse coordinate maps (map_x, map_y) over triangles and single-pass remap."""
    h, w = target_hw
    map_x = np.full((h, w), -1.0, dtype=np.float32)
    map_y = np.full((h, w), -1.0, dtype=np.float32)

    for simplex in triangles:
        t_src = src_pts[list(simplex)].astype(np.float32)
        t_dst = dst_pts[list(simplex)].astype(np.float32)

        area_src = abs(float((t_src[1, 0] - t_src[0, 0]) * (t_src[2, 1] - t_src[0, 1]) - (t_src[1, 1] - t_src[0, 1]) * (t_src[2, 0] - t_src[0, 0])))
        area_dst = abs(float((t_dst[1, 0] - t_dst[0, 0]) * (t_dst[2, 1] - t_dst[0, 1]) - (t_dst[1, 1] - t_dst[0, 1]) * (t_dst[2, 0] - t_dst[0, 0])))
        if area_src < 1e-2 or area_dst < 1e-2:
            continue

        # Inverse affine: dst -> src
        M_inv = cv2.getAffineTransform(t_dst, t_src)
        if not np.all(np.isfinite(M_inv)):
            continue

        # Optional slight outward expansion of destination triangle rasterization to
        # capture curved garment edges extending 1–6px beyond straight polygon chords
        if expand_dst_px > 0.0:
            tri_center = t_dst.mean(axis=0, keepdims=True)
            vecs = t_dst - tri_center
            lens = np.linalg.norm(vecs, axis=1, keepdims=True)
            t_fill = t_dst + vecs / np.maximum(lens, 1e-4) * expand_dst_px
        else:
            t_fill = t_dst

        dx0 = max(0, int(np.floor(t_fill[:, 0].min())))
        dy0 = max(0, int(np.floor(t_fill[:, 1].min())))
        dx1 = min(w, int(np.ceil(t_fill[:, 0].max())) + 1)
        dy1 = min(h, int(np.ceil(t_fill[:, 1].max())) + 1)
        if dx1 <= dx0 or dy1 <= dy0:
            continue

        pw, ph = dx1 - dx0, dy1 - dy0
        tri_mask = np.zeros((ph, pw), dtype=np.uint8)
        rel_poly = np.round(t_fill - np.array([dx0, dy0], dtype=np.float32)).astype(np.int32)
        cv2.fillConvexPoly(tri_mask, rel_poly, 1)
        ys_loc, xs_loc = np.where(tri_mask > 0)
        if ys_loc.size == 0:
            continue

        xs_abs = (xs_loc + dx0).astype(np.float32)
        ys_abs = (ys_loc + dy0).astype(np.float32)
        sx = M_inv[0, 0] * xs_abs + M_inv[0, 1] * ys_abs + M_inv[0, 2]
        sy = M_inv[1, 0] * xs_abs + M_inv[1, 1] * ys_abs + M_inv[1, 2]

        map_x[ys_loc + dy0, xs_loc + dx0] = sx
        map_y[ys_loc + dy0, xs_loc + dx0] = sy

    # Single-pass synchronized cv2.remap across RGB, binary mask (NEAREST), and soft alpha
    warped_rgb = cv2.remap(
        garment_rgb, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.remap(
        bin_src, map_x, map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_alpha = cv2.remap(
        alpha_src, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return warped_rgb, warped_mask, np.clip(warped_alpha, 0.0, 1.0)


def warp_mesh(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
) -> WarpResult:
    """Contour-constrained fixed-topology mesh warp with strictly localized control."""
    t0 = time.perf_counter()
    val = validate_warp_mesh(matched)
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "mesh", (time.perf_counter() - t0) * 1000.0, validation=val)

    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)
    bin_src = ((garment_mask > 127).astype(np.uint8)) * 255
    src_pts, dst_pts, triangles, _ = build_anatomical_mesh(matched)

    # Slight 6px outer triangle expansion allows curved sleeve/shoulder contours outside
    # straight chords to map cleanly via the boundary triangle's local affine frame
    # WITHOUT leaking across the neckline opening (since garment mask is 0 inside neckline!).
    warped_rgb, warped_mask, warped_alpha = _rasterize_triangle_mesh(
        garment_rgb, bin_src, alpha_src, src_pts, dst_pts, triangles, target_hw, expand_dst_px=8.0
    )
    return WarpResult(
        warped_rgb=warped_rgb,
        warped_mask=warped_mask,
        warped_alpha=warped_alpha,
        method_used="mesh",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        validation=val,
    )


def warp_piecewise_affine(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
) -> WarpResult:
    """Piecewise Affine warping over Delaunay triangulation of semantic landmarks."""
    t0 = time.perf_counter()
    val = validate_warp_mesh(matched)
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "piecewise_affine", (time.perf_counter() - t0) * 1000.0, validation=val)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)
    bin_src = ((garment_mask > 127).astype(np.uint8)) * 255

    src_pts, dst_pts = _augment_outer_frame_points(
        matched.garment_points, matched.body_points
    )

    try:
        tri = Delaunay(dst_pts)
    except Exception:
        return warp_perspective(garment_rgb, garment_mask, garment_alpha, matched, target_hw)

    triangles = [(int(s[0]), int(s[1]), int(s[2])) for s in tri.simplices]
    flipped = []
    degenerate = []
    for ids in triangles:
        a, b, c = ids
        src_area = float(np.cross(src_pts[b] - src_pts[a], src_pts[c] - src_pts[a]))
        dst_area = float(np.cross(dst_pts[b] - dst_pts[a], dst_pts[c] - dst_pts[a]))
        if abs(src_area) < 2.0 or abs(dst_area) < 2.0:
            degenerate.append(ids)
        elif src_area * dst_area < 0.0:
            flipped.append(ids)
    if flipped or degenerate:
        val.is_valid = False
        val.flipped_triangles.extend(flipped)
        val.degenerate_triangles.extend(degenerate)
        val.warning = "; ".join(
            x for x in (
                val.warning,
                f"piecewise triangulation: {len(flipped)} flipped, {len(degenerate)} degenerate",
            ) if x
        )
        return _identity_fallback(
            target_hw,
            "piecewise_affine",
            (time.perf_counter() - t0) * 1000.0,
            validation=val,
        )
    warped_rgb, warped_mask, warped_alpha = _rasterize_triangle_mesh(
        garment_rgb, bin_src, alpha_src, src_pts, dst_pts, triangles, target_hw, expand_dst_px=0.0
    )
    return WarpResult(
        warped_rgb=warped_rgb,
        warped_mask=warped_mask,
        warped_alpha=warped_alpha,
        method_used="piecewise_affine",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        validation=val,
    )


def _fit_tps_inverse(
    dst_pts: np.ndarray,
    src_pts: np.ndarray,
    regularization: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve Thin Plate Spline (TPS) mapping f: dst(x, y) -> src(u, v)."""
    n = dst_pts.shape[0]
    mean = dst_pts.mean(axis=0, keepdims=True)
    scale = float(np.maximum(dst_pts.std(axis=0).max(), 1.0))
    pts_n = (dst_pts - mean) / scale

    diff = pts_n[:, None, :] - pts_n[None, :, :]
    r2 = np.sum(diff ** 2, axis=-1)
    K = r2 * np.log(r2 + 1e-12)
    K += regularization * np.eye(n, dtype=np.float64)

    P = np.hstack([np.ones((n, 1), dtype=np.float64), pts_n.astype(np.float64)])
    L = np.zeros((n + 3, n + 3), dtype=np.float64)
    L[:n, :n] = K
    L[:n, n:] = P
    L[n:, :n] = P.T

    Y = np.zeros((n + 3, 2), dtype=np.float64)
    Y[:n, :] = src_pts.astype(np.float64)

    try:
        params = np.linalg.solve(L, Y)
    except np.linalg.LinAlgError:
        params = np.linalg.lstsq(L, Y, rcond=None)[0]

    return params, pts_n.astype(np.float64), np.array([mean[0, 0], mean[0, 1], scale], dtype=np.float64)


def warp_tps(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
    regularization: float = 0.012,
    grid_stride: int = 4,
) -> WarpResult:
    """Thin Plate Spline (TPS) non-rigid warping driven by semantic garment landmarks."""
    t0 = time.perf_counter()
    h, w = target_hw
    val = validate_warp_mesh(matched)
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "tps", (time.perf_counter() - t0) * 1000.0, validation=val)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)
    bin_src = ((garment_mask > 127).astype(np.uint8)) * 255

    dst_pts = matched.body_points.astype(np.float64)
    src_pts = matched.garment_points.astype(np.float64)

    params, ctrl_n, norm_meta = _fit_tps_inverse(
        dst_pts, src_pts, regularization=regularization
    )
    n = ctrl_n.shape[0]
    W = params[:n, :]
    A = params[n:, :]
    mean_x, mean_y, scale = norm_meta

    gh = max(16, (h + grid_stride - 1) // grid_stride + 1)
    gw = max(16, (w + grid_stride - 1) // grid_stride + 1)
    gx = np.linspace(0.0, float(w - 1), gw, dtype=np.float64)
    gy = np.linspace(0.0, float(h - 1), gh, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(gx, gy)

    flat_x = (grid_x.ravel() - mean_x) / scale
    flat_y = (grid_y.ravel() - mean_y) / scale
    pts_eval = np.stack([flat_x, flat_y], axis=-1)

    diff = pts_eval[:, None, :] - ctrl_n[None, :, :]
    r2 = np.sum(diff ** 2, axis=-1)
    U = r2 * np.log(r2 + 1e-12)

    mapped = (
        U @ W
        + A[0:1, :]
        + pts_eval[:, 0:1] * A[1:2, :]
        + pts_eval[:, 1:2] * A[2:3, :]
    )
    map_x_small = mapped[:, 0].reshape(gh, gw).astype(np.float32)
    map_y_small = mapped[:, 1].reshape(gh, gw).astype(np.float32)

    # Check Jacobian determinant inside garment bbox on coarse grid for fold detection
    du_dx = np.gradient(map_x_small, axis=1)
    du_dy = np.gradient(map_x_small, axis=0)
    dv_dx = np.gradient(map_y_small, axis=1)
    dv_dy = np.gradient(map_y_small, axis=0)
    det_j = du_dx * dv_dy - du_dy * dv_dx
    # Restrict check to active destination bbox
    x_min_d, y_min_d = matched.body_points.min(axis=0)
    x_max_d, y_max_d = matched.body_points.max(axis=0)
    in_roi = (grid_x >= x_min_d) & (grid_x <= x_max_d) & (grid_y >= y_min_d) & (grid_y <= y_max_d)
    if np.any(in_roi):
        val.tps_fold_ratio = round(float((det_j[in_roi] <= 0.0).mean()), 5)
    if val.tps_fold_ratio > 0.0:
        val.is_valid = False
        val.warning = "; ".join(
            x for x in (val.warning, f"TPS fold-over ({val.tps_fold_ratio:.3%} ROI)") if x
        )

    map_x = cv2.resize(map_x_small, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(map_y_small, (w, h), interpolation=cv2.INTER_LINEAR)

    warped_rgb = cv2.remap(
        garment_rgb, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.remap(
        bin_src, map_x, map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_alpha = cv2.remap(
        alpha_src, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    return WarpResult(
        warped_rgb=warped_rgb,
        warped_mask=warped_mask,
        warped_alpha=np.clip(warped_alpha, 0.0, 1.0),
        method_used="tps",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        validation=val,
    )


def warp_garment(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
    method: str = "tps",
) -> WarpResult:
    """Run requested warp, reject invalid output, and try validated fallbacks."""
    m = method.lower().strip()
    functions = {
        "affine": warp_affine,
        "perspective": warp_perspective,
        "piecewise_affine": warp_piecewise_affine,
        "mesh": warp_mesh,
        "contour_mesh": warp_mesh,
        "tps": warp_tps,
    }
    if m not in functions:
        raise ValueError(
            f"Unknown warp method '{method}'. Choose from: affine, perspective, piecewise_affine, mesh, tps."
        )

    hierarchy = {
        "tps": ["mesh", "piecewise_affine", "perspective", "affine"],
        "mesh": ["piecewise_affine", "tps", "perspective", "affine"],
        "contour_mesh": ["piecewise_affine", "tps", "perspective", "affine"],
        "piecewise_affine": ["mesh", "tps", "perspective", "affine"],
        "perspective": ["affine", "mesh", "piecewise_affine", "tps"],
        "affine": ["perspective", "mesh", "piecewise_affine", "tps"],
    }
    history: List[str] = []
    last_validation = None
    for candidate in [m, *hierarchy[m]]:
        result = functions[candidate](
            garment_rgb, garment_mask, garment_alpha, matched, target_hw
        )
        last_validation = result.validation or last_validation
        usable = (
            result.validation is not None
            and result.validation.is_valid
            and np.isfinite(result.warped_rgb).all()
            and np.isfinite(result.warped_alpha).all()
            and bool(np.any(result.warped_mask > 127))
        )
        if usable:
            result.fallback_history = history
            if candidate != m:
                result.method_used = f"{result.method_used} (fallback from {m})"
            return result
        reason = result.validation.warning if result.validation else "missing geometry validation"
        history.append(f"{candidate}: rejected ({reason or 'empty or non-finite warp'})")

    # Empty warp makes the compositor retain the original person pixels.
    h, w = target_hw
    if last_validation is None:
        last_validation = MeshValidationResult(is_valid=False)
    last_validation.is_valid = False
    last_validation.warning = "; ".join(
        x for x in (last_validation.warning, "All warp candidates rejected; original person image retained") if x
    )
    rejected = _identity_fallback(target_hw, m, 0.0, validation=last_validation)
    rejected.fallback_history = history
    return rejected
