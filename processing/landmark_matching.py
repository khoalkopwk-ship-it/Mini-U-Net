"""Semantic garment landmark detection and garment-to-body landmark matching.

Extracts 12 anatomically meaningful control points from the garment binary mask
contour (collar, shoulders, armpits/sides, waist, bottom hem) and computes
their corresponding target coordinates on the person's upper body derived from
MediaPipe Pose landmarks.

Because every TPS / Piecewise Affine / Perspective control point corresponds to
a real physical garment structure (NOT random grid points), non-rigid warping
preserves neckline shape, shoulder alignment, waist taper, and bottom hem level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from processing.pose_detection import PoseResult


# Canonical ordered list of 12 semantic garment landmarks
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


@dataclass
class ManualAdjustments:
    """User-editable offsets/scales for correcting automatic landmark alignment."""

    dx: float = 0.0  # Horizontal shift in pixels
    dy: float = 0.0  # Vertical shift in pixels
    scale_x: float = 1.0  # Width multiplier
    scale_y: float = 1.0  # Height multiplier
    shoulder_lift: float = 0.0  # Vertical adjustment specifically for shoulders/collar
    hem_extend: float = 0.0  # Extra bottom extension in pixels
    point_overrides: Optional[Dict[str, Tuple[float, float]]] = None


@dataclass
class MatchedLandmarks:
    """Paired source (garment) and destination (person body) control points."""

    names: List[str]
    garment_points: np.ndarray  # (N, 2) float32 in garment image coordinates
    body_points: np.ndarray  # (N, 2) float32 in person image coordinates
    garment_dict: Dict[str, Tuple[float, float]]
    body_dict: Dict[str, Tuple[float, float]]
    garment_bbox: Tuple[int, int, int, int]  # (x, y, w, h)


def _row_span(binary_mask: np.ndarray, y: int) -> Optional[Tuple[int, int]]:
    """Return (min_x, max_x) of foreground pixels on row y, or None if empty."""
    h = binary_mask.shape[0]
    y_clamped = int(np.clip(y, 0, h - 1))
    xs = np.where(binary_mask[y_clamped] > 127)[0]
    if xs.size == 0:
        return None
    return int(xs[0]), int(xs[-1])


def _col_top(binary_mask: np.ndarray, x: int, y_min: int, y_max: int) -> Optional[int]:
    """Return smallest y with foreground pixel in column x within [y_min, y_max]."""
    w = binary_mask.shape[1]
    x_clamped = int(np.clip(x, 0, w - 1))
    ys = np.where(binary_mask[y_min : y_max + 1, x_clamped] > 127)[0]
    if ys.size == 0:
        return None
    return int(y_min + ys[0])


def _col_bottom(binary_mask: np.ndarray, x: int, y_min: int, y_max: int) -> Optional[int]:
    """Return largest y with foreground pixel in column x within [y_min, y_max]."""
    w = binary_mask.shape[1]
    x_clamped = int(np.clip(x, 0, w - 1))
    ys = np.where(binary_mask[y_min : y_max + 1, x_clamped] > 127)[0]
    if ys.size == 0:
        return None
    return int(y_min + ys[-1])


def detect_garment_landmarks(
    garment_mask: np.ndarray,
) -> Tuple[Dict[str, Tuple[float, float]], Tuple[int, int, int, int]]:
    """Detect 12 semantic landmarks from a binary garment mask's contour & geometry."""
    binary = ((garment_mask > 127).astype(np.uint8)) * 255
    ys, xs = np.where(binary > 127)
    h, w = binary.shape[:2]

    if xs.size < 20:
        # Fallback bounding box if mask is degenerate
        x0, y0, bw, bh = int(w * 0.15), int(h * 0.1), int(w * 0.7), int(h * 0.8)
    else:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw = max(10, x1 - x0)
        bh = max(10, y1 - y0)

    cx = x0 + bw * 0.5
    y1 = y0 + bh

    # 1. Collar center: find top-most garment pixel along the central vertical strip
    collar_y_candidates = []
    for dx in range(-max(2, bw // 20), max(3, bw // 20) + 1):
        ty = _col_top(binary, int(round(cx + dx)), y0, y0 + int(bh * 0.35))
        if ty is not None:
            collar_y_candidates.append(ty)
    collar_center_y = float(np.median(collar_y_candidates)) if collar_y_candidates else float(y0 + bh * 0.08)

    # 2. Collar left / right: top peaks around ~18% on either side of centerline
    cl_x = int(round(cx - bw * 0.18))
    cr_x = int(round(cx + bw * 0.18))
    cl_y = _col_top(binary, cl_x, y0, y0 + int(bh * 0.30))
    cr_y = _col_top(binary, cr_x, y0, y0 + int(bh * 0.30))
    collar_left = (float(cl_x), float(cl_y if cl_y is not None else y0 + bh * 0.03))
    collar_right = (float(cr_x), float(cr_y if cr_y is not None else y0 + bh * 0.03))
    collar_center = (float(cx), max(collar_center_y, min(collar_left[1], collar_right[1])))

    # 3. Left / right shoulder outer points (upper 12-16% of garment height)
    shoulder_row = y0 + int(round(bh * 0.13))
    s_span = _row_span(binary, shoulder_row)
    if s_span is not None:
        sh_lx, sh_rx = float(s_span[0]), float(s_span[1])
    else:
        sh_lx, sh_rx = float(x0 + bw * 0.12), float(x0 + bw * 0.88)
    # Clamp shoulders slightly inward if wide sleeves flare outward
    shoulder_left = (sh_lx, float(shoulder_row))
    shoulder_right = (sh_rx, float(shoulder_row))

    # 4. Armpit / upper-torso side points (~34% height; detect narrowest torso width
    #    in [0.28, 0.45] height band to separate torso body from outward sleeves)
    armpit_y = y0 + int(round(bh * 0.34))
    best_y = armpit_y
    best_span = _row_span(binary, armpit_y)
    # Scan upper-mid rows to locate the torso width just below sleeves
    for frac in (0.30, 0.33, 0.36, 0.39, 0.42):
        ry = y0 + int(round(bh * frac))
        sp = _row_span(binary, ry)
        if sp is not None and (best_span is None or (sp[1] - sp[0]) < (best_span[1] - best_span[0])):
            best_span = sp
            best_y = ry
    if best_span is not None:
        armpit_left = (float(best_span[0]), float(best_y))
        armpit_right = (float(best_span[1]), float(best_y))
    else:
        armpit_left = (float(x0 + bw * 0.16), float(armpit_y))
        armpit_right = (float(x0 + bw * 0.84), float(armpit_y))

    # 5. Waist points (~64% height)
    waist_y = y0 + int(round(bh * 0.64))
    w_span = _row_span(binary, waist_y)
    if w_span is not None:
        waist_left = (float(w_span[0]), float(waist_y))
        waist_right = (float(w_span[1]), float(waist_y))
    else:
        waist_left = (float(x0 + bw * 0.18), float(waist_y))
        waist_right = (float(x0 + bw * 0.82), float(waist_y))

    # 6. Bottom hem points (~94% height so corners sit securely on fabric)
    hem_y = y0 + int(round(bh * 0.94))
    h_span = _row_span(binary, hem_y)
    if h_span is None:
        h_span = _row_span(binary, y0 + int(round(bh * 0.88)))
    if h_span is not None:
        hem_left = (float(h_span[0]), float(hem_y))
        hem_right = (float(h_span[1]), float(hem_y))
    else:
        hem_left = (float(x0 + bw * 0.16), float(hem_y))
        hem_right = (float(x0 + bw * 0.84), float(hem_y))

    hc_y = _col_bottom(binary, int(round(cx)), y0 + int(bh * 0.70), y1)
    hem_center = (float(cx), float(hc_y if hc_y is not None else y1))

    pts = {
        "collar_left": collar_left,
        "collar_center": collar_center,
        "collar_right": collar_right,
        "shoulder_left": shoulder_left,
        "shoulder_right": shoulder_right,
        "armpit_left": armpit_left,
        "armpit_right": armpit_right,
        "waist_left": waist_left,
        "waist_right": waist_right,
        "hem_left": hem_left,
        "hem_center": hem_center,
        "hem_right": hem_right,
    }
    return pts, (x0, y0, bw, bh)


def match_garment_to_body(
    garment_mask: np.ndarray,
    pose: PoseResult,
    adjustments: Optional[ManualAdjustments] = None,
) -> MatchedLandmarks:
    """Compute paired garment -> body target coordinates for 12 semantic points."""
    adj = adjustments or ManualAdjustments()
    garment_dict, bbox = detect_garment_landmarks(garment_mask)
    torso = pose.get_image_ordered_torso()

    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    h_l = np.array(torso["hip_left"], dtype=np.float32)
    h_r = np.array(torso["hip_right"], dtype=np.float32)

    shoulder_mid = 0.5 * (s_l + s_r)
    hip_mid = 0.5 * (h_l + h_r)

    # Local torso orthonormal basis: u_x along shoulders (left->right), u_y down torso
    vec_x = s_r - s_l
    shoulder_w = float(np.linalg.norm(vec_x))
    if shoulder_w < 10.0:
        shoulder_w = float(pose.image_shape[1]) * 0.30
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

    # Garment aspect/proportion ratios help preserve natural sleeve/body width
    g_sh_w = max(1.0, garment_dict["shoulder_right"][0] - garment_dict["shoulder_left"][0])
    g_ap_w = max(1.0, garment_dict["armpit_right"][0] - garment_dict["armpit_left"][0])
    g_wa_w = max(1.0, garment_dict["waist_right"][0] - garment_dict["waist_left"][0])
    g_hm_w = max(1.0, garment_dict["hem_right"][0] - garment_dict["hem_left"][0])

    # Expand slightly beyond skeletal joint centers so fabric covers shoulder crests & seams
    base_sh_half = shoulder_w * 0.72 * adj.scale_x
    # Ratio of garment waist/hem to garment shoulder keeps loose vs fitted silhouettes realistic
    ap_ratio = float(np.clip(g_ap_w / g_sh_w, 0.65, 1.05))
    wa_ratio = float(np.clip(g_wa_w / g_sh_w, 0.60, 1.05))
    hm_ratio = float(np.clip(g_hm_w / g_sh_w, 0.62, 1.12))

    hip_w = float(np.linalg.norm(h_r - h_l))
    hip_half = max(hip_w * 0.70, base_sh_half * hm_ratio) * adj.scale_x
    waist_half = (0.45 * base_sh_half * wa_ratio + 0.55 * hip_half * 0.94)
    armpit_half = base_sh_half * max(0.76, ap_ratio)

    # Vertical span: MediaPipe shoulder joints sit INSIDE the deltoid joint (~8% below
    # the upper shoulder surface), so shift collar & shoulder crest upward naturally.
    top_y_offset = -torso_h * 0.16 * adj.scale_y + adj.shoulder_lift
    collar_dip = -torso_h * 0.02 * adj.scale_y + adj.shoulder_lift
    sh_y = -torso_h * 0.06 * adj.scale_y + adj.shoulder_lift
    ap_y = torso_h * 0.25 * adj.scale_y
    wa_y = torso_h * 0.62 * adj.scale_y
    hem_y = torso_h * 1.05 * adj.scale_y + adj.hem_extend

    # Interpolate torso centerline smoothly between shoulder_mid and hip_mid
    def center_at(y_dist: float) -> np.ndarray:
        t = float(np.clip(y_dist / max(1.0, torso_h), -0.2, 1.25))
        return shoulder_mid + t * (hip_mid - shoulder_mid)

    shift = np.array([adj.dx, adj.dy], dtype=np.float32)

    raw_body: Dict[str, np.ndarray] = {
        "collar_left": shoulder_mid - u_x * (shoulder_w * 0.22 * adj.scale_x) + u_y * top_y_offset,
        "collar_center": shoulder_mid + u_y * collar_dip,
        "collar_right": shoulder_mid + u_x * (shoulder_w * 0.22 * adj.scale_x) + u_y * top_y_offset,
        "shoulder_left": shoulder_mid - u_x * base_sh_half + u_y * sh_y,
        "shoulder_right": shoulder_mid + u_x * base_sh_half + u_y * sh_y,
        "armpit_left": center_at(ap_y) - u_x * armpit_half,
        "armpit_right": center_at(ap_y) + u_x * armpit_half,
        "waist_left": center_at(wa_y) - u_x * waist_half,
        "waist_right": center_at(wa_y) + u_x * waist_half,
        "hem_left": center_at(hem_y) - u_x * hip_half,
        "hem_center": center_at(hem_y + torso_h * 0.02),
        "hem_right": center_at(hem_y) + u_x * hip_half,
    }

    body_dict: Dict[str, Tuple[float, float]] = {}
    img_h, img_w = pose.image_shape
    # Safe bounds allow slight off-canvas garment extension while catching wild/NaN overrides
    min_x, max_x = -0.35 * img_w, 1.35 * img_w
    min_y, max_y = -0.35 * img_h, 1.35 * img_h

    for name in LANDMARK_ORDER:
        pt = raw_body[name] + shift
        if adj.point_overrides and name in adj.point_overrides:
            ox, oy = adj.point_overrides[name]
            if np.isfinite(ox) and np.isfinite(oy):
                px = float(np.clip(ox, min_x, max_x))
                py = float(np.clip(oy, min_y, max_y))
                body_dict[name] = (px, py)
            else:
                body_dict[name] = (
                    float(np.clip(pt[0], min_x, max_x)),
                    float(np.clip(pt[1], min_y, max_y)),
                )
        else:
            body_dict[name] = (
                float(np.clip(pt[0], min_x, max_x)),
                float(np.clip(pt[1], min_y, max_y)),
            )

    garment_arr = np.array(
        [garment_dict[n] for n in LANDMARK_ORDER], dtype=np.float32
    )
    body_arr = np.array(
        [body_dict[n] for n in LANDMARK_ORDER], dtype=np.float32
    )

    # Guard against degenerate collapsed target landmarks (e.g. user clicked every point identically)
    span_x = float(body_arr[:, 0].max() - body_arr[:, 0].min())
    span_y = float(body_arr[:, 1].max() - body_arr[:, 1].min())
    if span_x < 10.0 or span_y < 10.0:
        for name in LANDMARK_ORDER:
            pt = raw_body[name]
            body_dict[name] = (
                float(np.clip(pt[0], min_x, max_x)),
                float(np.clip(pt[1], min_y, max_y)),
            )
        body_arr = np.array([body_dict[n] for n in LANDMARK_ORDER], dtype=np.float32)

    return MatchedLandmarks(
        names=list(LANDMARK_ORDER),
        garment_points=garment_arr,
        body_points=body_arr,
        garment_dict=garment_dict,
        body_dict=body_dict,
        garment_bbox=bbox,
    )


def draw_landmarks_overlay(
    image_rgb: np.ndarray,
    points_dict: Dict[str, Tuple[float, float]],
    title: str = "",
) -> np.ndarray:
    """Visualize the 12 semantic landmarks and garment contour polygon."""
    vis = image_rgb.copy()
    poly_order = [
        "collar_left",
        "collar_center",
        "collar_right",
        "shoulder_right",
        "armpit_right",
        "waist_right",
        "hem_right",
        "hem_center",
        "hem_left",
        "waist_left",
        "armpit_left",
        "shoulder_left",
    ]
    pts = np.array(
        [[int(round(points_dict[k][0])), int(round(points_dict[k][1]))] for k in poly_order],
        dtype=np.int32,
    )
    cv2.polylines(vis, [pts], isClosed=True, color=(50, 180, 255), thickness=2, lineType=cv2.LINE_AA)

    for idx, name in enumerate(LANDMARK_ORDER):
        x, y = int(round(points_dict[name][0])), int(round(points_dict[name][1]))
        cv2.circle(vis, (x, y), 5, (255, 60, 60), -1, cv2.LINE_AA)
        cv2.circle(vis, (x, y), 6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(idx + 1),
            (x + 6, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            str(idx + 1),
            (x + 6, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    if title:
        cv2.putText(
            vis, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3, cv2.LINE_AA
        )
        cv2.putText(
            vis, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 120, 255), 1, cv2.LINE_AA
        )
    return vis
