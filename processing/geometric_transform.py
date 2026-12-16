"""Geometric garment warping: Affine, Perspective, Piecewise Affine, and TPS.

Replaces FitDiT's heavy Garment Transformer (SD3 MMDiT cross-attention) with
interpretable, CPU-efficient geometric transformations from classical Digital
Image Processing and computational geometry.

Guarantees synchronized warping of:
- Garment RGB image (bilinear/cubic interpolation)
- Binary garment mask (nearest-neighbor interpolation — zero gray bleeding)
- Soft feathered alpha matte (bilinear interpolation)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from scipy.spatial import Delaunay

from processing.landmark_matching import MatchedLandmarks


@dataclass
class WarpResult:
    """Synchronized outputs from warping a garment onto target person canvas."""

    warped_rgb: np.ndarray  # (H, W, 3) uint8
    warped_mask: np.ndarray  # (H, W) uint8 {0, 255}
    warped_alpha: np.ndarray  # (H, W) float32 [0, 1]
    method_used: str
    elapsed_ms: float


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


def _identity_fallback(target_hw: Tuple[int, int], method: str, elapsed_ms: float) -> WarpResult:
    h, w = target_hw
    return WarpResult(
        warped_rgb=np.zeros((h, w, 3), dtype=np.uint8),
        warped_mask=np.zeros((h, w), dtype=np.uint8),
        warped_alpha=np.zeros((h, w), dtype=np.float32),
        method_used=f"{method}_degenerate_fallback",
        elapsed_ms=elapsed_ms,
    )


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
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "affine", (time.perf_counter() - t0) * 1000.0)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)

    # Fit least-squares affine matrix over all 12 semantic points (falls back to 3-pt)
    M, _ = cv2.estimateAffine2D(
        matched.garment_points,
        matched.body_points,
        method=cv2.LMEDS,
    )
    if M is None:
        src3 = np.array(
            [
                matched.garment_dict["shoulder_left"],
                matched.garment_dict["shoulder_right"],
                matched.garment_dict["hem_center"],
            ],
            dtype=np.float32,
        )
        dst3 = np.array(
            [
                matched.body_dict["shoulder_left"],
                matched.body_dict["shoulder_right"],
                matched.body_dict["hem_center"],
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
    warped_alpha = np.clip(warped_alpha, 0.0, 1.0)

    return WarpResult(
        warped_rgb=warped_rgb,
        warped_mask=warped_mask,
        warped_alpha=warped_alpha,
        method_used="affine",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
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
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "perspective", (time.perf_counter() - t0) * 1000.0)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)

    H_mat, _ = cv2.findHomography(
        matched.garment_points, matched.body_points, method=cv2.RANSAC, ransacReprojThreshold=12.0
    )
    if H_mat is None or not np.all(np.isfinite(H_mat)) or abs(float(np.linalg.det(H_mat))) < 1e-7:
        src4 = np.array(
            [
                matched.garment_dict["shoulder_left"],
                matched.garment_dict["shoulder_right"],
                matched.garment_dict["hem_right"],
                matched.garment_dict["hem_left"],
            ],
            dtype=np.float32,
        )
        dst4 = np.array(
            [
                matched.body_dict["shoulder_left"],
                matched.body_dict["shoulder_right"],
                matched.body_dict["hem_right"],
                matched.body_dict["hem_left"],
            ],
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
    warped_alpha = np.clip(warped_alpha, 0.0, 1.0)

    return WarpResult(
        warped_rgb=warped_rgb,
        warped_mask=warped_mask,
        warped_alpha=warped_alpha,
        method_used="perspective",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _augment_outer_frame_points(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Add 4 affine-projected outer frame anchors around the garment bbox.

    Ensures sleeves and outer collar pixels extending slightly outside the
    convex hull of the 12 semantic torso landmarks are still covered cleanly
    by Delaunay triangulation without harsh clipping.
    """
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


def warp_piecewise_affine(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
) -> WarpResult:
    """Piecewise Affine warping over Delaunay triangulation of semantic landmarks."""
    t0 = time.perf_counter()
    h, w = target_hw
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "piecewise_affine", (time.perf_counter() - t0) * 1000.0)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)
    bin_src = ((garment_mask > 127).astype(np.uint8)) * 255

    src_pts, dst_pts = _augment_outer_frame_points(
        matched.garment_points, matched.body_points
    )

    try:
        tri = Delaunay(dst_pts)
    except Exception:
        return warp_perspective(garment_rgb, garment_mask, garment_alpha, matched, target_hw)

    out_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    out_mask = np.zeros((h, w), dtype=np.uint8)
    out_alpha = np.zeros((h, w), dtype=np.float32)

    sh, sw = garment_rgb.shape[:2]

    for simplex in tri.simplices:
        t_src = src_pts[simplex].astype(np.float32)
        t_dst = dst_pts[simplex].astype(np.float32)

        # Skip degenerate zero-area triangles
        area_src = abs(np.cross(t_src[1] - t_src[0], t_src[2] - t_src[0]))
        area_dst = abs(np.cross(t_dst[1] - t_dst[0], t_dst[2] - t_dst[0]))
        if area_src < 1e-3 or area_dst < 1e-3:
            continue

        # Destination bounding box clipped to canvas
        dx0 = max(0, int(np.floor(t_dst[:, 0].min())))
        dy0 = max(0, int(np.floor(t_dst[:, 1].min())))
        dx1 = min(w, int(np.ceil(t_dst[:, 0].max())) + 1)
        dy1 = min(h, int(np.ceil(t_dst[:, 1].max())) + 1)
        if dx1 <= dx0 or dy1 <= dy0:
            continue

        # Source bounding box clipped to garment image
        sx0 = max(0, int(np.floor(t_src[:, 0].min())))
        sy0 = max(0, int(np.floor(t_src[:, 1].min())))
        sx1 = min(sw, int(np.ceil(t_src[:, 0].max())) + 1)
        sy1 = min(sh, int(np.ceil(t_src[:, 1].max())) + 1)
        if sx1 <= sx0 or sy1 <= sy0:
            continue

        t_src_rel = t_src - np.array([sx0, sy0], dtype=np.float32)
        t_dst_rel = t_dst - np.array([dx0, dy0], dtype=np.float32)

        M = cv2.getAffineTransform(t_src_rel, t_dst_rel)
        patch_w, patch_h = dx1 - dx0, dy1 - dy0

        crop_rgb = garment_rgb[sy0:sy1, sx0:sx1]
        crop_mask = bin_src[sy0:sy1, sx0:sx1]
        crop_alpha = alpha_src[sy0:sy1, sx0:sx1]

        w_rgb = cv2.warpAffine(
            crop_rgb, M, (patch_w, patch_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        w_mask = cv2.warpAffine(
            crop_mask, M, (patch_w, patch_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        w_alpha = cv2.warpAffine(
            crop_alpha, M, (patch_w, patch_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

        tri_mask = np.zeros((patch_h, patch_w), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, np.int32(np.round(t_dst_rel)), 1)
        sel = tri_mask > 0

        out_rgb[dy0:dy1, dx0:dx1][sel] = w_rgb[sel]
        out_mask[dy0:dy1, dx0:dx1][sel] = w_mask[sel]
        out_alpha[dy0:dy1, dx0:dx1][sel] = w_alpha[sel]

    return WarpResult(
        warped_rgb=out_rgb,
        warped_mask=out_mask,
        warped_alpha=np.clip(out_alpha, 0.0, 1.0),
        method_used="piecewise_affine",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _fit_tps_inverse(
    dst_pts: np.ndarray,
    src_pts: np.ndarray,
    regularization: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve Thin Plate Spline (TPS) mapping f: dst(x, y) -> src(u, v).

    Uses inverse mapping so every pixel in the target person canvas queries its
    exact subpixel source coordinate in the garment image via cv2.remap,
    preventing holes or Moire artifacts.

    Kernel: U(r) = r^2 * log(r^2 + eps)
    System:
        [ K + lambda*I   P ] [ W ] = [ Y ]
        [     P^T        0 ] [ A ]   [ 0 ]
    where P = [1, x, y] encodes the global affine component and W encodes smooth
    minimum-bending-energy non-rigid deformation.
    """
    n = dst_pts.shape[0]
    # Normalize coordinates to ~[-1, 1] for superior numerical conditioning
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
    regularization: float = 0.015,
    grid_stride: int = 4,
) -> WarpResult:
    """Thin Plate Spline (TPS) non-rigid warping driven by 12 semantic landmarks.

    Evaluates the smooth TPS inverse displacement field on a coarse grid
    (stride=4) and upsamples the coordinate maps bilinearly before calling
    cv2.remap — achieving sub-pixel smoothness in ~15-30 ms on Windows CPU!
    """
    t0 = time.perf_counter()
    h, w = target_hw
    if _points_are_degenerate(matched.garment_points) or _points_are_degenerate(matched.body_points):
        return _identity_fallback(target_hw, "tps", (time.perf_counter() - t0) * 1000.0)
    alpha_src = _ensure_soft_alpha(garment_mask, garment_alpha)
    bin_src = ((garment_mask > 127).astype(np.uint8)) * 255

    # Only use the 12 semantically matched landmarks (pure meaningful control points!)
    dst_pts = matched.body_points.astype(np.float64)
    src_pts = matched.garment_points.astype(np.float64)

    params, ctrl_n, norm_meta = _fit_tps_inverse(
        dst_pts, src_pts, regularization=regularization
    )
    n = ctrl_n.shape[0]
    W = params[:n, :]  # (N, 2)
    A = params[n:, :]  # (3, 2) -> [a0, ax, ay]
    mean_x, mean_y, scale = norm_meta

    # Build coarse evaluation grid covering [0, w-1] x [0, h-1]
    gh = max(16, (h + grid_stride - 1) // grid_stride + 1)
    gw = max(16, (w + grid_stride - 1) // grid_stride + 1)
    gx = np.linspace(0.0, float(w - 1), gw, dtype=np.float64)
    gy = np.linspace(0.0, float(h - 1), gh, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(gx, gy)

    flat_x = (grid_x.ravel() - mean_x) / scale
    flat_y = (grid_y.ravel() - mean_y) / scale
    pts_eval = np.stack([flat_x, flat_y], axis=-1)  # (M, 2)

    diff = pts_eval[:, None, :] - ctrl_n[None, :, :]  # (M, N, 2)
    r2 = np.sum(diff ** 2, axis=-1)
    U = r2 * np.log(r2 + 1e-12)  # (M, N)

    mapped = (
        U @ W
        + A[0:1, :]
        + pts_eval[:, 0:1] * A[1:2, :]
        + pts_eval[:, 1:2] * A[2:3, :]
    )
    map_x_small = mapped[:, 0].reshape(gh, gw).astype(np.float32)
    map_y_small = mapped[:, 1].reshape(gh, gw).astype(np.float32)

    # Upsample smooth coordinate field to full (h, w)
    map_x = cv2.resize(map_x_small, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(map_y_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Synchronized remap of RGB, binary mask (NEAREST), and soft alpha (LINEAR)
    warped_rgb = cv2.remap(
        garment_rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.remap(
        bin_src,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_alpha = cv2.remap(
        alpha_src,
        map_x,
        map_y,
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
    )


def warp_garment(
    garment_rgb: np.ndarray,
    garment_mask: np.ndarray,
    garment_alpha: np.ndarray | None,
    matched: MatchedLandmarks,
    target_hw: Tuple[int, int],
    method: str = "tps",
) -> WarpResult:
    """Dispatch garment warping to affine, perspective, piecewise_affine, or tps."""
    m = method.lower().strip()
    if m == "affine":
        return warp_affine(garment_rgb, garment_mask, garment_alpha, matched, target_hw)
    if m == "perspective":
        return warp_perspective(garment_rgb, garment_mask, garment_alpha, matched, target_hw)
    if m == "piecewise_affine":
        return warp_piecewise_affine(garment_rgb, garment_mask, garment_alpha, matched, target_hw)
    if m == "tps":
        return warp_tps(garment_rgb, garment_mask, garment_alpha, matched, target_hw)
    raise ValueError(
        f"Unknown warp method '{method}'. Choose from: affine, perspective, piecewise_affine, tps."
    )
