"""Edge-preserving Guided Filter for probability map boundary refinement.

Implements both Grayscale and Full 3-Channel Color Guided Filtering
(He, Sun & Tang, IEEE TPAMI 2013) in O(N) time using OpenCV box filters
(zero extra dependencies, CPU-friendly).

Pipeline position:
    Mini U-Net raw probability map (unletterboxed to garment RGB coordinates)
        -> Guided Filter (using garment RGB as guidance image)
        -> Thresholding & Morphology

Academic note:
    Guided Filter assumes a local linear model `q_i = a_k^T I_i + b_k` inside
    each window `omega_k` of radius `r`. When `I` (garment RGB) has a strong
    edge at the garment boundary and `eps` is small, `q` aligns sharply to the
    garment contour. Caution: if strong interior fabric patterns/stripes or
    cluttered background edges exist inside `omega_k`, overly small `eps` or
    large `r` can transfer texture edges into the probability map — hence `r`
    and `eps` MUST be selected on validation!
"""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np


def _box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    ksize = 2 * max(1, int(radius)) + 1
    return cv2.boxFilter(
        arr.astype(np.float32),
        ddepth=-1,
        ksize=(ksize, ksize),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def guided_filter_gray(
    guide_rgb: np.ndarray,
    prob_map: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
) -> np.ndarray:
    """Fast 1-channel luminance Guided Filter on probability map [0, 1]."""
    if guide_rgb.ndim == 3:
        I = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    else:
        I = guide_rgb.astype(np.float32)
        if I.max() > 1.0:
            I = I / 255.0

    p = np.clip(prob_map.astype(np.float32), 0.0, 1.0)
    if I.shape[:2] != p.shape[:2]:
        I = cv2.resize(I, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_LINEAR)

    mean_I = _box_mean(I, radius)
    mean_p = _box_mean(p, radius)
    mean_Ip = _box_mean(I * p, radius)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = _box_mean(I * I, radius)
    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)

    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I

    mean_a = _box_mean(a, radius)
    mean_b = _box_mean(b, radius)

    q = mean_a * I + mean_b
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def guided_filter_color(
    guide_rgb: np.ndarray,
    prob_map: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
) -> np.ndarray:
    """Exact 3-channel Color Guided Filter (3x3 local covariance inversion).

    Solves (Sigma_k + eps * I_3) a_k = cov(I, p)_k analytically at every pixel
    using cofactors/determinant of the symmetric 3x3 covariance matrix.
    """
    if guide_rgb.ndim != 3 or guide_rgb.shape[2] != 3:
        return guided_filter_gray(guide_rgb, prob_map, radius=radius, eps=eps)

    I = guide_rgb.astype(np.float32) / 255.0
    p = np.clip(prob_map.astype(np.float32), 0.0, 1.0)
    if I.shape[:2] != p.shape[:2]:
        I = cv2.resize(I, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_LINEAR)

    Ir, Ig, Ib = I[:, :, 0], I[:, :, 1], I[:, :, 2]

    mean_r = _box_mean(Ir, radius)
    mean_g = _box_mean(Ig, radius)
    mean_b = _box_mean(Ib, radius)
    mean_p = _box_mean(p, radius)

    cov_rp = _box_mean(Ir * p, radius) - mean_r * mean_p
    cov_gp = _box_mean(Ig * p, radius) - mean_g * mean_p
    cov_bp = _box_mean(Ib * p, radius) - mean_b * mean_p

    # Symmetric 3x3 covariance matrix Sigma + eps * I
    eps_f = float(eps)
    v_rr = _box_mean(Ir * Ir, radius) - mean_r * mean_r + eps_f
    v_rg = _box_mean(Ir * Ig, radius) - mean_r * mean_g
    v_rb = _box_mean(Ir * Ib, radius) - mean_r * mean_b
    v_gg = _box_mean(Ig * Ig, radius) - mean_g * mean_g + eps_f
    v_gb = _box_mean(Ig * Ib, radius) - mean_g * mean_b
    v_bb = _box_mean(Ib * Ib, radius) - mean_b * mean_b + eps_f

    # Analytical inverse of symmetric 3x3 matrix via cofactors
    inv_rr = v_gg * v_bb - v_gb * v_gb
    inv_rg = v_rb * v_gb - v_rg * v_bb
    inv_rb = v_rg * v_gb - v_rb * v_gg
    inv_gg = v_rr * v_bb - v_rb * v_rb
    inv_gb = v_rg * v_rb - v_rr * v_gb
    inv_bb = v_rr * v_gg - v_rg * v_rg

    det = v_rr * inv_rr + v_rg * inv_rg + v_rb * inv_rb
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)

    ar = (inv_rr * cov_rp + inv_rg * cov_gp + inv_rb * cov_bp) / det
    ag = (inv_rg * cov_rp + inv_gg * cov_gp + inv_gb * cov_bp) / det
    ab = (inv_rb * cov_rp + inv_gb * cov_gp + inv_bb * cov_bp) / det

    b = mean_p - (ar * mean_r + ag * mean_g + ab * mean_b)

    mean_ar = _box_mean(ar, radius)
    mean_ag = _box_mean(ag, radius)
    mean_ab = _box_mean(ab, radius)
    mean_b = _box_mean(b, radius)

    q = mean_ar * Ir + mean_ag * Ig + mean_ab * Ib + mean_b
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def refine_prob_with_guided_filter(
    guide_rgb: np.ndarray,
    prob_map: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
    use_color_guide: bool = True,
) -> Tuple[np.ndarray, float]:
    """Apply Guided Filter to a probability map in the garment image coordinate system.

    Returns:
        (filtered_prob_map_float32, elapsed_ms)
    """
    t0 = time.perf_counter()
    if use_color_guide:
        filtered = guided_filter_color(guide_rgb, prob_map, radius=radius, eps=eps)
    else:
        filtered = guided_filter_gray(guide_rgb, prob_map, radius=radius, eps=eps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return filtered, elapsed_ms
