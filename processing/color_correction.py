"""Illumination harmonization and controlled histogram matching in CIELAB space.

Goal (Section 10):
Match the ambient brightness and subtle lighting temperature of the target
person's photograph WITHOUT altering the garment's intrinsic dye color,
prints, logos, or high-frequency fabric texture.

Methods:
- LAB Luminance Transfer: aligns mean and bounded std of L* channel to the
  person's torso illumination, plus subtle damped a*/b* ambient white balance.
- Controlled Histogram Matching: piecewise CDF matching strictly on the L*
  channel blended with factor `strength` to prevent over-flattening patterns.
- Hybrid LAB + Controlled Histogram (`lab_hybrid`, default): combines both
  for natural lighting consistency across indoor/outdoor photos.
"""

from __future__ import annotations

import cv2
import numpy as np


def _luminance_cdf_match(
    src_l: np.ndarray,
    ref_l: np.ndarray,
    src_mask: np.ndarray,
    ref_mask: np.ndarray,
) -> np.ndarray:
    """Match luminance histogram CDF of src_l[src_mask] to ref_l[ref_mask]."""
    src_vals = src_l[src_mask].astype(np.uint8)
    ref_vals = ref_l[ref_mask].astype(np.uint8)
    if src_vals.size < 32 or ref_vals.size < 32:
        return src_l.copy()

    src_hist, _ = np.histogram(src_vals, bins=256, range=(0, 256))
    ref_hist, _ = np.histogram(ref_vals, bins=256, range=(0, 256))

    src_cdf = np.cumsum(src_hist).astype(np.float64)
    src_cdf /= max(1.0, src_cdf[-1])
    ref_cdf = np.cumsum(ref_hist).astype(np.float64)
    ref_cdf /= max(1.0, ref_cdf[-1])

    # Build 256-entry lookup table mapping src intensity -> ref intensity
    lut = np.interp(src_cdf, ref_cdf, np.arange(256)).astype(np.float32)
    matched = src_l.copy()
    matched[src_mask] = lut[src_vals]
    return matched


def correct_lighting_lab(
    warped_garment_rgb: np.ndarray,
    person_rgb: np.ndarray,
    garment_mask: np.ndarray,
    strength: float = 0.45,
) -> np.ndarray:
    """Harmonize garment lightness (L*) and mild ambient cast (a*, b*) in CIELAB.

    Notice we deliberately avoid full Reinhard color transfer on a*/b*, which
    would tint a red shirt blue if the person previously wore a blue shirt!
    Instead, we harmonize luminance strongly and transfer only a tiny bounded
    ambient color cast (<= 12% of strength, clamped to +/- 6 LAB units).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return warped_garment_rgb.copy()

    fg = garment_mask > 127
    if fg.sum() < 50:
        return warped_garment_rgb.copy()

    g_lab = cv2.cvtColor(warped_garment_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    p_lab = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample ambient lighting from a dilated ring around the garment + torso region
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    dilated = cv2.dilate((fg.astype(np.uint8) * 255), kernel, iterations=1) > 127
    ring = dilated & (~fg)
    ref_region = ring if ring.sum() >= 100 else fg

    src_L = g_lab[:, :, 0][fg]
    ref_L = p_lab[:, :, 0][ref_region]

    src_mean, src_std = float(src_L.mean()), float(src_L.std()) + 1e-5
    ref_mean, ref_std = float(ref_L.mean()), float(ref_L.std()) + 1e-5

    # Bound contrast scaling tightly so dark/light garments keep their identity
    # (e.g. a black t-shirt should not turn gray, and a white shirt should stay crisp!)
    mean_shift = float(np.clip(ref_mean - src_mean, -38.0, 38.0))
    std_ratio = float(np.clip(ref_std / src_std, 0.80, 1.25))

    adj_L = (g_lab[:, :, 0] - src_mean) * (1.0 + strength * (std_ratio - 1.0)) + src_mean + strength * mean_shift
    g_lab[:, :, 0][fg] = np.clip(adj_L[fg], 0.0, 255.0)

    # Subtle ambient lighting temperature cast on a*/b* (strictly bounded +/- 5 units)
    wb_strength = strength * 0.12
    for ch in (1, 2):
        src_c = float(g_lab[:, :, ch][fg].mean())
        ref_c = float(p_lab[:, :, ch][ref_region].mean())
        delta = float(np.clip((ref_c - 128.0) * wb_strength, -5.0, 5.0))
        g_lab[:, :, ch][fg] = np.clip(g_lab[:, :, ch][fg] + delta, 0.0, 255.0)

    out_rgb = cv2.cvtColor(g_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_rgb


def match_histogram_controlled(
    warped_garment_rgb: np.ndarray,
    person_rgb: np.ndarray,
    garment_mask: np.ndarray,
    strength: float = 0.30,
) -> np.ndarray:
    """Controlled luminance-only histogram matching to align exposure curves."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return warped_garment_rgb.copy()

    fg = garment_mask > 127
    if fg.sum() < 50:
        return warped_garment_rgb.copy()

    g_lab = cv2.cvtColor(warped_garment_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    p_lab = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Use ambient ring around the garment (NOT old shirt pixels inside fg, which may
    # be pitch-black or have bright logos that distort histogram matching!)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    dilated = cv2.dilate((fg.astype(np.uint8) * 255), kernel, iterations=1) > 127
    ring = dilated & (~fg)
    ref_region = ring if ring.sum() >= 100 else fg

    matched_L = _luminance_cdf_match(g_lab[:, :, 0], p_lab[:, :, 0], fg, ref_region)
    # Limit max per-pixel shift so dark/white prints & logos retain authentic tone
    delta = np.clip(matched_L - g_lab[:, :, 0], -22.0, 22.0)
    g_lab[:, :, 0][fg] = np.clip(g_lab[:, :, 0][fg] + strength * delta[fg], 0.0, 255.0)

    return cv2.cvtColor(g_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def correct_garment_color(
    warped_garment_rgb: np.ndarray,
    person_rgb: np.ndarray,
    garment_mask: np.ndarray,
    method: str = "lab_hybrid",
    strength: float = 0.45,
) -> np.ndarray:
    """Dispatch garment illumination/color harmonization."""
    m = method.lower().strip()
    if m == "none" or strength <= 1e-4:
        return warped_garment_rgb.copy()
    if m == "lab":
        return correct_lighting_lab(warped_garment_rgb, person_rgb, garment_mask, strength=strength)
    if m == "histogram":
        return match_histogram_controlled(warped_garment_rgb, person_rgb, garment_mask, strength=strength)
    if m == "lab_hybrid":
        step1 = correct_lighting_lab(warped_garment_rgb, person_rgb, garment_mask, strength=strength)
        step2 = match_histogram_controlled(step1, person_rgb, garment_mask, strength=strength * 0.35)
        return step2
    raise ValueError(
        f"Unknown color correction method '{method}'. Choose from: none, lab, histogram, lab_hybrid."
    )
