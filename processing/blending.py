"""Alpha blending, Gaussian boundary feathering, optional Poisson blending, and post-processing.

Key Visual Quality Guarantees (Section 10):
- Interior of the garment stays 100% opaque (alpha = 1.0) so the user's original
  shirt never ghosts or bleeds through the new garment.
- Boundary transition uses narrow Gaussian feathering for smooth anti-aliased seams.
- Occlusion mask cleanly restores face, hair, neck, and crossing forearms/hands
  in front of the garment.
- Subtle DIP contact shadow along the garment perimeter adds depth cues.
- Optional OpenCV Poisson Blending (`cv2.seamlessClone`) with safe boundary guards.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _refine_effective_alpha(
    warped_alpha: np.ndarray,
    warped_mask: np.ndarray,
    occlusion_mask: Optional[np.ndarray],
    feather_radius: int = 5,
) -> np.ndarray:
    """Compute final compositing alpha with strictly opaque interior & soft border."""
    binary = (warped_mask > 127).astype(np.float32)
    alpha = np.clip(warped_alpha.astype(np.float32), 0.0, 1.0)

    # Lock interior core strictly at 1.0 so old clothing NEVER shows through
    if feather_radius > 1 and binary.max() > 0:
        k = max(3, int(feather_radius) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        core = cv2.erode((binary * 255).astype(np.uint8), kernel, iterations=1).astype(np.float32) / 255.0
        blurred = cv2.GaussianBlur(alpha, (k, k), sigmaX=max(0.8, feather_radius * 0.45))
        alpha = np.maximum(blurred * binary, core)
    else:
        alpha = np.maximum(alpha, binary)

    if occlusion_mask is not None:
        alpha = alpha * (1.0 - np.clip(occlusion_mask.astype(np.float32), 0.0, 1.0))

    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _apply_subtle_contact_shadow(
    person_rgb: np.ndarray,
    effective_alpha: np.ndarray,
    shadow_strength: float = 0.14,
) -> np.ndarray:
    """Cast a soft, narrow ambient-occlusion shadow directly beneath the garment rim."""
    if shadow_strength <= 0.0 or effective_alpha.max() < 0.1:
        return person_rgb.copy()

    h, w = effective_alpha.shape[:2]
    # Shift mask slightly downward (3 px) to simulate overhead ambient lighting shadow
    shift_m = np.float32([[1, 0, 0], [0, 1, 3]])
    shifted = cv2.warpAffine(effective_alpha, shift_m, (w, h), borderValue=0.0)
    blurred = cv2.GaussianBlur(shifted, (15, 15), sigmaX=4.0)
    rim_shadow = np.clip(blurred - effective_alpha, 0.0, 1.0)

    factor = 1.0 - shadow_strength * rim_shadow[:, :, None]
    return np.clip(person_rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _preserve_garment_edges(
    garment_rgb: np.ndarray,
    effective_alpha: np.ndarray,
    amount: float = 0.25,
) -> np.ndarray:
    """Apply gentle unsharp masking inside the garment to keep prints/logos crisp
    after bilinear geometric warping."""
    if amount <= 0.0:
        return garment_rgb.copy()
    blurred = cv2.GaussianBlur(garment_rgb, (3, 3), sigmaX=0.8)
    sharpened = cv2.addWeighted(garment_rgb, 1.0 + amount, blurred, -amount, 0)
    fg = (effective_alpha > 0.5)[:, :, None]
    return np.where(fg, sharpened, garment_rgb)


def alpha_blend(
    person_rgb: np.ndarray,
    warped_garment_rgb: np.ndarray,
    warped_mask: np.ndarray,
    warped_alpha: np.ndarray,
    occlusion_mask: Optional[np.ndarray] = None,
    feather_radius: int = 5,
    add_contact_shadow: bool = True,
    sharpen_amount: float = 0.22,
) -> np.ndarray:
    """Composite warped garment onto person via opaque-core feathered Alpha Blending."""
    eff_alpha = _refine_effective_alpha(
        warped_alpha, warped_mask, occlusion_mask, feather_radius=feather_radius
    )
    base_person = (
        _apply_subtle_contact_shadow(person_rgb, eff_alpha)
        if add_contact_shadow
        else person_rgb
    )
    crisp_garment = _preserve_garment_edges(
        warped_garment_rgb, eff_alpha, amount=sharpen_amount
    )

    a3 = eff_alpha[:, :, None]
    blended = crisp_garment.astype(np.float32) * a3 + base_person.astype(np.float32) * (1.0 - a3)
    return np.clip(blended, 0, 255).astype(np.uint8)


def poisson_blend(
    person_rgb: np.ndarray,
    warped_garment_rgb: np.ndarray,
    warped_mask: np.ndarray,
    warped_alpha: np.ndarray,
    occlusion_mask: Optional[np.ndarray] = None,
    mode: str = "normal",
    feather_radius: int = 5,
) -> np.ndarray:
    """Optional Poisson gradient-domain blending (`cv2.seamlessClone`) with safe guards.

    Note: Poisson cloning modifies interior colors to match destination boundary
    gradients, which can occasionally shift strong garment hues. We protect the
    occlusion regions (face/neck/arms) afterwards and gracefully fall back to
    alpha blending if the mask touches image borders or is too small.
    """
    eff_alpha = _refine_effective_alpha(
        warped_alpha, warped_mask, occlusion_mask, feather_radius=feather_radius
    )
    clone_mask = ((eff_alpha > 0.35).astype(np.uint8)) * 255

    # Keep a 2px safety margin from image edges required by cv2.seamlessClone
    h, w = clone_mask.shape[:2]
    clone_mask[:2, :] = 0
    clone_mask[-2:, :] = 0
    clone_mask[:, :2] = 0
    clone_mask[:, -2:] = 0

    ys, xs = np.where(clone_mask > 127)
    if xs.size < 64:
        return alpha_blend(
            person_rgb, warped_garment_rgb, warped_mask, warped_alpha, occlusion_mask, feather_radius
        )

    cx = int(round((xs.min() + xs.max()) * 0.5))
    cy = int(round((ys.min() + ys.max()) * 0.5))
    cx = int(np.clip(cx, 2, w - 3))
    cy = int(np.clip(cy, 2, h - 3))

    flag = cv2.MIXED_CLONE if mode == "mixed" else cv2.NORMAL_CLONE
    try:
        src_bgr = cv2.cvtColor(warped_garment_rgb, cv2.COLOR_RGB2BGR)
        dst_bgr = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2BGR)
        cloned_bgr = cv2.seamlessClone(src_bgr, dst_bgr, clone_mask, (cx, cy), flag)
        cloned_rgb = cv2.cvtColor(cloned_bgr, cv2.COLOR_BGR2RGB)
    except cv2.error:
        return alpha_blend(
            person_rgb, warped_garment_rgb, warped_mask, warped_alpha, occlusion_mask, feather_radius
        )

    # Blend 55% Poisson + 45% crisp alpha inside garment to avoid excessive color drift
    alpha_res = alpha_blend(
        person_rgb, warped_garment_rgb, warped_mask, warped_alpha, occlusion_mask, feather_radius
    )
    a3 = eff_alpha[:, :, None]
    mixed = (
        (0.55 * cloned_rgb.astype(np.float32) + 0.45 * alpha_res.astype(np.float32)) * a3
        + person_rgb.astype(np.float32) * (1.0 - a3)
    )
    return np.clip(mixed, 0, 255).astype(np.uint8)


def blend_garment_onto_person(
    person_rgb: np.ndarray,
    warped_garment_rgb: np.ndarray,
    warped_mask: np.ndarray,
    warped_alpha: np.ndarray,
    occlusion_mask: Optional[np.ndarray] = None,
    method: str = "alpha",
    feather_radius: int = 5,
) -> np.ndarray:
    """Unified blending entry point (`alpha`, `poisson_normal`, `poisson_mixed`)."""
    m = method.lower().strip()
    if m == "alpha":
        return alpha_blend(
            person_rgb,
            warped_garment_rgb,
            warped_mask,
            warped_alpha,
            occlusion_mask=occlusion_mask,
            feather_radius=feather_radius,
        )
    if m == "poisson_normal":
        return poisson_blend(
            person_rgb,
            warped_garment_rgb,
            warped_mask,
            warped_alpha,
            occlusion_mask=occlusion_mask,
            mode="normal",
            feather_radius=feather_radius,
        )
    if m == "poisson_mixed":
        return poisson_blend(
            person_rgb,
            warped_garment_rgb,
            warped_mask,
            warped_alpha,
            occlusion_mask=occlusion_mask,
            mode="mixed",
            feather_radius=feather_radius,
        )
    raise ValueError(
        f"Unknown blending method '{method}'. Choose from: alpha, poisson_normal, poisson_mixed."
    )


def make_before_after_comparison(
    before_rgb: np.ndarray, after_rgb: np.ndarray
) -> np.ndarray:
    """Create a labeled side-by-side Before | After comparison image."""
    h = max(before_rgb.shape[0], after_rgb.shape[0])
    b = before_rgb if before_rgb.shape[0] == h else cv2.resize(before_rgb, (int(before_rgb.shape[1] * h / before_rgb.shape[0]), h))
    a = after_rgb if after_rgb.shape[0] == h else cv2.resize(after_rgb, (int(after_rgb.shape[1] * h / after_rgb.shape[0]), h))

    divider = np.full((h, 4, 3), 240, dtype=np.uint8)
    combined = np.hstack([b, divider, a])

    cv2.putText(combined, "Before", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(combined, "Before", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    x_after = b.shape[1] + 18
    cv2.putText(combined, "After (Try-On V3)", (x_after, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(combined, "After (Try-On V3)", (x_after, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (100, 255, 160), 2, cv2.LINE_AA)
    return combined
