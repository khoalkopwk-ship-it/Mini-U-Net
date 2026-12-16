"""Synchronized image + binary mask data augmentation (TRAIN SPLIT ONLY).

Implements every geometric & photometric augmentation specified in Section 6:
- Horizontal Flip (synced)
- Small Rotation (synced, INTER_NEAREST for mask)
- Scaling (synced, INTER_NEAREST for mask)
- Translation (synced, INTER_NEAREST for mask)
- Brightness Adjustment (image only)
- Contrast Adjustment (image only)
- Gaussian Noise (image only)
- Synthetic Background Replacement using the ground-truth mask so Mini U-Net
  learns garment shape & contour semantics rather than overfitting to white
  e-commerce studio backgrounds!
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _generate_random_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Create a realistic synthetic background (solid, gradient, textured, or noisy)."""
    mode = int(rng.integers(0, 4))
    if mode == 0:
        # Solid random color (studio grays, warm wood, pastel walls, dark rooms)
        color = rng.integers(25, 245, size=(1, 1, 3), dtype=np.uint8)
        return np.broadcast_to(color, (h, w, 3)).copy()
    if mode == 1:
        # Smooth linear illumination gradient
        c1 = rng.integers(30, 240, size=(3,)).astype(np.float32)
        c2 = rng.integers(30, 240, size=(3,)).astype(np.float32)
        if rng.random() < 0.5:
            t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        else:
            t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        grad = c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t
        return np.clip(np.broadcast_to(grad, (h, w, 3)), 0, 255).astype(np.uint8)
    if mode == 2:
        # Low-frequency cloudy / fabric / indoor bokeh texture
        small_h, small_w = max(4, h // 16), max(4, w // 16)
        patch = rng.integers(30, 235, size=(small_h, small_w, 3), dtype=np.uint8)
        return cv2.resize(patch, (w, h), interpolation=cv2.INTER_CUBIC)
    # Cluttered block pattern simulating real room backgrounds / furniture
    canvas = np.full((h, w, 3), rng.integers(40, 230, size=3), dtype=np.uint8)
    for _ in range(int(rng.integers(3, 8))):
        x1, x2 = sorted(rng.integers(0, w, size=2).tolist())
        y1, y2 = sorted(rng.integers(0, h, size=2).tolist())
        col = tuple(int(v) for v in rng.integers(20, 240, size=3))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
    return cv2.GaussianBlur(canvas, (9, 9), sigmaX=2.5)


class GarmentTrainAugmentor:
    """Applies synchronized geometric + photometric + background augmentations."""

    def __init__(
        self,
        hflip_prob: float = 0.5,
        geom_prob: float = 0.75,
        max_rotate_deg: float = 12.0,
        scale_range: Tuple[float, float] = (0.85, 1.12),
        translate_frac: float = 0.08,
        bg_replace_prob: float = 0.55,
        photo_prob: float = 0.70,
        noise_prob: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.hflip_prob = hflip_prob
        self.geom_prob = geom_prob
        self.max_rotate_deg = max_rotate_deg
        self.scale_range = scale_range
        self.translate_frac = translate_frac
        self.bg_replace_prob = bg_replace_prob
        self.photo_prob = photo_prob
        self.noise_prob = noise_prob
        self.rng = np.random.default_rng(seed)

    def __call__(
        self, image_rgb: np.ndarray, binary_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Augment an RGB uint8 image and binary uint8 {0, 255} mask in lockstep."""
        img = image_rgb.copy()
        mask = ((binary_mask > 127).astype(np.uint8)) * 255
        h, w = img.shape[:2]

        # 1. Background replacement BEFORE geometric warp so borders look natural
        if self.rng.random() < self.bg_replace_prob:
            bg = _generate_random_background(h, w, self.rng)
            # Soft 1px alpha ramp around GT edge so replacement has no jagged halo
            fg_f = (mask > 127).astype(np.float32)
            fg_soft = cv2.GaussianBlur(fg_f, (3, 3), sigmaX=0.6)[:, :, None]
            img = np.clip(
                img.astype(np.float32) * fg_soft + bg.astype(np.float32) * (1.0 - fg_soft),
                0,
                255,
            ).astype(np.uint8)

        # 2. Horizontal Flip (synchronized)
        if self.rng.random() < self.hflip_prob:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)

        # 3. Synchronized Rotation + Scaling + Translation
        if self.rng.random() < self.geom_prob:
            angle = float(self.rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
            scale = float(self.rng.uniform(self.scale_range[0], self.scale_range[1]))
            tx = float(self.rng.uniform(-self.translate_frac, self.translate_frac)) * w
            ty = float(self.rng.uniform(-self.translate_frac, self.translate_frac)) * h

            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty

            # Estimate edge border value for natural fill
            border_val = tuple(int(v) for v in np.median(img[0, :, :], axis=0))
            img = cv2.warpAffine(
                img,
                M,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_val,
            )
            # STRICTLY NEAREST-NEIGHBOR for binary mask!
            mask = cv2.warpAffine(
                mask,
                M,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            mask = ((mask > 127).astype(np.uint8)) * 255

        # 4. Brightness & Contrast Adjustment (image only)
        if self.rng.random() < self.photo_prob:
            contrast = float(self.rng.uniform(0.82, 1.18))
            brightness = float(self.rng.uniform(-22.0, 22.0))
            img = np.clip(
                img.astype(np.float32) * contrast + brightness, 0.0, 255.0
            ).astype(np.uint8)

        # 5. Additive Gaussian Noise (image only)
        if self.rng.random() < self.noise_prob:
            sigma = float(self.rng.uniform(3.0, 12.0))
            noise = self.rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

        return img, mask
