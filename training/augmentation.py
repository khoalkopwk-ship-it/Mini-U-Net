"""Synchronized image + binary mask data augmentation (TRAIN SPLIT ONLY).

Upgrade V3 improvements (Section 4):
- Supports optional local real background images (`train_bg_dir`) strictly
  separated from evaluation background sources (`eval_bg_dir`)
- Adds **near-garment-color backgrounds** (hard-negative background tones within
  10-32 RGB units of the garment's dominant color + soft lighting/texture) so
  Mini U-Net learns true contour/collar/sleeve boundaries instead of relying on
  high foreground-background color contrast!
- Adds natural indoor/wall/fabric-like multi-scale procedural textures, subtle
  lighting gradients, brightness/contrast shifts, mild Gaussian blur, and noise
- Preserves strictly synchronized geometric transforms (Flip, Rotation, Scale,
  Translation) with `cv2.INTER_NEAREST` for binary masks and anti-aliased
  edge compositing without synthetic halos
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def _generate_random_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Legacy procedural background generator (kept for backwards compatibility)."""
    mode = int(rng.integers(0, 4))
    if mode == 0:
        color = rng.integers(25, 245, size=(1, 1, 3), dtype=np.uint8)
        return np.broadcast_to(color, (h, w, 3)).copy()
    if mode == 1:
        c1 = rng.integers(30, 240, size=(3,)).astype(np.float32)
        c2 = rng.integers(30, 240, size=(3,)).astype(np.float32)
        t = (
            np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            if rng.random() < 0.5
            else np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        )
        grad = c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t
        return np.clip(np.broadcast_to(grad, (h, w, 3)), 0, 255).astype(np.uint8)
    if mode == 2:
        small_h, small_w = max(4, h // 16), max(4, w // 16)
        patch = rng.integers(30, 235, size=(small_h, small_w, 3), dtype=np.uint8)
        return cv2.resize(patch, (w, h), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((h, w, 3), rng.integers(40, 230, size=3), dtype=np.uint8)
    for _ in range(int(rng.integers(3, 8))):
        x1, x2 = sorted(rng.integers(0, w, size=2).tolist())
        y1, y2 = sorted(rng.integers(0, h, size=2).tolist())
        col = tuple(int(v) for v in rng.integers(20, 240, size=3))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
    return cv2.GaussianBlur(canvas, (9, 9), sigmaX=2.5)


def generate_near_color_background(
    garment_rgb: np.ndarray,
    binary_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a challenging background close in color to the garment itself.

    Samples the garment's foreground median RGB color, perturbs it by a small
    controlled offset (10-32 intensity units), and overlays a gentle room-wall
    illumination gradient + subtle plaster/fabric micro-texture.
    """
    h, w = garment_rgb.shape[:2]
    fg = binary_mask > 127
    if int(fg.sum()) >= 32:
        base_col = np.median(garment_rgb[fg], axis=0).astype(np.float32)
    else:
        base_col = np.array([180.0, 180.0, 180.0], dtype=np.float32)

    # Controlled color proximity: close enough to defeat Otsu/HSV, distinct enough to have a real edge
    shift = rng.uniform(-32.0, 32.0, size=(3,)).astype(np.float32)
    if float(np.linalg.norm(shift)) < 12.0:
        shift += np.sign(shift + 1e-3) * 14.0
    c1 = np.clip(base_col + shift, 12.0, 248.0)
    c2 = np.clip(c1 + rng.uniform(-24.0, 24.0, size=(3,)).astype(np.float32), 12.0, 248.0)

    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx / max(1, w)) * np.cos(angle) + (yy / max(1, h)) * np.sin(angle)
    proj = (proj - proj.min()) / max(1e-5, float(proj.max() - proj.min()))
    bg = c1[None, None, :] * (1.0 - proj[:, :, None]) + c2[None, None, :] * proj[:, :, None]

    # Add subtle low-frequency wall/bedsheet shading & fine grain
    low_h, low_w = max(4, h // 12), max(4, w // 12)
    low_noise = rng.normal(0.0, 10.0, size=(low_h, low_w, 3)).astype(np.float32)
    low_up = cv2.resize(low_noise, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0.0, 3.0, size=(h, w, 3)).astype(np.float32)
    bg = np.clip(bg + low_up + fine, 0.0, 255.0).astype(np.uint8)
    return bg


def generate_realistic_indoor_background(
    h: int,
    w: int,
    rng: np.random.Generator,
    real_bg_paths: Optional[List[Path]] = None,
) -> np.ndarray:
    """Sample a real local background photo if available, or synthesize a realistic
    indoor/outdoor-like scene (soft bokeh room, wood planks, tiled wall, drapery).
    """
    if real_bg_paths:
        pick = real_bg_paths[int(rng.integers(0, len(real_bg_paths)))]
        try:
            with Image.open(pick) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            # Random crop & resize for variety
            bh, bw = rgb.shape[:2]
            scale = float(rng.uniform(0.65, 1.0))
            ch, cw = max(32, int(bh * scale)), max(32, int(bw * scale))
            y0 = int(rng.integers(0, max(1, bh - ch + 1)))
            x0 = int(rng.integers(0, max(1, bw - cw + 1)))
            crop = rgb[y0 : y0 + ch, x0 : x0 + cw]
            return cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
        except Exception:
            pass

    style = int(rng.integers(0, 4))
    if style == 0:
        # Warm/cool wood-plank or wardrobe door texture
        base = rng.integers(70, 210, size=(3,)).astype(np.float32)
        canvas = np.broadcast_to(base[None, None, :], (h, w, 3)).copy()
        freq = float(rng.uniform(0.06, 0.22))
        phase = float(rng.uniform(0.0, 6.28))
        axis = np.arange(h if rng.random() < 0.5 else w, dtype=np.float32)
        stripes = np.sin(axis * freq + phase) * rng.uniform(8.0, 22.0)
        if stripes.size == h:
            canvas += stripes[:, None, None]
        else:
            canvas += stripes[None, :, None]
        grain = rng.normal(0.0, 5.0, size=(h, w, 1)).astype(np.float32)
        return np.clip(canvas + grain, 0, 255).astype(np.uint8)
    if style == 1:
        # Soft bokeh room / furniture silhouettes
        canvas = np.full((h, w, 3), rng.integers(50, 225, size=3), dtype=np.uint8)
        for _ in range(int(rng.integers(4, 10))):
            col = tuple(int(v) for v in rng.integers(25, 240, size=3))
            if rng.random() < 0.5:
                x1, x2 = sorted(rng.integers(0, w, size=2).tolist())
                y1, y2 = sorted(rng.integers(0, h, size=2).tolist())
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
            else:
                cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
                rad = int(rng.integers(max(8, w // 16), max(16, w // 3)))
                cv2.circle(canvas, (cx, cy), rad, col, -1)
        blur_k = int(rng.choice([7, 11, 15, 21]))
        return cv2.GaussianBlur(canvas, (blur_k, blur_k), sigmaX=blur_k * 0.28)
    if style == 2:
        # Subtle shadow-cast studio/bedroom wall (light gray / beige / pastel)
        wall_tone = rng.integers(150, 240, size=(3,)).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = float(rng.uniform(0.15, 0.85)) * w, float(rng.uniform(0.15, 0.85)) * h
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, float(np.hypot(h, w)))
        vignette = 1.0 - float(rng.uniform(0.15, 0.45)) * dist
        bg = wall_tone[None, None, :] * vignette[:, :, None]
        return np.clip(bg + rng.normal(0.0, 3.0, size=(h, w, 3)), 0, 255).astype(np.uint8)
    # Multi-scale textured fabric / stone / outdoor blur
    s1 = cv2.resize(rng.integers(30, 230, size=(max(4, h // 24), max(4, w // 24), 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    s2 = cv2.resize(rng.integers(30, 230, size=(max(8, h // 8), max(8, w // 8), 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(0.65 * s1 + 0.35 * s2, 0, 255).astype(np.uint8)


class GarmentTrainAugmentor:
    """Applies synchronized geometric + photometric + near-color/realistic background augmentations.

    Modes:
        - `v3_near_color` (default): balances studio white (25%), near-garment-color
          hard negatives (35%), and realistic indoor/real-photo backgrounds (40%),
          plus lighting/contrast/slight blur/noise variations.
        - `legacy`: original V3 baseline augmentation (55% basic synthetic bg).
    """

    def __init__(
        self,
        hflip_prob: float = 0.5,
        geom_prob: float = 0.75,
        max_rotate_deg: float = 12.0,
        scale_range: Tuple[float, float] = (0.85, 1.12),
        translate_frac: float = 0.08,
        bg_replace_prob: float = 0.75,
        near_color_bg_ratio: float = 0.46,
        photo_prob: float = 0.75,
        blur_prob: float = 0.25,
        noise_prob: float = 0.35,
        aug_mode: str = "v3_near_color",
        train_bg_dir: Optional[Path] = None,
        seed: int = 42,
    ) -> None:
        self.hflip_prob = hflip_prob
        self.geom_prob = geom_prob
        self.max_rotate_deg = max_rotate_deg
        self.scale_range = scale_range
        self.translate_frac = translate_frac
        self.bg_replace_prob = bg_replace_prob if aug_mode == "v3_near_color" else 0.55
        self.near_color_bg_ratio = near_color_bg_ratio
        self.photo_prob = photo_prob
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.aug_mode = aug_mode
        self.rng = np.random.default_rng(seed)

        self.real_bg_paths: List[Path] = []
        if train_bg_dir is not None and Path(train_bg_dir).exists():
            self.real_bg_paths = sorted(
                p for p in Path(train_bg_dir).iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )

    def __call__(
        self, image_rgb: np.ndarray, binary_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Augment an RGB uint8 image and binary uint8 {0, 255} mask in lockstep."""
        img = image_rgb.copy()
        mask = ((binary_mask > 127).astype(np.uint8)) * 255
        h, w = img.shape[:2]

        # 1. Background Replacement BEFORE geometric warp
        if self.rng.random() < self.bg_replace_prob:
            if self.aug_mode == "legacy":
                bg = _generate_random_background(h, w, self.rng)
            else:
                if self.rng.random() < self.near_color_bg_ratio:
                    bg = generate_near_color_background(img, mask, self.rng)
                else:
                    bg = generate_realistic_indoor_background(
                        h, w, self.rng, real_bg_paths=self.real_bg_paths
                    )

            # Erode 1px so original white studio anti-aliased rim does not bleed as a
            # bright halo onto dark/colored synthetic backgrounds; keep mask unchanged!
            fg_bin = (mask > 127).astype(np.uint8)
            core = cv2.erode(fg_bin, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(np.float32)
            alpha = cv2.GaussianBlur(core, (3, 3), sigmaX=0.6)[:, :, None]
            img = np.clip(
                img.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha),
                0.0,
                255.0,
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

            img = cv2.warpAffine(
                img,
                M,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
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

        # 4. Brightness, Contrast & Subtle Directional Lighting Shift (image only)
        if self.rng.random() < self.photo_prob:
            contrast = float(self.rng.uniform(0.80, 1.20))
            brightness = float(self.rng.uniform(-24.0, 24.0))
            img_f = img.astype(np.float32) * contrast + brightness
            if self.aug_mode == "v3_near_color" and self.rng.random() < 0.45:
                # Subtle directional lighting gradient across whole frame (garment + bg)
                grad = np.linspace(
                    float(self.rng.uniform(0.86, 1.0)),
                    float(self.rng.uniform(1.0, 1.14)),
                    w,
                    dtype=np.float32,
                )[None, :, None]
                if self.rng.random() < 0.5:
                    grad = grad[:, ::-1, :]
                img_f = img_f * grad
            img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)

        # 5. Mild Optical Defocus / Motion Blur (image only, v3 mode)
        if self.aug_mode == "v3_near_color" and self.rng.random() < self.blur_prob:
            sigma_b = float(self.rng.uniform(0.4, 1.0))
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=sigma_b)

        # 6. Additive Gaussian Sensor Noise (image only)
        if self.rng.random() < self.noise_prob:
            sigma = float(self.rng.uniform(3.0, 12.0))
            noise = self.rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

        return img, mask
