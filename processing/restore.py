"""Exposed old-garment region tracking and restoration (Stage 4).

Explicitly builds and exposes 4 semantic masks on the person canvas:
1. `m_old_to_replace`: old clothing region that should be replaced for the chosen
   `garment_type` (`top|dress` for tops; `top|dress` + above-hem `pants|skirt|belt`
   for dresses so lower pants below a shorter dress are not blindly erased).
2. `m_new_coverage`: confident opaque coverage of the warped new garment
   (`warped_mask > 127` AND `alpha_no_occ >= 0.85`).
3. `m_protect`: protected identity & foreground regions (face, hair, hands,
   crossing forearms, glasses/hat/jewelry).
4. `m_restore`:
       M_restore = M_old_to_replace AND (NOT M_new_coverage) AND (NOT M_protect)
   with ROI-constrained boundary expansion along soft-alpha seams so old-shirt
   colors do not bleed through feathered edges.

Also measures `m_occlusion_leaked = M_old_to_replace AND M_new_coverage AND (occ > 0.2)`
separately so inpainting is NEVER used to hide an occlusion layer-order error.

Restoration engines (both zero-PyTorch):
- `opencv`: Context-aware OpenCV Telea inpainting on a clean ROI crop where ALL
  `M_old_to_replace` pixels are excluded from inpaint boundary sampling so old
  shirt colors (e.g. pink collar / black sleeves) NEVER bleed into restored skin.
- `lama_onnx`: Optional Apache-2.0 LaMa FP32 ONNX (`checkpoints/inpainting/lama_fp32.onnx`)
  on a padded 512x512 context crop, composited strictly inside `M_restore`.
- `auto`: Uses fast `opencv` for narrow/small gaps (`max_gap_radius_px <= 14` or
  `restore_px < 4500`), and `lama_onnx` (if available) for larger exposed regions
  such as long-sleeve -> short-sleeve arm reconstruction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config import CHECKPOINT_DIR
from processing.human_parsing import HumanParsingResult
from processing.landmark_matching import MatchedLandmarks
from processing.occlusion import OcclusionMasks
from processing.pose_detection import PoseResult

LAMA_ONNX_PATH: Path = CHECKPOINT_DIR / "inpainting" / "lama_fp32.onnx"


@dataclass
class RestoreRegions:
    """Explicit 4-region decomposition + separate occlusion-leakage diagnostic."""

    m_old_to_replace: np.ndarray  # uint8 {0, 255}
    m_new_coverage: np.ndarray    # uint8 {0, 255}
    m_protect: np.ndarray         # uint8 {0, 255}
    m_restore: np.ndarray         # uint8 {0, 255}
    m_editable_roi: np.ndarray    # uint8 {0, 255}
    m_occlusion_leaked: np.ndarray  # uint8 {0, 255}
    restore_px: int
    occlusion_leaked_px: int
    max_gap_radius_px: float


@dataclass
class RestoreResult:
    """Output of exposed old-garment restoration."""

    restored_person_rgb: np.ndarray
    regions: RestoreRegions
    method_used: str  # none | opencv | lama_onnx | skipped_empty
    elapsed_ms: float
    note: str = ""


def compute_restore_regions(
    person_shape: Tuple[int, int],
    warped_mask: np.ndarray,
    warped_alpha_no_occ: np.ndarray,
    occlusion_masks: Optional[OcclusionMasks],
    parsing: Optional[HumanParsingResult],
    matched: Optional[MatchedLandmarks] = None,
    garment_type: str = "short_sleeve",
) -> RestoreRegions:
    """Compute M_old_to_replace, M_new_coverage, M_protect, M_restore, and M_occlusion_leaked."""
    h, w = person_shape
    zeros = np.zeros((h, w), dtype=np.uint8)

    # 1. Confident new-garment coverage (strictly opaque core/interior, not thin soft rim)
    new_cov_bool = (warped_mask > 127) & (warped_alpha_no_occ >= 0.85)
    m_new_coverage = (new_cov_bool.astype(np.uint8)) * 255

    # 2. Protected foreground & identity mask
    prot_bool = np.zeros((h, w), dtype=bool)
    if occlusion_masks is not None:
        prot_bool |= occlusion_masks.combined_mask > 0.25
    if parsing is not None and parsing.available:
        prot_bool |= parsing.get_mask("face", "hair", "hands", "glasses", "hat", "jewelry") > 127
    m_protect = (prot_bool.astype(np.uint8)) * 255

    # 3. Old garment region to replace (requires semantic human parsing)
    if parsing is None or not parsing.available:
        return RestoreRegions(
            m_old_to_replace=zeros.copy(),
            m_new_coverage=m_new_coverage,
            m_protect=m_protect,
            m_restore=zeros.copy(),
            m_editable_roi=(warped_mask > 127).astype(np.uint8) * 255,
            m_occlusion_leaked=zeros.copy(),
            restore_px=0,
            occlusion_leaked_px=0,
            max_gap_radius_px=0.0,
        )

    gt = (garment_type or "short_sleeve").lower().strip()
    if gt in ("dress", "short_dress", "long_dress"):
        # Always replace old upper top/dress; only replace pants/skirt/belt above dress hem
        # (pants behind the dress are directly covered by M_new_coverage; lower pants below
        # a shorter dress hem stay natural instead of being erased into empty space).
        old_upper = parsing.get_mask("top", "dress") > 127
        old_lower = parsing.get_mask("pants", "skirt", "belt") > 127
        if matched is not None and "hem_center" in matched.body_dict:
            hem_y = int(np.clip(matched.body_dict["hem_center"][1] + 6, 0, h))
        else:
            ys_cov = np.where(new_cov_bool)[0]
            hem_y = int(ys_cov.max()) + 6 if ys_cov.size > 0 else h
        above_hem = np.zeros((h, w), dtype=bool)
        above_hem[:hem_y, :] = True
        old_bool = old_upper | (old_lower & above_hem)
    elif gt in ("pants", "shorts", "skirt"):
        old_bool = parsing.get_mask("pants", "skirt", "belt") > 127
        if matched is not None:
            waist_names = ("waist_outer_left", "waist_left")
            hem_names = ("hem_outer_left", "hem_left", "hem_center")
            waist_points = [matched.body_dict[name][1] for name in waist_names if name in matched.body_dict]
            hem_points = [matched.body_dict[name][1] for name in hem_names if name in matched.body_dict]
            if waist_points and hem_points:
                region = np.zeros((h, w), dtype=bool)
                top_y = int(np.clip(min(waist_points) - 8, 0, h))
                bottom_y = int(np.clip(max(hem_points) + 8, top_y, h))
                region[top_y:bottom_y, :] = True
                old_bool &= region
    else:
        old_bool = parsing.get_mask("top", "dress") > 127

    m_old_to_replace = (old_bool.astype(np.uint8)) * 255

    # Measure occlusion-leaked old garment pixels SEPARATELY
    occ_bool = (
        (occlusion_masks.combined_mask > 0.2)
        if occlusion_masks is not None
        else np.zeros((h, w), dtype=bool)
    )
    occ_leaked_bool = old_bool & new_cov_bool & occ_bool
    m_occlusion_leaked = (occ_leaked_bool.astype(np.uint8)) * 255

    # Editable ROI: old garment (+ 5px seam ring) minus protected identity/foreground
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    old_dil5 = cv2.dilate(m_old_to_replace, k5, iterations=1) > 127
    roi_bool = old_dil5 & (~prot_bool)
    m_editable_roi = (roi_bool.astype(np.uint8)) * 255

    # Core formula: M_restore = M_old_to_replace AND NOT M_new_coverage AND NOT M_protect
    raw_restore = old_bool & (~new_cov_bool) & (~prot_bool)

    if not np.any(raw_restore):
        return RestoreRegions(
            m_old_to_replace=m_old_to_replace,
            m_new_coverage=m_new_coverage,
            m_protect=m_protect,
            m_restore=zeros.copy(),
            m_editable_roi=m_editable_roi,
            m_occlusion_leaked=m_occlusion_leaked,
            restore_px=0,
            occlusion_leaked_px=int(occ_leaked_bool.sum()),
            max_gap_radius_px=0.0,
        )

    # Dilate slightly (3px) strictly inside editable ROI so soft-alpha seam halos
    # and 1-2px parser boundary fringes of the old shirt are cleanly eliminated
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    restore_u8 = cv2.dilate((raw_restore.astype(np.uint8)) * 255, k_dil, iterations=1)
    restore_u8 = cv2.bitwise_and(restore_u8, m_editable_roi)

    # Measure maximum gap half-width via distance transform (to distinguish thin slivers vs large sleeves)
    dist = cv2.distanceTransform((raw_restore.astype(np.uint8)), cv2.DIST_L2, 5)
    max_radius = float(dist.max()) if dist.size > 0 else 0.0

    return RestoreRegions(
        m_old_to_replace=m_old_to_replace,
        m_new_coverage=m_new_coverage,
        m_protect=m_protect,
        m_restore=restore_u8,
        m_editable_roi=m_editable_roi,
        m_occlusion_leaked=m_occlusion_leaked,
        restore_px=int((restore_u8 > 127).sum()),
        occlusion_leaked_px=int(occ_leaked_bool.sum()),
        max_gap_radius_px=round(max_radius, 2),
    )


def _compute_context_crop(
    mask_u8: np.ndarray, img_h: int, img_w: int, pad_ratio: float = 0.45, min_pad: int = 48
) -> Tuple[int, int, int, int]:
    """Compute square-ish context crop (x0, y0, x1, y1) around `mask_u8`."""
    ys, xs = np.where(mask_u8 > 127)
    if xs.size == 0:
        return 0, 0, img_w, img_h
    bx0, bx1 = int(xs.min()), int(xs.max())
    by0, by1 = int(ys.min()), int(ys.max())
    bw = max(16, bx1 - bx0 + 1)
    bh = max(16, by1 - by0 + 1)
    pad_x = max(min_pad, int(round(bw * pad_ratio)))
    pad_y = max(min_pad, int(round(bh * pad_ratio)))
    x0 = max(0, bx0 - pad_x)
    y0 = max(0, by0 - pad_y)
    x1 = min(img_w, bx1 + pad_x + 1)
    y1 = min(img_h, by1 + pad_y + 1)
    return x0, y0, x1, y1


def _build_inpaint_hole_mask(
    regions: RestoreRegions,
    parsing: Optional[HumanParsingResult] = None,
) -> np.ndarray:
    """Build clean hole mask excluding ALL old-garment pixels from being sampled as inpaint source.

    Uses crisp binary identity masks (`face|hair|hands`) instead of feathered occlusion
    rims so 2-3px old-collar border pixels cannot survive outside the hole and bleed
    old shirt color back into restored neck skin.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    old_clean = cv2.dilate(regions.m_old_to_replace, k, iterations=1)
    hole = cv2.bitwise_or(regions.m_restore, old_clean)
    if parsing is not None and parsing.available:
        crisp_protect = parsing.get_mask("face", "hair", "hands", "glasses", "hat", "jewelry")
        # Keep bare neck skin OUTSIDE the old garment intact as clean skin source!
        neck_skin = cv2.bitwise_and(
            parsing.get_mask("torso"),
            cv2.bitwise_not(cv2.dilate(regions.m_old_to_replace, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))),
        )
        crisp_protect = cv2.bitwise_or(crisp_protect, neck_skin)
        hole = cv2.bitwise_and(hole, cv2.bitwise_not(crisp_protect))
    else:
        hole = cv2.bitwise_and(hole, cv2.bitwise_not(regions.m_protect))
    return hole


def _sample_person_skin_lab(
    person_rgb: np.ndarray,
    parsing: Optional[HumanParsingResult],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Estimate person's true body skin tone (mean, std in CIELAB) from neck/arms/hands/face."""
    if parsing is None or not parsing.available:
        return None
    lab = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Prefer body skin (`torso` neck + `arms` + `hands`) over face (makeup/lips/eyes)
    for classes in (("torso", "arms", "hands"), ("hands", "face"), ("face",)):
        m = parsing.get_mask(*classes) > 127
        if int(m.sum()) >= 120:
            vals = lab[m]
            med = np.median(vals, axis=0)
            std = np.std(vals, axis=0)
            return med.astype(np.float32), np.clip(std, 2.0, 14.0).astype(np.float32)
    return None


def _synthesize_arm_skin_in_restore(
    person_rgb: np.ndarray,
    inpainted_rgb: np.ndarray,
    regions: RestoreRegions,
    pose: Optional[PoseResult],
    parsing: Optional[HumanParsingResult],
) -> Tuple[np.ndarray, int]:
    """Reconstruct anatomically guided bare forearm/arm skin when long sleeves are exposed.

    Prevents pure background inpainting (OpenCV/LaMa) from erasing covered arms into
    floating hands on long-sleeve -> short-sleeve try-on. Synthesizes a smooth,
    cylindrically shaded arm skin estimate strictly inside `m_restore & arm_capsule`,
    clearly flagged as estimated anatomy.
    """
    if pose is None or parsing is None or not parsing.available:
        return inpainted_rgb, 0

    skin_stats = _sample_person_skin_lab(person_rgb, parsing)
    if skin_stats is None:
        return inpainted_rgb, 0
    skin_med_lab, skin_std_lab = skin_stats

    h, w = person_rgb.shape[:2]
    torso = pose.get_image_ordered_torso()
    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    sh_w = max(24.0, float(np.linalg.norm(s_r - s_l)))

    # Build tapered anatomical limb capsule along shoulder -> elbow -> wrist
    arm_mask = np.zeros((h, w), dtype=np.uint8)
    dist_map = np.zeros((h, w), dtype=np.float32)

    for side in ("left", "right"):
        sk = f"{side}_shoulder"
        ek = f"{side}_elbow"
        wk = f"{side}_wrist"
        if pose.visibility.get(ek, 0.0) < 0.35 or pose.visibility.get(wk, 0.0) < 0.35:
            continue
        p_sh = np.array(pose.landmarks[sk], dtype=np.float32)
        p_el = np.array(pose.landmarks[ek], dtype=np.float32)
        p_wr = np.array(pose.landmarks[wk], dtype=np.float32)

        r_sh = max(10.0, sh_w * 0.155)
        r_el = max(9.0, sh_w * 0.135)
        r_wr = max(7.0, sh_w * 0.095)

        for p0, p1, r0, r1 in ((p_sh, p_el, r_sh, r_el), (p_el, p_wr, r_el, r_wr)):
            seg_len = float(np.linalg.norm(p1 - p0))
            steps = max(8, int(round(seg_len / 4.0)))
            for i in range(steps + 1):
                t = i / float(steps)
                pt = p0 * (1.0 - t) + p1 * t
                rad = int(round(r0 * (1.0 - t) + r1 * t))
                cv2.circle(
                    arm_mask,
                    (int(round(pt[0])), int(round(pt[1]))),
                    max(4, rad),
                    255,
                    -1,
                    lineType=cv2.LINE_AA,
                )

    # Restrict strictly to where old clothing ACTUALLY covered the arm AND needs restoring!
    arm_zone = cv2.bitwise_and(arm_mask, regions.m_restore)
    arm_zone = cv2.bitwise_and(arm_zone, regions.m_old_to_replace)
    arm_px = int((arm_zone > 127).sum())
    if arm_px < 400:
        return inpainted_rgb, 0

    # Cylindrical shading from distance transform inside arm silhouette
    dt = cv2.distanceTransform((arm_zone > 127).astype(np.uint8), cv2.DIST_L2, 5)
    dt_norm = dt / max(1.0, float(np.percentile(dt[arm_zone > 127], 95)))
    dt_norm = np.clip(dt_norm, 0.0, 1.0)
    # Soft natural cylindrical falloff: center slightly brighter, edges gently shaded
    shade_L = (dt_norm ** 0.45 - 0.72) * min(22.0, float(skin_std_lab[0]) * 1.6 + 8.0)

    syn_lab = np.zeros((h, w, 3), dtype=np.float32)
    syn_lab[:, :, 0] = np.clip(skin_med_lab[0] + shade_L, 0.0, 255.0)
    syn_lab[:, :, 1] = np.clip(skin_med_lab[1], 0.0, 255.0)
    syn_lab[:, :, 2] = np.clip(skin_med_lab[2], 0.0, 255.0)
    syn_rgb = cv2.cvtColor(syn_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    # Smooth feather along arm contour so it blends softly against background & hands
    arm_soft = cv2.GaussianBlur((arm_zone > 127).astype(np.float32), (7, 7), sigmaX=1.8)
    arm_soft = np.where(regions.m_restore > 127, arm_soft, 0.0)[:, :, None]
    out = syn_rgb.astype(np.float32) * arm_soft + inpainted_rgb.astype(np.float32) * (1.0 - arm_soft)
    return np.clip(out, 0, 255).astype(np.uint8), arm_px


def _refine_collar_skin_in_restore(
    person_rgb: np.ndarray,
    restored_rgb: np.ndarray,
    regions: RestoreRegions,
    matched: Optional[MatchedLandmarks],
    parsing: Optional[HumanParsingResult],
) -> np.ndarray:
    """Ensure exposed collar gap between bare neck and lower new neckline fills cleanly with neck skin."""
    if parsing is None or not parsing.available or matched is None:
        return restored_rgb
    torso_skin = parsing.get_mask("torso") > 127
    if int(torso_skin.sum()) < 60:
        return restored_rgb
    if "collar_left_peak" not in matched.body_dict or "collar_right_peak" not in matched.body_dict:
        return restored_rgb

    h, w = person_rgb.shape[:2]
    clp = matched.body_dict["collar_left_peak"]
    crp = matched.body_dict["collar_right_peak"]
    cc = matched.body_dict["collar_center"]

    # Collar opening zone between left/right collar peaks down to collar center + 8px
    neck_zone = np.zeros((h, w), dtype=np.uint8)
    x0 = int(np.clip(min(clp[0], crp[0]) - 6, 0, w - 1))
    x1 = int(np.clip(max(clp[0], crp[0]) + 6, 0, w - 1))
    y0 = int(np.clip(min(clp[1], crp[1]) - 10, 0, h - 1))
    y1 = int(np.clip(cc[1] + 10, 0, h - 1))
    if y1 <= y0 or x1 <= x0:
        return restored_rgb
    neck_zone[y0:y1, x0:x1] = 255

    collar_restore = cv2.bitwise_and(regions.m_restore, neck_zone)
    if int((collar_restore > 127).sum()) < 20:
        return restored_rgb

    # Sample clean neck skin LAB strictly inside torso skin eroded away from old shirt edge
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_neck = cv2.erode(parsing.get_mask("torso"), k_er, iterations=1) > 127
    sample_mask = clean_neck if int(clean_neck.sum()) >= 50 else torso_skin
    lab_p = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    neck_med = np.median(lab_p[sample_mask], axis=0)

    # Blend restored collar gap gently toward clean neck skin color where pink/old hue lingers
    lab_r = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    syn_neck = np.empty_like(lab_r)
    # Match vertical luminance gradient of neck skin cleanly
    syn_neck[:, :, 0] = np.clip(0.55 * lab_r[:, :, 0] + 0.45 * neck_med[0], 0.0, 255.0)
    syn_neck[:, :, 1] = neck_med[1]
    syn_neck[:, :, 2] = neck_med[2]
    syn_rgb = cv2.cvtColor(syn_neck.astype(np.uint8), cv2.COLOR_LAB2RGB)

    soft = cv2.GaussianBlur((collar_restore > 127).astype(np.float32), (5, 5), sigmaX=1.2)
    soft = np.where(regions.m_editable_roi > 127, soft, 0.0)[:, :, None]
    out = syn_rgb.astype(np.float32) * (soft * 0.88) + restored_rgb.astype(np.float32) * (1.0 - soft * 0.88)
    return np.clip(out, 0, 255).astype(np.uint8)


def _composite_restored_strictly(
    person_rgb: np.ndarray,
    inpainted_full: np.ndarray,
    m_restore: np.ndarray,
    m_editable_roi: np.ndarray,
) -> np.ndarray:
    """Paste inpainted pixels strictly inside `m_restore & m_editable_roi` (0 change outside)."""
    valid_mask = cv2.bitwise_and(m_restore, m_editable_roi)
    alpha = (valid_mask > 127).astype(np.float32)
    if alpha.max() <= 0.0:
        return person_rgb.copy()
    # Gentle 1px boundary feather strictly inside editable ROI
    soft = cv2.GaussianBlur(alpha, (3, 3), sigmaX=0.8)
    soft = np.where(m_editable_roi > 127, np.maximum(soft, alpha * 0.95), 0.0)
    a3 = np.clip(soft, 0.0, 1.0)[:, :, None]
    out = inpainted_full.astype(np.float32) * a3 + person_rgb.astype(np.float32) * (1.0 - a3)
    # Hard lock outside editable ROI to exact original uint8 pixels (0.00 MAE)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    outside = m_editable_roi <= 127
    out_u8[outside] = person_rgb[outside]
    return out_u8


class OldGarmentRestorer:
    """Stateful restorer with lazy ONNX session caching for optional LaMa FP32 ONNX."""

    def __init__(self, lama_path: Path = LAMA_ONNX_PATH, intra_op_threads: int = 4) -> None:
        self.lama_path = Path(lama_path)
        self.intra_op_threads = intra_op_threads
        self._lama_session = None

    def lama_available(self) -> bool:
        return self.lama_path.exists() and self.lama_path.is_file()

    def _get_lama_session(self):
        if self._lama_session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = self.intra_op_threads
            self._lama_session = ort.InferenceSession(
                str(self.lama_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        return self._lama_session

    def _run_opencv(
        self,
        person_rgb: np.ndarray,
        regions: RestoreRegions,
        parsing: Optional[HumanParsingResult] = None,
    ) -> np.ndarray:
        """Fast context-aware OpenCV Telea inpainting on cropped ROI."""
        h, w = person_rgb.shape[:2]
        hole_mask = _build_inpaint_hole_mask(regions, parsing=parsing)
        # Crop around the full hole mask (+ context) so Telea runs quickly even on large masks
        x0, y0, x1, y1 = _compute_context_crop(hole_mask, h, w, pad_ratio=0.30, min_pad=40)
        crop_rgb = person_rgb[y0:y1, x0:x1]
        crop_hole = hole_mask[y0:y1, x0:x1]

        # Downscale large Telea crops to <= 384px max dim for fast CPU runtime (~15-35 ms)
        ch, cw = crop_rgb.shape[:2]
        scale = min(1.0, 384.0 / float(max(ch, cw)))
        if scale < 0.99:
            sw, sh = max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))
            small_bgr = cv2.cvtColor(
                cv2.resize(crop_rgb, (sw, sh), interpolation=cv2.INTER_AREA),
                cv2.COLOR_RGB2BGR,
            )
            small_hole = cv2.resize(crop_hole, (sw, sh), interpolation=cv2.INTER_NEAREST)
            inp_small = cv2.inpaint(small_bgr, small_hole, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            inp_crop = cv2.cvtColor(
                cv2.resize(inp_small, (cw, ch), interpolation=cv2.INTER_LINEAR),
                cv2.COLOR_BGR2RGB,
            )
        else:
            crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            inp_bgr = cv2.inpaint(crop_bgr, crop_hole, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            inp_crop = cv2.cvtColor(inp_bgr, cv2.COLOR_BGR2RGB)

        full_inp = person_rgb.copy()
        full_inp[y0:y1, x0:x1] = inp_crop
        return _composite_restored_strictly(
            person_rgb, full_inp, regions.m_restore, regions.m_editable_roi
        )

    def _run_lama_onnx(
        self,
        person_rgb: np.ndarray,
        regions: RestoreRegions,
        parsing: Optional[HumanParsingResult] = None,
    ) -> np.ndarray:
        """Run Apache-2.0 LaMa FP32 ONNX on a padded context crop (512x512)."""
        h, w = person_rgb.shape[:2]
        hole_mask = _build_inpaint_hole_mask(regions, parsing=parsing)
        # Square-ish context crop around the hole so aspect distortion is minimal
        x0, y0, x1, y1 = _compute_context_crop(hole_mask, h, w, pad_ratio=0.35, min_pad=64)
        crop_rgb = person_rgb[y0:y1, x0:x1]
        crop_hole = hole_mask[y0:y1, x0:x1]
        ch, cw = crop_rgb.shape[:2]

        img_512 = cv2.resize(crop_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        mask_512 = cv2.resize(crop_hole, (512, 512), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask_512 > 127).astype(np.float32)

        img_t = np.ascontiguousarray(
            np.transpose(img_512.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        )
        mask_t = np.ascontiguousarray(mask_bin[None, None, :, :])

        sess = self._get_lama_session()
        in_names = [i.name for i in sess.get_inputs()]
        out_name = sess.get_outputs()[0].name
        pred = sess.run([out_name], {in_names[0]: img_t, in_names[1]: mask_t})[0][0]  # (3, 512, 512)
        pred_hwc = np.transpose(pred, (1, 2, 0))
        if float(pred_hwc.max()) <= 1.5:
            pred_hwc = pred_hwc * 255.0
        pred_u8 = np.clip(pred_hwc, 0.0, 255.0).astype(np.uint8)
        inp_crop = cv2.resize(pred_u8, (cw, ch), interpolation=cv2.INTER_LINEAR)

        full_inp = person_rgb.copy()
        full_inp[y0:y1, x0:x1] = inp_crop
        return _composite_restored_strictly(
            person_rgb, full_inp, regions.m_restore, regions.m_editable_roi
        )

    def restore(
        self,
        person_rgb: np.ndarray,
        regions: RestoreRegions,
        method: str = "auto",
        pose: Optional[PoseResult] = None,
        parsing: Optional[HumanParsingResult] = None,
        matched: Optional[MatchedLandmarks] = None,
    ) -> RestoreResult:
        """Restore exposed old-garment pixels according to `method` (`auto|opencv|lama_onnx|none`)."""
        t0 = time.perf_counter()
        m = (method or "auto").lower().strip()
        if m == "none" or regions.restore_px < 16:
            return RestoreResult(
                restored_person_rgb=person_rgb.copy(),
                regions=regions,
                method_used="none" if m == "none" else "skipped_empty",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                note="Không có vùng áo cũ lộ cần khôi phục." if regions.restore_px < 16 else "Tắt khôi phục áo cũ.",
            )

        use_lama = False
        if m == "lama_onnx":
            use_lama = self.lama_available()
        elif m == "auto":
            if (regions.max_gap_radius_px > 14.0 or regions.restore_px >= 4500) and self.lama_available():
                use_lama = True

        used = "opencv"
        note_prefix = ""
        if use_lama:
            try:
                restored = self._run_lama_onnx(person_rgb, regions, parsing=parsing)
                used = "lama_onnx"
                note_prefix = f"LaMa ONNX ({regions.restore_px} px, r_max={regions.max_gap_radius_px:.1f} px)"
            except Exception as exc:
                restored = self._run_opencv(person_rgb, regions, parsing=parsing)
                used = "opencv"
                note_prefix = f"LaMa ONNX lỗi ({exc}) → OpenCV Telea ({regions.restore_px} px)"
        else:
            restored = self._run_opencv(person_rgb, regions, parsing=parsing)
            used = "opencv"
            note_prefix = f"OpenCV Telea ({regions.restore_px} px, r_max={regions.max_gap_radius_px:.1f} px)"

        # Clean collar skin tone transition + pose-guided estimated arm skin for long->short sleeve
        restored = _refine_collar_skin_in_restore(person_rgb, restored, regions, matched=matched, parsing=parsing)
        restored, arm_syn_px = _synthesize_arm_skin_in_restore(
            person_rgb, restored, regions, pose=pose, parsing=parsing
        )
        # Re-lock outside editable ROI strictly to original pixels (0.00 MAE guarantee)
        outside = regions.m_editable_roi <= 127
        restored[outside] = person_rgb[outside]

        extra_arm_note = (
            f"; tái tạo ước lượng da tay theo pose ({arm_syn_px} px)"
            if arm_syn_px > 0
            else ""
        )
        return RestoreResult(
            restored_person_rgb=restored,
            regions=regions,
            method_used=used,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            note=f"{note_prefix}{extra_arm_note}.",
        )


def visualize_restore_regions(
    person_rgb: np.ndarray,
    regions: RestoreRegions,
    method_used: str = "",
) -> np.ndarray:
    """Color-coded 4-region debug view:
    Green = M_new_coverage | Red = M_restore | Blue = M_protect | Yellow = M_occlusion_leaked.
    """
    vis = person_rgb.astype(np.float32).copy()
    ov = np.zeros_like(vis)
    ov[regions.m_new_coverage > 127] = [40, 200, 90]
    ov[regions.m_protect > 127] = [60, 140, 255]
    ov[regions.m_restore > 127] = [255, 50, 50]
    ov[regions.m_occlusion_leaked > 127] = [255, 220, 0]

    active = (
        (regions.m_new_coverage > 127)
        | (regions.m_protect > 127)
        | (regions.m_restore > 127)
        | (regions.m_occlusion_leaked > 127)
    )
    alpha = np.where(active, 0.50, 0.0)[:, :, None]
    out = np.clip(vis * (1.0 - alpha) + ov * alpha, 0, 255).astype(np.uint8)
    title = f"Restore ({method_used}): {regions.restore_px}px | OccLeak: {regions.occlusion_leaked_px}px"
    cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out
