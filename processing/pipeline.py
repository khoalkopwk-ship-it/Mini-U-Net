"""End-to-end Lightweight Virtual Try-On V3 inference pipeline.

Dual-branch architecture:
  Garment branch:
    Preprocessing (with RGBA / palette-PNG alpha preservation)
      -> Garment Segmentation (Auto-Alpha / Mini U-Net ONNX / Classical DIP)
      -> Optional Guided Filter (on probability map in garment RGB coordinates)
      -> Thresholding & Morphology (separate binary mask vs preserved soft alpha)
      -> Semi-transparent edge fringe decontamination (when alpha present)
      -> 12 Semantic Garment Landmarks

  Person branch:
    Preprocessing -> MediaPipe Pose -> Body Landmarks -> Occlusion Mask

  Fusion branch:
    Landmark Matching (+ Manual Override & degenerate guards)
      -> Synchronized Geometric Warping (Affine / Perspective / Piecewise / TPS)
      -> Illumination Harmonization (CIELAB + Controlled Histogram Matching)
      -> Opaque-Core Alpha / Optional Poisson Blending -> Output Image

Zero PyTorch imports in the default ONNX CPU path.
"""

from __future__ import annotations
from processing.coverage_refine import refine_garment_coverage
from processing.neckline import refine_front_neckline

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union



import cv2
import numpy as np
from PIL import Image

from config import ProcessingConfig
from processing.blending import (
    _refine_effective_alpha,
    blend_garment_onto_person,
    make_before_after_comparison,
)
from processing.color_correction import correct_garment_color
from processing.garment_compatibility import (
    CompatibilityDecision,
    assess_garment_compatibility,
)
from processing.target_geometry import (
    GeometryExtractionBundle,
    extract_target_geometry_bundle,
)
from processing.geometric_transform import (
    MeshValidationResult,
    regularize_warp_landmarks,
    warp_garment,
)
from processing.guided_filter import refine_prob_with_guided_filter
from processing.human_parsing import (
    HumanParser,
    HumanParsingResult,
    visualize_human_parsing,
)
from processing.landmark_matching import (
    ManualAdjustments,
    MatchedLandmarks,
    draw_landmarks_overlay,
    match_garment_to_body,
)
from processing.morphology import feather_mask_boundary, refine_garment_mask
from processing.occlusion import (
    OcclusionMasks,
    build_occlusion_masks,
    visualize_occlusion_masks,
)
from processing.pose_detection import PoseDetector, PoseResult, draw_pose_landmarks
from processing.restore import (
    OldGarmentRestorer,
    RestoreResult,
    compute_restore_regions,
    visualize_restore_regions,
)
from processing.preprocessing import (
    InputValidationError,
    decontaminate_alpha_fringe,
    load_image_rgb,
    load_image_with_alpha,
    resize_max_dim,
)
from processing.segmentation import GarmentSegmenter, SegmentationResult, segment_grabcut


@dataclass
class TryOnOutput:
    """Complete output artifacts and timing diagnostics for a try-on run."""

    person_rgb: np.ndarray
    garment_rgb: np.ndarray
    raw_mask: np.ndarray  # uint8 {0, 255}
    refined_mask: np.ndarray  # uint8 {0, 255}
    soft_alpha: np.ndarray  # float32 [0, 1]
    garment_landmarks_vis: np.ndarray
    pose_landmarks_vis: np.ndarray
    body_targets_vis: np.ndarray
    occlusion_vis: np.ndarray
    warped_garment_rgb: np.ndarray
    warped_mask: np.ndarray
    result_rgb: np.ndarray
    comparison_rgb: np.ndarray
    matched_landmarks: MatchedLandmarks
    pose: PoseResult
    segmentation_info: SegmentationResult
    occlusion_masks: Optional[OcclusionMasks]
    timings_ms: Dict[str, float] = field(default_factory=dict)
    total_ms: float = 0.0
    notes: str = ""
    human_parsing: Optional[HumanParsingResult] = None
    human_parsing_vis: Optional[np.ndarray] = None
    effective_alpha: Optional[np.ndarray] = None
    warp_validation: Optional[MeshValidationResult] = None
    warped_alpha: Optional[np.ndarray] = None
    restore_result: Optional[RestoreResult] = None
    restore_vis: Optional[np.ndarray] = None
    compatibility: Optional[CompatibilityDecision] = None
    target_geometry: Optional[GeometryExtractionBundle] = None


@dataclass
class PreparedTryOnContext:
    """Cached preprocessing, segmentation, pose, and human parsing outputs.

    Interactive node drags and slider updates reuse this context directly so
    Mini U-Net, Guided Filter, MediaPipe Pose, and Human Parsing are NEVER
    re-executed on drag/release.
    """

    person_sig: str
    garment_sig: str
    person_rgb: np.ndarray
    garment_rgb: np.ndarray
    garment_for_warp: np.ndarray
    raw_mask: np.ndarray
    refined_mask: np.ndarray
    soft_alpha: np.ndarray
    segmentation_info: SegmentationResult
    pose: PoseResult
    human_parsing: HumanParsingResult
    human_parsing_vis: np.ndarray
    timings_ms: Dict[str, float] = field(default_factory=dict)
    extra_notes: list[str] = field(default_factory=list)


class VirtualTryOnPipeline:
    """Stateful CPU-friendly virtual try-on pipeline with cached ONNX/MediaPipe/Parsing sessions."""

    def __init__(self, config: Optional[ProcessingConfig] = None, max_cache: int = 6) -> None:
        self.config = config or ProcessingConfig()
        self.segmenter = GarmentSegmenter()
        self.pose_detector = PoseDetector(model_complexity=1, enable_segmentation=True)
        self.human_parser = HumanParser()
        self.restorer = OldGarmentRestorer()
        self._max_cache = max(1, int(max_cache))
        self._person_cache: "OrderedDict[str, tuple]" = OrderedDict()
        self._garment_cache: "OrderedDict[str, tuple]" = OrderedDict()

    @staticmethod
    def _array_sig(arr: np.ndarray) -> str:
        return f"{arr.shape[0]}x{arr.shape[1]}::{hashlib.sha1(arr.tobytes()).hexdigest()[:16]}"

    def prepare_context(
        self,
        person_source: Union[str, Path, np.ndarray, Image.Image],
        garment_source: Union[str, Path, np.ndarray, Image.Image],
        config: Optional[ProcessingConfig] = None,
    ) -> PreparedTryOnContext:
        """Run (or retrieve from cache) preprocessing, garment seg, pose, and human parsing."""
        cfg = config or self.config
        timings: Dict[str, float] = {}
        extra_notes: list[str] = []

        t0 = time.perf_counter()
        person_raw = load_image_rgb(person_source, label="Ảnh người")
        garment_raw, garment_alpha_ch = load_image_with_alpha(
            garment_source, label="Ảnh trang phục"
        )
        person_rgb = resize_max_dim(person_raw, max_dim=cfg.max_image_dim)
        garment_rgb = resize_max_dim(garment_raw, max_dim=cfg.max_image_dim)
        if garment_alpha_ch is not None and garment_alpha_ch.shape[:2] != garment_rgb.shape[:2]:
            garment_alpha_ch = cv2.resize(
                garment_alpha_ch,
                (garment_rgb.shape[1], garment_rgb.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        timings["preprocessing"] = (time.perf_counter() - t0) * 1000.0

        p_sig = self._array_sig(person_rgb)
        g_sig = self._array_sig(garment_rgb)
        if garment_alpha_ch is not None:
            g_sig += f"::a{hashlib.sha1(garment_alpha_ch.tobytes()).hexdigest()[:8]}"

        # Garment branch cache key includes segmentation + GF + morphology settings
        g_key = (
            f"{g_sig}|{cfg.segmentation_method}|{cfg.enable_guided_filter}|"
            f"{cfg.guided_filter_radius}|{cfg.guided_filter_eps}|{cfg.use_morphology}|"
            f"{cfg.morphology.prob_threshold}"
        )
        if g_key in self._garment_cache:
            self._garment_cache.move_to_end(g_key)
            seg_res, refined_mask, soft_alpha, garment_for_warp, g_notes = self._garment_cache[g_key]
            timings["segmentation"] = 0.0
            timings["guided_filter"] = 0.0
            timings["morphology"] = 0.0
            extra_notes.extend(g_notes)
        else:
            g_notes = []
            seg_res = self.segmenter.segment(
                garment_rgb,
                method=cfg.segmentation_method,
                alpha_channel=garment_alpha_ch,
                threshold=cfg.morphology.prob_threshold,
            )
            timings["segmentation"] = seg_res.elapsed_ms

            prob_for_post = seg_res.prob_map
            if cfg.enable_guided_filter and not seg_res.from_alpha_channel:
                prob_for_post, gf_ms = refine_prob_with_guided_filter(
                    garment_rgb,
                    prob_for_post,
                    radius=cfg.guided_filter_radius,
                    eps=cfg.guided_filter_eps,
                    use_color_guide=cfg.guided_filter_color,
                )
                timings["guided_filter"] = gf_ms
            else:
                timings["guided_filter"] = 0.0

            t0 = time.perf_counter()
            if seg_res.from_alpha_channel and seg_res.soft_alpha is not None:
                if cfg.use_morphology:
                    refined_mask, _, _ = refine_garment_mask(prob_for_post, config=cfg.morphology)
                else:
                    refined_mask = seg_res.binary_mask.copy()
                dilated_bin = cv2.dilate(
                    refined_mask,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                    iterations=1,
                )
                soft_alpha = np.where(dilated_bin > 127, seg_res.soft_alpha, 0.0).astype(np.float32)
                garment_for_warp = decontaminate_alpha_fringe(garment_rgb, soft_alpha)
            else:
                if cfg.use_morphology:
                    refined_mask, soft_alpha, _ = refine_garment_mask(
                        prob_for_post, config=cfg.morphology
                    )
                else:
                    refined_mask = (
                        ((prob_for_post >= cfg.morphology.prob_threshold).astype(np.uint8)) * 255
                    )
                    soft_alpha = feather_mask_boundary(refined_mask, sigma=cfg.morphology.feather_sigma)
                garment_for_warp = garment_rgb

            min_fg_px = max(32, int(refined_mask.size * 0.002))
            if int((refined_mask > 127).sum()) < min_fg_px:
                if int((seg_res.binary_mask > 127).sum()) >= min_fg_px:
                    refined_mask = seg_res.binary_mask.copy()
                    soft_alpha = feather_mask_boundary(refined_mask, sigma=cfg.morphology.feather_sigma)
                    g_notes.append("Mask sau hậu xử lý quá nhỏ; khôi phục mask thô.")
                else:
                    fb = segment_grabcut(garment_rgb)
                    if int((fb.binary_mask > 127).sum()) >= min_fg_px:
                        refined_mask, soft_alpha, _ = refine_garment_mask(
                            fb.prob_map, config=cfg.morphology
                        )
                        g_notes.append(
                            "Không phát hiện được vùng áo với phương pháp đã chọn; tự động dự phòng bằng GrabCut."
                        )
                    else:
                        raise InputValidationError(
                            "Không tìm thấy vùng áo hợp lệ trong ảnh trang phục (mask rỗng). "
                            "Hãy thử giảm ngưỡng xác suất hoặc chuyển phương pháp phân đoạn sang GrabCut/Otsu."
                        )
            timings["morphology"] = (time.perf_counter() - t0) * 1000.0
            extra_notes.extend(g_notes)

            self._garment_cache[g_key] = (seg_res, refined_mask, soft_alpha, garment_for_warp, g_notes)
            while len(self._garment_cache) > self._max_cache:
                self._garment_cache.popitem(last=False)

        # Person branch cache key includes human_parsing_backend
        p_key = f"{p_sig}|{cfg.human_parsing_backend}"
        if p_key in self._person_cache:
            self._person_cache.move_to_end(p_key)
            pose, parsing, parsing_vis = self._person_cache[p_key]
            timings["pose_detection"] = 0.0
            timings["human_parsing"] = 0.0
        else:
            pose = self.pose_detector.detect(person_rgb)
            timings["pose_detection"] = pose.elapsed_ms
            parsing = self.human_parser.parse(person_rgb, backend=cfg.human_parsing_backend)
            timings["human_parsing"] = parsing.elapsed_ms
            parsing_vis = visualize_human_parsing(person_rgb, parsing)
            self._person_cache[p_key] = (pose, parsing, parsing_vis)
            while len(self._person_cache) > self._max_cache:
                self._person_cache.popitem(last=False)


        # Front Neckline Refinement
        if (
            cfg.garment_type == "short_sleeve"
            and not seg_res.from_alpha_channel
        ):
            refined_mask, soft_alpha, removed = (
                refine_front_neckline(
                    garment_rgb,
                    refined_mask,
                    soft_alpha
                )
            )

            extra_notes.append(
                f"Front Neckline: {removed} px removed"
            )

        return PreparedTryOnContext(
            person_sig=p_sig,
            garment_sig=g_sig,
            person_rgb=person_rgb,
            garment_rgb=garment_rgb,
            garment_for_warp=garment_for_warp,
            raw_mask=seg_res.binary_mask,
            refined_mask=refined_mask,
            soft_alpha=soft_alpha,
            segmentation_info=seg_res,
            pose=pose,
            human_parsing=parsing,
            human_parsing_vis=parsing_vis,
            timings_ms=timings,
            extra_notes=extra_notes,
        )

    def render_from_context(
        self,
        ctx: PreparedTryOnContext,
        config: Optional[ProcessingConfig] = None,
        adjustments: Optional[ManualAdjustments] = None,
        legacy_12_mode: bool = False,
    ) -> TryOnOutput:
        """Fast re-render using cached segmentation, pose, and human parsing."""
        cfg = config or self.config
        timings = dict(ctx.timings_ms)
        extra_notes = list(ctx.extra_notes)
        t_start = time.perf_counter()

        person_rgb = ctx.person_rgb
        garment_rgb = ctx.garment_rgb
        refined_mask = ctx.refined_mask
        soft_alpha = ctx.soft_alpha
        pose = ctx.pose
        parsing = ctx.human_parsing

        t0 = time.perf_counter()
        compatibility = assess_garment_compatibility(
            person_rgb=person_rgb,
            garment_rgb=garment_rgb,
            garment_mask=refined_mask,
            pose=pose,
            parsing=parsing if parsing.available else None,
            soft_alpha=soft_alpha,
            segmentation_info=ctx.segmentation_info,
        )
        timings["compatibility_check"] = (time.perf_counter() - t0) * 1000.0
        if compatibility.decision != "auto_fit":
            reason_summary = "; ".join(compatibility.reasons[:2]) if compatibility.reasons else compatibility.decision
            extra_notes.append(
                f"Compatibility [{compatibility.decision}]: {reason_summary}"
            )

        compatibility_blocked = (
            bool(cfg.enforce_compatibility_gate)
            and adjustments is None
            and not compatibility.auto_fit_allowed
        )

        t0 = time.perf_counter()
        target_geometry: Optional[GeometryExtractionBundle] = None
        if not legacy_12_mode and parsing.available:
            target_geometry = extract_target_geometry_bundle(
                person_rgb=person_rgb,
                garment_rgb=garment_rgb,
                garment_mask=refined_mask,
                pose=pose,
                parsing=parsing,
                soft_alpha=soft_alpha,
                segmentation_info=ctx.segmentation_info,
                compatibility=compatibility,
                enforce_compatibility_gate=bool(cfg.enforce_compatibility_gate),
                adjustments=adjustments,
                garment_type_override=cfg.garment_type,
            )
            timings["target_geometry"] = target_geometry.elapsed_ms
        else:
            timings["target_geometry"] = 0.0

        t0 = time.perf_counter()
        if (
            target_geometry is not None
            and (cfg.fit_preset or "follow_product").lower().strip() == "match_old_garment"
            and not legacy_12_mode
        ):
            matched = target_geometry.matched
        else:
            matched = match_garment_to_body(
                refined_mask,
                pose,
                adjustments=adjustments,
                garment_type=cfg.garment_type,
                fit_preset=cfg.fit_preset,
                parsing=parsing if parsing.available else None,
                legacy_12_mode=legacy_12_mode,
            )
        timings["landmark_matching"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        original_matched = matched
        matched, prewarp_validation = regularize_warp_landmarks(matched)
        timings["geometry_safety"] = (time.perf_counter() - t0) * 1000.0
        if matched is not original_matched:
            extra_notes.append(
                "Geometry Safety: reduced local landmark deformation to preserve mesh validity."
            )
        elif not prewarp_validation.is_valid:
            extra_notes.append(
                f"Geometry Safety could not regularize landmarks: {prewarp_validation.warning}"
            )
        if matched.warning:
            extra_notes.append(matched.warning)

        t0 = time.perf_counter()
        if cfg.enable_occlusion:
            occ_masks = build_occlusion_masks(
                person_rgb,
                pose,
                matched,
                parsing=parsing if parsing.available else None,
                garment_type=cfg.garment_type,
            )
            occ_combined = occ_masks.combined_mask
            occ_vis = visualize_occlusion_masks(person_rgb, occ_masks)
        else:
            occ_masks = None
            occ_combined = None
            occ_vis = person_rgb.copy()
        timings["occlusion"] = (time.perf_counter() - t0) * 1000.0

        warp_res = warp_garment(
            ctx.garment_for_warp,
            refined_mask,
            soft_alpha,
            matched,
            target_hw=person_rgb.shape[:2],
            method=cfg.warp_method,
        )
        timings["warping"] = warp_res.elapsed_ms
        for rejected_method in warp_res.fallback_history:
            extra_notes.append(f"Warp fallback: {rejected_method}")
        v5_target_invalid_blocked = bool(
            adjustments is None
            and (cfg.fit_preset or "follow_product").lower().strip() == "match_old_garment"
            and target_geometry is not None
            and not target_geometry.validation.is_valid
        )
        geometry_manual_blocked = bool(
            v5_target_invalid_blocked
            or (
                cfg.enforce_compatibility_gate
                and adjustments is None
                and (cfg.fit_preset or "follow_product").lower().strip() == "match_old_garment"
                and target_geometry is not None
                and target_geometry.requires_manual_edit
            )
        )
        warp_rejected = (
            compatibility_blocked
            or geometry_manual_blocked
            or warp_res.validation is None
            or not warp_res.validation.is_valid
            or not np.any(warp_res.warped_mask > 127)
        )
        if compatibility_blocked:
            warp_res.warped_mask = np.zeros_like(warp_res.warped_mask)
            warp_res.warped_alpha = np.zeros_like(warp_res.warped_alpha)
            extra_notes.append(
                f"Auto-fit gated by M02.2 compatibility ({compatibility.decision}); manual edit remains available."
            )
        elif geometry_manual_blocked and target_geometry is not None:
            warp_res.warped_mask = np.zeros_like(warp_res.warped_mask)
            warp_res.warped_alpha = np.zeros_like(warp_res.warped_alpha)
            extra_notes.append(
                f"M02.3 routed to manual edit ({'; '.join(target_geometry.manual_edit_reasons[:2])}); manual edit remains available."
            )
        elif warp_rejected:
            warp_res.warped_mask = np.zeros_like(warp_res.warped_mask)
            warp_res.warped_alpha = np.zeros_like(warp_res.warped_alpha)

        # Refine narrow exposed old-garment seams
        t0 = time.perf_counter()

        if (
            not warp_rejected
            and
            parsing.available
            and cfg.fit_preset == "match_old_garment"
            and cfg.garment_type == "short_sleeve"
            and not legacy_12_mode
            and (
                warp_res.validation is None
                or warp_res.validation.is_valid
            )
        ):
            old_mask = parsing.get_mask("top")

            # ``torso`` includes bare neck/chest/midriff skin. It is
            # mutually exclusive with the parser's ``top`` class, so using
            # it as a blanket protect region prevents any seam refinement
            # on most old-shirt pixels. Preserve actual foreground layers;
            # the semantic occlusion mask adds its confidence-weighted arms.
            protect_mask = (
                parsing.get_mask("face", "hair", "hands") > 127
            ).astype(np.float32)

            if occ_combined is not None:
                protect_mask = np.maximum(
                    protect_mask, occ_combined
                )

            (
                warp_res.warped_rgb,
                warp_res.warped_mask,
                warp_res.warped_alpha,
                filled_px
            ) = refine_garment_coverage(
                warp_res.warped_rgb,
                warp_res.warped_mask,
                warp_res.warped_alpha,
                old_mask,
                protect_mask,
                max_gap=8
            )

            extra_notes.append(
                f"Da bu mep ao: {filled_px} px"
            )

        timings["coverage_refine"] = (
            time.perf_counter() - t0
        ) * 1000.0

        t0 = time.perf_counter()
        if cfg.enable_color_correction and cfg.color_correction_method != "none":
            corrected_garment = correct_garment_color(
                warp_res.warped_rgb,
                person_rgb,
                warp_res.warped_mask,
                method=cfg.color_correction_method,
                strength=cfg.color_strength,
            )
        else:
            corrected_garment = warp_res.warped_rgb
        timings["color_correction"] = (time.perf_counter() - t0) * 1000.0

        # ---------------------------------------------------------------------
        # 5.5 Exposed Old-Garment Restoration (Stage 4: M_restore)
        # ---------------------------------------------------------------------
        eff_alpha_no_occ = _refine_effective_alpha(
            warp_res.warped_alpha,
            warp_res.warped_mask,
            occlusion_mask=None,
            feather_radius=cfg.feather_radius,
        )
        restore_regions = compute_restore_regions(
            person_shape=person_rgb.shape[:2],
            warped_mask=warp_res.warped_mask,
            warped_alpha_no_occ=eff_alpha_no_occ,
            occlusion_masks=occ_masks,
            parsing=parsing if parsing.available else None,
            matched=matched,
            garment_type=cfg.garment_type,
        )
        if not warp_rejected and cfg.enable_old_garment_restore and cfg.restore_method != "none":
            restore_res = self.restorer.restore(
                person_rgb,
                restore_regions,
                method=cfg.restore_method,
                pose=pose,
                parsing=parsing if parsing.available else None,
                matched=matched,
            )
            base_person_for_blend = restore_res.restored_person_rgb
            timings["old_garment_restore"] = restore_res.elapsed_ms
            if restore_res.note:
                extra_notes.append(restore_res.note)
        else:
            restore_res = RestoreResult(
                restored_person_rgb=person_rgb,
                regions=restore_regions,
                method_used="none",
                elapsed_ms=0.0,
                note="Khôi phục áo cũ tắt.",
            )
            base_person_for_blend = person_rgb
            timings["old_garment_restore"] = 0.0
        restore_vis = visualize_restore_regions(
            person_rgb, restore_regions, method_used=restore_res.method_used
        )

        t0 = time.perf_counter()
        eff_alpha = _refine_effective_alpha(
            warp_res.warped_alpha,
            warp_res.warped_mask,
            occlusion_mask=occ_combined,
            feather_radius=cfg.feather_radius,
        )
        result_rgb = blend_garment_onto_person(
            base_person_for_blend,
            corrected_garment,
            warp_res.warped_mask,
            warp_res.warped_alpha,
            occlusion_mask=occ_combined,
            method=cfg.blending_method,
            feather_radius=cfg.feather_radius,
        )
        if warp_rejected:
            result_rgb = person_rgb.copy()
            extra_notes.append(
                "Warp rejected after all validated fallbacks; original person image retained."
            )
        # Strictly preserve pixels outside editable ROI (warped garment + contact shadow + restore ROI)
        k_sh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        garment_roi = cv2.dilate(warp_res.warped_mask, k_sh, iterations=1) > 127
        edit_roi = garment_roi | (restore_regions.m_editable_roi > 127)
        result_rgb = np.where(edit_roi[:, :, None], result_rgb, person_rgb)
        timings["blending"] = (time.perf_counter() - t0) * 1000.0

        render_ms = (time.perf_counter() - t_start) * 1000.0
        total_ms = sum(timings.values()) if any(ctx.timings_ms.get(k, 0.0) > 0 for k in ("segmentation", "pose_detection", "human_parsing")) else render_ms

        bad_pts = (
            warp_res.validation.bad_point_names
            if (warp_res.validation and not warp_res.validation.is_valid)
            else None
        )
        if warp_res.validation and warp_res.validation.warning:
            extra_notes.append(f"Cảnh báo lưới warp: {warp_res.validation.warning}")

        garment_lm_vis = draw_landmarks_overlay(
            garment_rgb,
            matched.garment_dict,
            title=f"Garment ({len(matched.names)} pts: {matched.garment_type})",
            garment_type=matched.garment_type,
        )
        pose_vis = draw_pose_landmarks(person_rgb, pose)
        body_lm_vis = draw_landmarks_overlay(
            pose_vis,
            matched.body_dict,
            title=f"Target ({matched.fit_preset})",
            garment_type=matched.garment_type,
            bad_points=bad_pts,
        )
        warped_preview = np.where(
            warp_res.warped_mask[:, :, None] > 127,
            corrected_garment,
            np.full_like(corrected_garment, 235),
        )
        comparison_rgb = make_before_after_comparison(person_rgb, result_rgb)

        notes = " | ".join(
            part for part in (ctx.segmentation_info.note, pose.note, parsing.note, *extra_notes) if part
        )

        return TryOnOutput(
            person_rgb=person_rgb,
            garment_rgb=garment_rgb,
            raw_mask=ctx.raw_mask,
            refined_mask=refined_mask,
            soft_alpha=soft_alpha,
            garment_landmarks_vis=garment_lm_vis,
            pose_landmarks_vis=pose_vis,
            body_targets_vis=body_lm_vis,
            occlusion_vis=occ_vis,
            warped_garment_rgb=warped_preview,
            warped_mask=warp_res.warped_mask,
            result_rgb=result_rgb,
            comparison_rgb=comparison_rgb,
            matched_landmarks=matched,
            pose=pose,
            segmentation_info=ctx.segmentation_info,
            occlusion_masks=occ_masks,
            timings_ms=timings,
            total_ms=total_ms,
            notes=notes,
            human_parsing=parsing,
            human_parsing_vis=ctx.human_parsing_vis,
            effective_alpha=eff_alpha,
            warp_validation=warp_res.validation,
            warped_alpha=warp_res.warped_alpha,
            restore_result=restore_res,
            restore_vis=restore_vis,
            compatibility=compatibility,
            target_geometry=target_geometry,
        )

    def run(
        self,
        person_source: Union[str, Path, np.ndarray, Image.Image],
        garment_source: Union[str, Path, np.ndarray, Image.Image],
        config: Optional[ProcessingConfig] = None,
        adjustments: Optional[ManualAdjustments] = None,
        legacy_12_mode: bool = False,
    ) -> TryOnOutput:
        """Execute full dual-branch virtual try-on pipeline with session & context caching."""
        cfg = config or self.config
        ctx = self.prepare_context(person_source, garment_source, config=cfg)
        return self.render_from_context(
            ctx,
            config=cfg,
            adjustments=adjustments,
            legacy_12_mode=legacy_12_mode,
        )
