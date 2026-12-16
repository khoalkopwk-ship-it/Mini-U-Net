"""End-to-end Lightweight Virtual Try-On V3 inference pipeline.

Dual-branch architecture (Section 4):
  Garment branch:
    Preprocessing -> Garment Segmentation (Mini U-Net ONNX or Classical DIP)
                  -> Garment Mask -> Morphology -> Garment Landmarks

  Person branch:
    Preprocessing -> MediaPipe Pose -> Body Landmarks -> Occlusion Mask

  Fusion branch:
    Landmark Matching -> Geometric Warping (Affine / Perspective / Piecewise / TPS)
                      -> Color Correction (LAB / Histogram)
                      -> Alpha / Poisson Blending -> Postprocessing -> Output Image

This module imports ZERO PyTorch code in its default ONNX CPU path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Union

import cv2
import numpy as np
from PIL import Image

from config import MorphologyConfig, ProcessingConfig
from processing.blending import blend_garment_onto_person, make_before_after_comparison
from processing.color_correction import correct_garment_color
from processing.geometric_transform import warp_garment
from processing.landmark_matching import (
    ManualAdjustments,
    MatchedLandmarks,
    draw_landmarks_overlay,
    match_garment_to_body,
)
from processing.morphology import refine_garment_mask
from processing.occlusion import (
    OcclusionMasks,
    build_occlusion_masks,
    visualize_occlusion_masks,
)
from processing.pose_detection import PoseDetector, PoseResult, draw_pose_landmarks
from processing.preprocessing import (
    load_image_rgb,
    load_image_with_alpha,
    resize_max_dim,
)
from processing.segmentation import GarmentSegmenter, SegmentationResult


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


class VirtualTryOnPipeline:
    """Stateful CPU-friendly virtual try-on pipeline with cached ONNX/MediaPipe sessions."""

    def __init__(self, config: Optional[ProcessingConfig] = None) -> None:
        self.config = config or ProcessingConfig()
        self.segmenter = GarmentSegmenter()
        self.pose_detector = PoseDetector(model_complexity=1, enable_segmentation=True)

    def run(
        self,
        person_source: Union[str, Path, np.ndarray, Image.Image],
        garment_source: Union[str, Path, np.ndarray, Image.Image],
        config: Optional[ProcessingConfig] = None,
        adjustments: Optional[ManualAdjustments] = None,
    ) -> TryOnOutput:
        """Execute full dual-branch virtual try-on pipeline."""
        cfg = config or self.config
        timings: Dict[str, float] = {}
        t_start = time.perf_counter()

        # ---------------------------------------------------------------------
        # 1. Preprocessing (Person & Garment)
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()
        person_raw = load_image_rgb(person_source)
        garment_raw, garment_alpha_ch = load_image_with_alpha(garment_source)

        person_rgb = resize_max_dim(person_raw, max_dim=cfg.max_image_dim)
        garment_rgb = resize_max_dim(garment_raw, max_dim=cfg.max_image_dim)
        if garment_alpha_ch is not None and garment_alpha_ch.shape[:2] != garment_rgb.shape[:2]:
            garment_alpha_ch = cv2.resize(
                garment_alpha_ch,
                (garment_rgb.shape[1], garment_rgb.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        timings["preprocessing"] = (time.perf_counter() - t0) * 1000.0

        # ---------------------------------------------------------------------
        # 2. Garment Branch: Segmentation -> Morphology
        # ---------------------------------------------------------------------
        seg_res = self.segmenter.segment(
            garment_rgb,
            method=cfg.segmentation_method,
            alpha_channel=garment_alpha_ch,
            threshold=cfg.morphology.prob_threshold,
        )
        timings["segmentation"] = seg_res.elapsed_ms

        t0 = time.perf_counter()
        if cfg.use_morphology:
            refined_mask, soft_alpha, _ = refine_garment_mask(
                seg_res.prob_map, config=cfg.morphology
            )
        else:
            refined_mask = seg_res.binary_mask.copy()
            soft_alpha = (refined_mask > 127).astype(np.float32)
        timings["morphology"] = (time.perf_counter() - t0) * 1000.0

        # ---------------------------------------------------------------------
        # 3. Person Branch: MediaPipe Pose -> Landmark Matching -> Occlusion
        # ---------------------------------------------------------------------
        pose = self.pose_detector.detect(person_rgb)
        timings["pose_detection"] = pose.elapsed_ms

        t0 = time.perf_counter()
        matched = match_garment_to_body(
            refined_mask, pose, adjustments=adjustments
        )
        timings["landmark_matching"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if cfg.enable_occlusion:
            occ_masks = build_occlusion_masks(person_rgb, pose, matched)
            occ_combined = occ_masks.combined_mask
            occ_vis = visualize_occlusion_masks(person_rgb, occ_masks)
        else:
            occ_masks = None
            occ_combined = None
            occ_vis = person_rgb.copy()
        timings["occlusion"] = (time.perf_counter() - t0) * 1000.0

        # ---------------------------------------------------------------------
        # 4. Geometric Warping (Synchronized RGB + Binary Mask + Soft Alpha)
        # ---------------------------------------------------------------------
        warp_res = warp_garment(
            garment_rgb,
            refined_mask,
            soft_alpha,
            matched,
            target_hw=person_rgb.shape[:2],
            method=cfg.warp_method,
        )
        timings["warping"] = warp_res.elapsed_ms

        # ---------------------------------------------------------------------
        # 5. Color / Illumination Harmonization
        # ---------------------------------------------------------------------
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
        # 6. Blending & Postprocessing
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()
        result_rgb = blend_garment_onto_person(
            person_rgb,
            corrected_garment,
            warp_res.warped_mask,
            warp_res.warped_alpha,
            occlusion_mask=occ_combined,
            method=cfg.blending_method,
            feather_radius=cfg.feather_radius,
        )
        timings["blending"] = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0

        # Diagnostic visualizations for UI & academic inspection
        garment_lm_vis = draw_landmarks_overlay(
            garment_rgb, matched.garment_dict, title="Garment Landmarks (12 pts)"
        )
        pose_vis = draw_pose_landmarks(person_rgb, pose)
        body_lm_vis = draw_landmarks_overlay(
            pose_vis, matched.body_dict, title="Target Body Landmarks"
        )
        # Display warped garment on neutral light-gray canvas for clear inspection
        warped_preview = np.where(
            warp_res.warped_mask[:, :, None] > 127,
            corrected_garment,
            np.full_like(corrected_garment, 235),
        )
        comparison_rgb = make_before_after_comparison(person_rgb, result_rgb)

        notes = " | ".join(
            part for part in (seg_res.note, pose.note) if part
        )

        return TryOnOutput(
            person_rgb=person_rgb,
            garment_rgb=garment_rgb,
            raw_mask=seg_res.binary_mask,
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
            segmentation_info=seg_res,
            occlusion_masks=occ_masks,
            timings_ms=timings,
            total_ms=total_ms,
            notes=notes,
        )
