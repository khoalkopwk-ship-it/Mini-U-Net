"""Unit and integration tests for classical DIP, warping, occlusion, and pipeline."""

from __future__ import annotations

import numpy as np

from config import MorphologyConfig, ProcessingConfig
from evaluation.metrics import compute_binary_segmentation_metrics
from processing.blending import blend_garment_onto_person
from processing.color_correction import correct_garment_color
from processing.geometric_transform import warp_garment
from processing.landmark_matching import (
    LANDMARK_ORDER,
    ManualAdjustments,
    detect_garment_landmarks,
    match_garment_to_body,
)
from processing.morphology import (
    feather_mask_boundary,
    fill_mask_holes,
    refine_garment_mask,
)
from processing.occlusion import build_occlusion_masks
from processing.pipeline import VirtualTryOnPipeline
from processing.pose_detection import PoseDetector
from processing.preprocessing import (
    letterbox_image,
    resize_binary_mask,
    unletterbox_prob_map,
)
from processing.segmentation import GarmentSegmenter


def _make_synthetic_garment(h: int = 320, w: int = 240):
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # Draw T-shirt silhouette
    img[50:280, 55:185] = [30, 80, 190]
    img[55:130, 20:220] = [30, 80, 190]
    mask[50:280, 55:185] = 255
    mask[55:130, 20:220] = 255
    return img, mask


def test_nearest_neighbor_mask_resize_strict_binary():
    _, mask = _make_synthetic_garment()
    resized = resize_binary_mask(mask, (128, 128))
    unique_vals = set(np.unique(resized).tolist())
    assert unique_vals.issubset({0, 255})


def test_letterbox_roundtrip():
    img, mask = _make_synthetic_garment(320, 240)
    canvas, meta = letterbox_image(img, target_size=256)
    assert canvas.shape == (256, 256, 3)
    prob_sq = np.ones((256, 256), dtype=np.float32) * 0.8
    restored = unletterbox_prob_map(prob_sq, meta)
    assert restored.shape == (320, 240)
    assert np.allclose(restored, 0.8, atol=1e-4)


def test_morphology_fills_holes_and_preserves_opaque_core():
    _, mask = _make_synthetic_garment()
    # Punch a hole in the center & add stray speckle in the corner
    noisy = mask.copy()
    noisy[140:165, 110:130] = 0
    noisy[5:10, 5:10] = 255

    filled = fill_mask_holes(mask)
    assert filled[150, 120] == 255

    refined, soft_alpha, _ = refine_garment_mask(noisy, MorphologyConfig())
    assert refined[150, 120] == 255, "Interior hole should be filled"
    assert refined[7, 7] == 0, "Corner speckle should be removed"
    # Interior core must be strictly opaque (1.0) so original clothes never bleed through
    assert float(soft_alpha[150, 120]) == 1.0


def test_classical_segmenters_on_clean_garment():
    img, gt = _make_synthetic_garment()
    seg = GarmentSegmenter()
    for method in ("otsu", "hsv", "grabcut"):
        res = seg.segment(img, method=method)
        metrics = compute_binary_segmentation_metrics(res.binary_mask, gt)
        assert metrics["dice"] > 0.85, f"{method} Dice too low: {metrics}"


def test_landmarks_and_all_four_warp_methods_synchronized():
    img, mask = _make_synthetic_garment()
    lm, bbox = detect_garment_landmarks(mask)
    assert set(lm.keys()) == set(LANDMARK_ORDER)
    assert bbox[2] > 50 and bbox[3] > 100

    pose = PoseDetector._fallback_pose(384, 256, 1.0, "unit_test")
    adj = ManualAdjustments(dx=5.0, dy=-3.0, point_overrides={"collar_center": (128.0, 105.0)})
    matched = match_garment_to_body(mask, pose, adjustments=adj)
    assert matched.body_dict["collar_center"] == (128.0, 105.0)

    soft_alpha = feather_mask_boundary(mask, sigma=2.0)
    for wm in ("affine", "perspective", "piecewise_affine", "tps"):
        wres = warp_garment(img, mask, soft_alpha, matched, target_hw=(384, 256), method=wm)
        assert wres.warped_rgb.shape == (384, 256, 3)
        assert wres.warped_mask.shape == (384, 256)
        assert set(np.unique(wres.warped_mask).tolist()).issubset({0, 255})
        assert int((wres.warped_mask > 127).sum()) > 500


def test_color_occlusion_blending_and_pipeline():
    person = np.full((384, 256, 3), 180, dtype=np.uint8)
    garment, mask = _make_synthetic_garment(320, 240)
    pose = PoseDetector._fallback_pose(384, 256, 1.0, "unit_test")
    matched = match_garment_to_body(mask, pose)

    occ = build_occlusion_masks(person, pose, matched)
    assert occ.combined_mask.shape == (384, 256)
    assert float(occ.face_mask.max()) > 0.5

    wres = warp_garment(garment, mask, None, matched, (384, 256), method="tps")
    corr = correct_garment_color(wres.warped_rgb, person, wres.warped_mask, method="lab_hybrid")
    assert corr.shape == person.shape

    for bmode in ("alpha", "poisson_normal", "poisson_mixed"):
        out = blend_garment_onto_person(
            person, corr, wres.warped_mask, wres.warped_alpha, occ.combined_mask, method=bmode
        )
        assert out.shape == person.shape and out.dtype == np.uint8

    pipe = VirtualTryOnPipeline()
    res = pipe.run(person, garment, config=ProcessingConfig(segmentation_method="otsu", warp_method="tps"))
    assert res.result_rgb.shape == person.shape
    assert res.comparison_rgb.shape[0] == person.shape[0]
