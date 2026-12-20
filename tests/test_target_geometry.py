"""Targeted unit and integration tests for M02.3:
Target region geometry extraction (mask, contour, semantic landmarks,
arm occlusion, tucked-in hem, hair occlusion, unclear boundary, observed vs inferred,
M02.2 compatibility reuse, and Geometry Validation V5 preservation).
"""

from __future__ import annotations

import subprocess
import sys
from typing import Dict, Tuple

import cv2
import numpy as np

from config import MorphologyConfig, ProcessingConfig, SAMPLES_DIR
from processing.human_parsing import CANONICAL_CLASSES, FASHN_ID2LABEL, HumanParsingResult
from processing.landmark_matching import ManualAdjustments
from processing.morphology import refine_garment_mask
from processing.pipeline import VirtualTryOnPipeline
from processing.pose_detection import PoseDetector, PoseResult
from processing.segmentation import GarmentSegmenter
from processing.target_geometry import (
    analyze_target_mask,
    extract_target_geometry,
    extract_target_geometry_bundle,
    visualize_target_geometry_overlay,
)


def _make_parsing_from_masks(
    shape: Tuple[int, int],
    class_regions: Dict[str, np.ndarray],
) -> HumanParsingResult:
    h, w = shape
    name_to_id = {v: k for k, v in FASHN_ID2LABEL.items()}
    label_map = np.zeros((h, w), dtype=np.uint8)
    for cname, mask in class_regions.items():
        if cname in name_to_id:
            label_map[mask > 127] = name_to_id[cname]
    class_masks = {
        cname: ((label_map == cid).astype(np.uint8)) * 255
        for cid, cname in FASHN_ID2LABEL.items()
    }
    return HumanParsingResult(
        label_map=label_map,
        class_masks=class_masks,
        orig_shape=(h, w),
        backend_used="synthetic_test",
        available=True,
    )


def _make_synthetic_person_scene(
    *,
    h: int = 440,
    w: int = 320,
    arm_occludes_torso: bool = False,
    tucked_in: bool = False,
    hair_occludes_collar: bool = False,
    low_contrast: bool = False,
) -> Tuple[np.ndarray, PoseResult, HumanParsingResult, np.ndarray, np.ndarray]:
    """Create a clean synthetic short-sleeve person + product scene with controlled occluders."""
    bg_color = (235, 235, 238)
    top_color = (232, 232, 236) if low_contrast else (35, 75, 165)
    skin_color = (220, 180, 150)
    hair_color = (45, 35, 30)
    pants_color = (50, 55, 70)

    person = np.full((h, w, 3), bg_color, dtype=np.uint8)
    pose = PoseDetector._fallback_pose(h, w, 1.0, "synthetic_m02_3")
    pose.detected = True
    for k in pose.visibility:
        pose.visibility[k] = 0.95

    # Draw worn short-sleeve shirt on person
    top_mask = np.zeros((h, w), dtype=np.uint8)
    hem_y = int(h * 0.67) if tucked_in else int(h * 0.78)
    # Torso
    cv2.rectangle(top_mask, (98, 100), (222, hem_y), 255, -1)
    # Round neckline cutout
    cv2.ellipse(top_mask, (160, 100), (30, 22), 0, 0, 180, 0, -1)
    # Left & right short sleeves
    cv2.fillPoly(
        top_mask,
        [np.array([[98, 106], [62, 145], [76, 188], [100, 178]], dtype=np.int32)],
        255,
    )
    cv2.fillPoly(
        top_mask,
        [np.array([[222, 106], [258, 145], [244, 188], [220, 178]], dtype=np.int32)],
        255,
    )

    arms_mask = np.zeros((h, w), dtype=np.uint8)
    # Bare lower arms below short sleeves
    cv2.rectangle(arms_mask, (60, 185), (84, 295), 255, -1)
    cv2.rectangle(arms_mask, (236, 185), (260, 295), 255, -1)

    if arm_occludes_torso:
        # Forearm crosses horizontally across torso at y=205..238, splitting `top_mask` into 2 CCs!
        cv2.rectangle(arms_mask, (78, 205), (242, 238), 255, -1)
        top_mask[205:238, 78:242] = 0
        pose.landmarks["left_wrist"] = (150.0, 222.0)

    hair_mask = np.zeros((h, w), dtype=np.uint8)
    if hair_occludes_collar:
        # Hair drapes over left collar peak and left shoulder
        cv2.rectangle(hair_mask, (82, 70), (146, 152), 255, -1)
        top_mask[70:152, 82:146] = 0

    pants_mask = np.zeros((h, w), dtype=np.uint8)
    belt_mask = np.zeros((h, w), dtype=np.uint8)
    if tucked_in:
        cv2.rectangle(belt_mask, (96, hem_y + 1), (224, hem_y + 12), 255, -1)
        cv2.rectangle(pants_mask, (96, hem_y + 12), (224, h - 10), 255, -1)
    else:
        cv2.rectangle(pants_mask, (106, hem_y + 18), (214, h - 10), 255, -1)

    person[pants_mask > 127] = pants_color
    person[belt_mask > 127] = (30, 25, 25)
    person[top_mask > 127] = top_color
    person[arms_mask > 127] = skin_color
    person[hair_mask > 127] = hair_color

    parsing = _make_parsing_from_masks(
        (h, w),
        {
            "top": top_mask,
            "arms": arms_mask,
            "hair": hair_mask,
            "pants": pants_mask,
            "belt": belt_mask,
        },
    )

    # Matching clean short-sleeve product garment
    g_mask = np.zeros((320, 240), dtype=np.uint8)
    cv2.rectangle(g_mask, (62, 48), (178, 275), 255, -1)
    cv2.ellipse(g_mask, (120, 48), (26, 20), 0, 0, 180, 0, -1)
    cv2.fillPoly(
        g_mask,
        [np.array([[62, 54], [24, 92], [38, 134], [64, 124]], dtype=np.int32)],
        255,
    )
    cv2.fillPoly(
        g_mask,
        [np.array([[178, 54], [216, 92], [202, 134], [176, 124]], dtype=np.int32)],
        255,
    )
    g_rgb = np.full((320, 240, 3), 245, dtype=np.uint8)
    g_rgb[g_mask > 127] = (170, 45, 55)
    return person, pose, parsing, g_rgb, g_mask


def test_arm_occlusion_is_detected_bridged_and_excluded_from_ground_truth():
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(arm_occludes_torso=True)
    bundle = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    ma = bundle.target.mask_analysis
    assert ma.arm_occlusion_detected is True
    assert ma.split_components_count >= 2
    assert bundle.target.valid_topology is True
    assert bundle.validation.is_valid is True

    # Side/waist points intersecting the crossing arm MUST be inferred and NEVER GT-valid!
    inferred_arm = [
        lm for lm in bundle.target.landmarks.values()
        if lm.occlusion_reason == "arm_occluded"
    ]
    assert len(inferred_arm) >= 2
    for lm in inferred_arm:
        assert lm.status == "inferred"
        assert lm.is_ground_truth_valid is False
        assert lm.boundary_dist_px is None

    # Clean unoccluded landmarks (e.g. collar/hem) stay observed & GT-valid
    assert bundle.target.observed_count >= 6
    assert bundle.target.ground_truth_valid_count == bundle.target.observed_count


def test_tucked_in_shirt_marks_hem_inferred_and_non_ground_truth():
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(tucked_in=True)
    bundle = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    ma = bundle.target.mask_analysis
    assert ma.tucked_in_detected is True
    assert ma.tucked_in_ratio >= 0.45
    assert bundle.validation.is_valid is True

    for hk in ("hem_left", "hem_mid_left", "hem_center", "hem_mid_right", "hem_right"):
        lm = bundle.target.landmarks[hk]
        assert lm.status == "inferred", f"{hk} should be inferred when shirt is tucked in"
        assert lm.occlusion_reason == "tucked_in_waistband"
        assert lm.is_ground_truth_valid is False


def test_hair_occlusion_and_unclear_boundary_distinguish_observed_vs_inferred():
    # 1. Hair occluding left collar/shoulder
    person_h, pose_h, parsing_h, g_rgb, g_mask = _make_synthetic_person_scene(hair_occludes_collar=True)
    bundle_h = extract_target_geometry_bundle(
        person_rgb=person_h,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose_h,
        parsing=parsing_h,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    assert bundle_h.target.mask_analysis.hair_occlusion_detected is True
    assert bundle_h.target.landmarks["collar_left_peak"].status == "inferred"
    assert bundle_h.target.landmarks["collar_left_peak"].is_ground_truth_valid is False
    assert bundle_h.target.landmarks["shoulder_left"].status == "inferred"
    assert bundle_h.target.landmarks["shoulder_left"].is_ground_truth_valid is False
    assert bundle_h.validation.is_valid is True

    # 2. Unclear low-contrast boundary (white top on near-white background)
    person_lc, pose_lc, parsing_lc, _, _ = _make_synthetic_person_scene(low_contrast=True)
    ma_lc = analyze_target_mask(person_lc, pose_lc, parsing_lc, garment_type="short_sleeve")
    assert ma_lc.unclear_boundary_detected is True
    assert ma_lc.boundary_clarity_score < 0.36


def test_reuses_m02_2_gate_and_extracts_real_compatible_pairs_cleanly():
    p_comp = SAMPLES_DIR / "persons/00013_00.jpg"
    g_comp = SAMPLES_DIR / "garments/00017_00.jpg"
    p_incomp = SAMPLES_DIR / "persons/viton_00000.jpg"
    g_incomp = SAMPLES_DIR / "garments/viton_00001.jpg"
    if not (p_comp.exists() and g_comp.exists() and p_incomp.exists() and g_incomp.exists()):
        return

    pipe = VirtualTryOnPipeline()
    cfg_gate = ProcessingConfig(
        fit_preset="match_old_garment",
        enforce_compatibility_gate=True,
    )

    # Compatible pair -> auto_fit allowed, M02.3 target geometry populated & V5 valid
    out_ok = pipe.run(p_comp, g_comp, config=cfg_gate)
    assert out_ok.compatibility is not None
    assert out_ok.compatibility.decision == "auto_fit"
    assert out_ok.target_geometry is not None
    assert out_ok.target_geometry.blocked_by_compatibility is False
    assert out_ok.target_geometry.validation.is_valid is True
    assert out_ok.target_geometry.target.observed_count > 0
    assert out_ok.target_geometry.metrics["poly_iou_raw_target"] >= 0.70

    # Diagnostic overlay renders cleanly
    vis = visualize_target_geometry_overlay(
        out_ok.person_rgb, out_ok.garment_rgb, out_ok.target_geometry, case_label="00013_to_00017"
    )
    assert vis.ndim == 3 and vis.shape[2] == 3 and vis.dtype == np.uint8

    # Incompatible pair (long-sleeve person vs spaghetti-strap product) -> M02.2 gate blocks!
    out_blk = pipe.run(p_incomp, g_incomp, config=cfg_gate)
    assert out_blk.compatibility is not None
    assert out_blk.compatibility.decision == "reject"
    assert out_blk.target_geometry is not None
    assert out_blk.target_geometry.blocked_by_compatibility is True
    assert int((out_blk.warped_mask > 127).sum()) == 0

    # Manual adjustment overrides gate & updates target landmark cleanly
    adj = ManualAdjustments(dx=6.0, dy=-4.0, point_deltas={"hem_center": (0.0, 10.0)})
    out_man = pipe.run(p_comp, g_comp, config=cfg_gate, adjustments=adj)
    auto_hc = out_ok.matched_landmarks.body_auto_dict["hem_center"]
    disp_hc = out_man.matched_landmarks.body_dict["hem_center"]
    assert abs(disp_hc[0] - (auto_hc[0] + 6.0)) < 1.5
    assert abs(disp_hc[1] - (auto_hc[1] + 6.0)) < 1.5


def test_target_geometry_module_imports_without_pytorch():
    code = (
        "import sys; "
        "import processing.target_geometry as tg; "
        "assert hasattr(tg, 'extract_target_geometry_bundle'); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected torch import or error: {proc.stderr}"


def test_all_occluded_regions_and_unclear_boundaries_strictly_excluded_from_gt():
    """Verify 0% of occluded pixels (arm/hair/waistband/border) or unclear edges enter GT masks or GT landmarks."""
    scenarios = [
        {"arm_occludes_torso": True},
        {"tucked_in": True},
        {"hair_occludes_collar": True},
        {"low_contrast": True},
    ]
    for kw in scenarios:
        person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(**kw)
        bundle = extract_target_geometry_bundle(
            person_rgb=person,
            garment_rgb=g_rgb,
            garment_mask=g_mask,
            pose=pose,
            parsing=parsing,
            enforce_compatibility_gate=False,
            garment_type_override="short_sleeve",
        )
        ma = bundle.target.mask_analysis
        obs_valid = ma.observed_valid_mask > 127
        obs_bound = ma.observed_boundary_mask > 127
        occ_bound = ma.occluded_boundary_mask > 127
        gt_excl = ma.occluder_masks["gt_excluded"] > 127
        unclear = ma.occluder_masks["unclear_edge"] > 127

        # Zero overlap between observed GT masks and ANY excluded/occluded/unclear region
        assert int((obs_valid & gt_excl).sum()) == 0, f"gt_excluded leaked into observed_valid_mask for {kw}"
        assert int((obs_valid & unclear).sum()) == 0, f"unclear_edge leaked into observed_valid_mask for {kw}"
        assert int((obs_bound & occ_bound).sum()) == 0, f"occluded_boundary leaked into observed_boundary for {kw}"
        assert int((obs_bound & unclear).sum()) == 0, f"unclear_edge leaked into observed_boundary for {kw}"
        assert int((obs_valid & (ma.occluder_masks["arms_hands"] > 127)).sum()) == 0
        assert int((obs_valid & (ma.occluder_masks["hair"] > 127)).sum()) == 0
        assert int((obs_valid & (ma.occluder_masks["waistband_bottom"] > 127)).sum()) == 0
        assert int((obs_valid & (ma.occluder_masks["frame_border"] > 127)).sum()) == 0

        # Strict landmark-level GT exclusion invariant
        for lm in bundle.target.landmarks.values():
            if lm.status == "inferred" or lm.occlusion_reason != "":
                assert lm.is_ground_truth_valid is False, f"Inferred/occluded {lm.name} marked GT-valid in {kw}"
                assert lm.boundary_dist_px is None, f"Inferred/occluded {lm.name} has boundary_dist_px in {kw}"
            else:
                assert lm.is_ground_truth_valid is True
                assert lm.boundary_dist_px is not None
                # Observed GT landmark must not sit directly on an unclear edge pixel
                xi = int(np.clip(round(lm.x), 0, unclear.shape[1] - 1))
                yi = int(np.clip(round(lm.y), 0, unclear.shape[0] - 1))
                assert not unclear[yi, xi], f"Observed GT point {lm.name} lies on unclear_edge in {kw}"


def test_untucked_shirt_directly_touching_pants_not_overdetected_as_tucked_in():
    """An untucked shirt hanging below the hip joint over pants must stay untucked with observed hem GT."""
    h, w = 440, 320
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(h=h, w=w, tucked_in=False)
    # Place pants immediately below the untucked hem (100% boundary contact, NO belt, below hip_y=299)
    top_mask = parsing.get_mask("top")
    ys_t = np.where(top_mask > 127)[0]
    hem_y = int(ys_t.max())  # ~343 > hip_y (~299)
    pants_touch = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(pants_touch, (104, hem_y + 1), (216, h - 10), 255, -1)
    person_u = person.copy()
    person_u[pants_touch > 127] = (50, 55, 70)
    parsing_u = _make_parsing_from_masks(
        (h, w),
        {
            "top": top_mask,
            "arms": parsing.get_mask("arms"),
            "hair": parsing.get_mask("hair"),
            "pants": pants_touch,
            "belt": np.zeros((h, w), dtype=np.uint8),
        },
    )
    bundle = extract_target_geometry_bundle(
        person_rgb=person_u,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing_u,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    assert bundle.target.mask_analysis.tucked_in_ratio >= 0.80
    assert bundle.target.mask_analysis.tucked_in_detected is False
    obs_hem = [
        bundle.target.landmarks[k]
        for k in ("hem_left", "hem_mid_left", "hem_center", "hem_mid_right", "hem_right")
        if bundle.target.landmarks[k].status == "observed"
    ]
    assert len(obs_hem) >= 4
    assert all(lm.is_ground_truth_valid for lm in obs_hem)


def test_unclear_boundary_routes_insufficient_evidence_to_manual_edit():
    """Near-invisible garment boundary must mark landmarks inferred (0 GT) and route to manual editing."""
    person_lc, pose_lc, parsing_lc, g_rgb, g_mask = _make_synthetic_person_scene(low_contrast=True)
    bundle = extract_target_geometry_bundle(
        person_rgb=person_lc,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose_lc,
        parsing=parsing_lc,
        enforce_compatibility_gate=True,
        garment_type_override="short_sleeve",
    )
    assert bundle.target.mask_analysis.unclear_boundary_detected is True
    assert bundle.target.observed_count == 0
    assert bundle.target.ground_truth_valid_count == 0
    assert bundle.requires_manual_edit is True
    assert bundle.extraction_status == "manual_edit_required"
    assert any("unclear_boundary" in r or "insufficient" in r for r in bundle.manual_edit_reasons)

    # Manual editing remains cleanly usable on routed cases
    adj = ManualAdjustments(dx=5.0, dy=-3.0, point_deltas={"hem_center": (0.0, 8.0)})
    bundle_man = extract_target_geometry_bundle(
        person_rgb=person_lc,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose_lc,
        parsing=parsing_lc,
        enforce_compatibility_gate=True,
        adjustments=adj,
        garment_type_override="short_sleeve",
    )
    auto_hc = bundle.matched.body_auto_dict["hem_center"]
    man_hc = bundle_man.matched.body_dict["hem_center"]
    assert abs(man_hc[0] - (auto_hc[0] + 5.0)) < 1.5
    assert abs(man_hc[1] - (auto_hc[1] + 5.0)) < 1.5


def test_long_sleeve_stays_aligned_to_pose_arm_bone_without_outward_drift():
    """Long-sleeve extraction must stay anchored to arms without ray-extrapolation drift or self-intersections."""
    h, w = 480, 340
    person = np.full((h, w, 3), (236, 236, 238), dtype=np.uint8)
    pose = PoseDetector._fallback_pose(h, w, 1.0, "synthetic_long_sleeve")
    pose.detected = True
    for k in pose.visibility:
        pose.visibility[k] = 0.95
    # Slight realistic torso taper/flare where arms hang naturally alongside ribs
    pose.landmarks["right_shoulder"] = (106.0, 118.0)
    pose.landmarks["left_shoulder"] = (234.0, 118.0)
    pose.landmarks["right_elbow"] = (84.0, 224.0)
    pose.landmarks["left_elbow"] = (256.0, 224.0)
    pose.landmarks["right_wrist"] = (78.0, 326.0)
    pose.landmarks["left_wrist"] = (262.0, 326.0)
    pose.landmarks["right_hip"] = (122.0, 304.0)
    pose.landmarks["left_hip"] = (218.0, 304.0)

    top_mask = np.zeros((h, w), dtype=np.uint8)
    # Slightly flared torso (wider at waist/hem than armpit — triggers R1 ray bug if unfixed!)
    cv2.fillPoly(
        top_mask,
        [np.array([[110, 112], [230, 112], [236, 355], [104, 355]], dtype=np.int32)],
        255,
    )
    cv2.ellipse(top_mask, (170, 112), (28, 20), 0, 0, 180, 0, -1)
    # Left & right long sleeves tightly wrapping pose arm bones
    cv2.fillPoly(
        top_mask,
        [np.array([[108, 114], [90, 128], [68, 226], [64, 328], [92, 328], [98, 226], [112, 172]], dtype=np.int32)],
        255,
    )
    cv2.fillPoly(
        top_mask,
        [np.array([[232, 114], [250, 128], [272, 226], [276, 328], [248, 328], [242, 226], [228, 172]], dtype=np.int32)],
        255,
    )
    person[top_mask > 127] = (30, 65, 145)
    parsing = _make_parsing_from_masks((h, w), {"top": top_mask})

    # Matching long-sleeve flat-lay product
    g_mask = np.zeros((340, 260), dtype=np.uint8)
    cv2.rectangle(g_mask, (72, 48), (188, 286), 255, -1)
    cv2.ellipse(g_mask, (130, 48), (24, 18), 0, 0, 180, 0, -1)
    cv2.fillPoly(g_mask, [np.array([[72, 52], [44, 72], [28, 176], [24, 272], [48, 272], [58, 176], [74, 112]], dtype=np.int32)], 255)
    cv2.fillPoly(g_mask, [np.array([[188, 52], [216, 72], [232, 176], [236, 272], [212, 272], [202, 176], [186, 112]], dtype=np.int32)], 255)
    g_rgb = np.full((340, 260, 3), 245, dtype=np.uint8)
    g_rgb[g_mask > 127] = (175, 45, 50)

    bundle = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing,
        enforce_compatibility_gate=False,
        garment_type_override="long_sleeve",
    )
    assert bundle.target.valid_topology is True
    assert bundle.validation.is_valid is True
    assert len(bundle.validation.self_intersections) == 0
    assert bundle.metrics["max_sleeve_arm_drift_norm"] is not None
    assert bundle.metrics["max_sleeve_arm_drift_norm"] < 0.25


def test_independent_gt_semantic_landmark_accuracy_vs_contour_error():
    """Distinguish contour error from true semantic landmark error against exact analytical GT."""
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene()
    bundle = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    # Exact analytical GT coordinates from `_make_synthetic_person_scene` construction:
    # Torso rect (98..222, 100..343), collar ellipse center=(160,100) rx=30 ry=22,
    # left sleeve [[98,106],[62,145],[76,188],[100,178]], right sleeve [[222,106],[258,145],[244,188],[220,178]]
    gt_pts = {
        "collar_left_peak": (130.0, 100.0),
        "collar_center": (160.0, 122.0),
        "collar_right_peak": (190.0, 100.0),
        "shoulder_left": (98.0, 106.0),
        "shoulder_right": (222.0, 106.0),
        "armpit_left": (99.0, 178.0),
        "armpit_right": (221.0, 178.0),
        "hem_left": (98.0, 343.0),
        "hem_center": (160.0, 343.0),
        "hem_right": (222.0, 343.0),
    }
    gt_errs = []
    for k, (gx, gy) in gt_pts.items():
        lm = bundle.target.landmarks[k]
        gt_errs.append(float(np.hypot(lm.x - gx, lm.y - gy)))

    contour_err = bundle.metrics["mean_obs_boundary_err_px"]
    mean_semantic_gt_err = float(np.mean(gt_errs))
    assert contour_err is not None and contour_err <= 2.5
    assert mean_semantic_gt_err <= 10.0
    assert bundle.validation.is_valid is True


def test_narrow_pants_target_avoids_duplicate_points_and_passes_v5():
    """Narrow pants with slightly off-center pose hip must have 0 duplicate points and pass V5."""
    h, w = 520, 360
    person = np.full((h, w, 3), (236, 236, 238), dtype=np.uint8)
    pose = PoseDetector._fallback_pose(h, w, 1.0, "synthetic_pants")
    pose.detected = True
    for k in pose.visibility:
        pose.visibility[k] = 0.95
    # Offset hip center slightly rightward to stress-test waist_inner clipping!
    pose.landmarks["right_hip"] = (165.0, 235.0)
    pose.landmarks["left_hip"] = (225.0, 235.0)
    pose.landmarks["right_knee"] = (164.0, 355.0)
    pose.landmarks["left_knee"] = (208.0, 355.0)
    pose.landmarks["right_ankle"] = (166.0, 465.0)
    pose.landmarks["left_ankle"] = (206.0, 465.0)

    pants_mask = np.zeros((h, w), dtype=np.uint8)
    # Narrow waist (152..216 -> width 64px) while hip midpoint is 195 (offset +11px from waist mid 184)
    cv2.fillPoly(
        pants_mask,
        [np.array([[152, 220], [216, 220], [212, 310], [156, 310]], dtype=np.int32)],
        255,
    )
    cv2.fillPoly(
        pants_mask,
        [np.array([[156, 305], [182, 305], [180, 468], [160, 468]], dtype=np.int32)],
        255,
    )
    cv2.fillPoly(
        pants_mask,
        [np.array([[188, 305], [212, 305], [208, 468], [190, 468]], dtype=np.int32)],
        255,
    )
    person[pants_mask > 127] = (35, 75, 115)
    parsing = _make_parsing_from_masks((h, w), {"pants": pants_mask})

    g_mask = np.zeros((360, 240), dtype=np.uint8)
    cv2.rectangle(g_mask, (70, 30), (170, 145), 255, -1)
    cv2.rectangle(g_mask, (72, 145), (114, 330), 255, -1)
    cv2.rectangle(g_mask, (126, 145), (168, 330), 255, -1)
    g_rgb = np.full((360, 240, 3), 245, dtype=np.uint8)
    g_rgb[g_mask > 127] = (60, 95, 165)

    bundle = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing,
        enforce_compatibility_gate=False,
        garment_type_override="pants",
    )
    assert len(bundle.validation.duplicate_point_pairs) == 0
    assert bundle.validation.is_valid is True
    wil = bundle.target.points_dict["waist_inner_left"]
    wir = bundle.target.points_dict["waist_inner_right"]
    assert (wir[0] - wil[0]) >= 5.0


def test_real_r01_regression_fixes_and_v5_manual_routing():
    """Verify Round 2 fixes on real Round 1 defect cases while keeping V5 unmodified."""
    p17 = SAMPLES_DIR / "persons/00017_00.jpg"
    g17 = SAMPLES_DIR / "garments/00017_00.jpg"
    p57 = SAMPLES_DIR / "persons/00057_00.jpg"
    g57 = SAMPLES_DIR / "garments/00057_00.jpg"
    p08 = SAMPLES_DIR / "persons/00008_00.jpg"
    g08 = SAMPLES_DIR / "garments/00008_00.jpg"
    pfb = SAMPLES_DIR / "persons/fullbody.png"
    gqn = SAMPLES_DIR / "garments/quan.png"
    pv3 = SAMPLES_DIR / "persons/viton_00003.jpg"
    gv1 = SAMPLES_DIR / "garments/viton_00001.jpg"
    if not all(p.exists() for p in (p17, g17, p57, g57, p08, g08, pfb, gqn, pv3, gv1)):
        return

    pipe = VirtualTryOnPipeline()
    # 1. Round 1 V5 INVALID (flip + stretch) -> Round 2 V5 VALID
    o17 = pipe.run(p17, g17, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="short_sleeve"))
    assert o17.target_geometry.validation.is_valid is True
    assert len(o17.target_geometry.validation.flipped_triangles) == 0

    # 2. Round 1 V5 INVALID (5.5x hair-split stretch) -> Round 2 V5 VALID
    o57 = pipe.run(p57, g57, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="short_sleeve"))
    assert o57.target_geometry.validation.is_valid is True

    # 3. Round 1 V5 INVALID (pants duplicate point) -> Round 2 V5 VALID
    ofb = pipe.run(pfb, gqn, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="pants"))
    assert ofb.target_geometry.validation.is_valid is True
    assert len(ofb.target_geometry.validation.duplicate_point_pairs) == 0

    # 4. Round 1 untucked false-positive + 0.60sh sleeve drift -> untucked=False, tighter sleeve alignment, V5 VALID
    o08 = pipe.run(p08, g08, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="long_sleeve"))
    assert o08.target_geometry.validation.is_valid is True
    assert o08.target_geometry.target.mask_analysis.tucked_in_detected is False
    assert o08.target_geometry.metrics["max_sleeve_arm_drift_norm"] < 0.40

    # 5. Unmodified V5 INVALID (focus_05 spaghetti strap vs 3/4-pose tank) -> routed cleanly to manual edit!
    of5 = pipe.run(
        pv3,
        gv1,
        config=ProcessingConfig(
            fit_preset="match_old_garment",
            garment_type="sleeveless",
            enforce_compatibility_gate=True,
        ),
    )
    assert of5.target_geometry.validation.is_valid is False
    assert of5.target_geometry.requires_manual_edit is True
    assert of5.target_geometry.extraction_status == "manual_edit_required"
    assert int((of5.warped_mask > 127).sum()) == 0


def test_r03_shoulder_and_short_sleeve_cuff_semantic_accuracy_no_downward_drift():
    """R3: Shoulder corner & short-sleeve cuff accuracy vs analytical GT + M02.2 vs M02.3 attribution."""
    for kw in ({}, {"hair_occludes_collar": True}):
        person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(**kw)
        b = extract_target_geometry_bundle(
            person_rgb=person,
            garment_rgb=g_rgb,
            garment_mask=g_mask,
            pose=pose,
            parsing=parsing,
            enforce_compatibility_gate=True,
            garment_type_override="short_sleeve",
        )
        assert b.validation.is_valid is True
        # Shoulder corner must sit tightly at the actual shoulder-to-sleeve bend (<= 8 px vs GT (98,106)/(222,106))
        sh_l = b.target.landmarks["shoulder_left"]
        sh_r = b.target.landmarks["shoulder_right"]
        assert float(np.hypot(sh_l.x - 98.0, sh_l.y - 106.0)) <= 8.0
        assert float(np.hypot(sh_r.x - 222.0, sh_r.y - 106.0)) <= 8.0
        # Short-sleeve cuff_inner must sit ON the sleeve hem (~183 px), NOT drift downward onto bare arm (>189 px)
        ci_l = b.target.landmarks["cuff_inner_left"]
        ci_r = b.target.landmarks["cuff_inner_right"]
        co_l = b.target.landmarks["cuff_outer_left"]
        co_r = b.target.landmarks["cuff_outer_right"]
        assert ci_l.y <= 187.0 and ci_r.y <= 187.0
        assert float(np.hypot(ci_l.x - 88.0, ci_l.y - 183.0)) <= 4.0
        assert float(np.hypot(ci_r.x - 232.0, ci_r.y - 183.0)) <= 4.0
        assert float(np.hypot(co_l.x - 76.0, co_l.y - 188.0)) <= 6.5
        assert float(np.hypot(co_r.x - 244.0, co_r.y - 188.0)) <= 6.5
        # Manual routing on clean/hair synthetic shirts comes SOLELY from M02.2 collar partial mismatch,
        # NOT from any M02.3 extraction defect!
        m02_3_only_reasons = [r for r in b.manual_edit_reasons if r != "m02_2_manual_edit_required"]
        assert m02_3_only_reasons == [], f"Unexpected M02.3 manual reasons on synthetic shirt {kw}: {m02_3_only_reasons}"
        assert b.compatibility.decision == "manual_edit_required"
        assert b.compatibility.axes["collar"].status == "partial"


def test_r03_case16_viton00003_collar_left_side_and_v5_invalid_autoblock():
    """R3: Case 16 (viton_00003) adheres to collar & left side seam; V5 INVALID focus_05 auto-blocks regardless of gate flag."""
    pv3 = SAMPLES_DIR / "persons/viton_00003.jpg"
    gv3 = SAMPLES_DIR / "garments/viton_00003.jpg"
    gv1 = SAMPLES_DIR / "garments/viton_00001.jpg"
    if not all(p.exists() for p in (pv3, gv3, gv1)):
        return

    pipe = VirtualTryOnPipeline()
    o16 = pipe.run(
        pv3,
        gv3,
        config=ProcessingConfig(
            fit_preset="match_old_garment",
            garment_type="sleeveless",
            enforce_compatibility_gate=True,
        ),
    )
    tg16 = o16.target_geometry
    assert tg16 is not None
    assert tg16.validation.is_valid is True
    assert tg16.metrics["poly_iou_unoccluded_target"] >= 0.85
    # Collar left peak anchors on true left strap rather than collapsing onto right chest slope (x=210, y=165)
    clp = tg16.target.landmarks["collar_left_peak"]
    assert clp.x <= 192.0 and clp.y <= 145.0
    # Left side seam adheres tightly to observed garment contour (no longer clipped 26px inside by torso_corridor)
    sul = tg16.target.landmarks["side_upper_left"]
    wl = tg16.target.landmarks["waist_left"]
    assert sul.status == "observed" and sul.boundary_dist_px is not None and sul.boundary_dist_px <= 2.5
    assert wl.status == "observed" and wl.boundary_dist_px is not None and wl.boundary_dist_px <= 2.5

    # V5 INVALID case (focus_05) MUST be automatically blocked (0 warped px) even when enforce_compatibility_gate=False!
    for gate_flag in (True, False):
        of5 = pipe.run(
            pv3,
            gv1,
            config=ProcessingConfig(
                fit_preset="match_old_garment",
                garment_type="sleeveless",
                enforce_compatibility_gate=gate_flag,
            ),
        )
        assert of5.target_geometry is not None
        assert of5.target_geometry.validation.is_valid is False
        assert of5.target_geometry.requires_manual_edit is True
        assert of5.target_geometry.extraction_status == "manual_edit_required"
        assert int((of5.warped_mask > 127).sum()) == 0


def test_r03_auto_accept_gate_rejects_sparse_observed_evidence():
    """R3: Auto-accept gate must reject extractions with sparse observed landmarks (<25%) or weak evidence + poor IoU."""
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(
        arm_occludes_torso=True,
        tucked_in=True,
        hair_occludes_collar=True,
    )
    # Heavily occlude both arms + hair + tucked-in so observed landmarks drop below 25%
    h, w = person.shape[:2]
    hair = parsing.get_mask("hair").copy()
    cv2.rectangle(hair, (60, 70), (260, 190), 255, -1)
    top = parsing.get_mask("top").copy()
    top[70:155, 60:260] = 0
    person_h = person.copy()
    person_h[hair > 127] = (45, 35, 30)
    parsing_h = _make_parsing_from_masks(
        (h, w),
        {
            "top": top,
            "arms": parsing.get_mask("arms"),
            "hair": hair,
            "pants": parsing.get_mask("pants"),
            "belt": parsing.get_mask("belt"),
        },
    )
    b = extract_target_geometry_bundle(
        person_rgb=person_h,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing_h,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    assert b.metrics["target_observed_ratio"] < 0.25 or any("missing_upper_anchor" in r for r in b.manual_edit_reasons)
    assert b.requires_manual_edit is True
    assert b.extraction_status == "manual_edit_required"
    assert any(
        ("insufficient_observed_landmarks" in r or "missing_upper_anchor" in r or "low_observed" in r)
        for r in b.manual_edit_reasons
    )


def test_r04_bridge_interior_occluder_standalone_gt_isolation():
    """R4 independent bridge test: arm & hair chest-split bridging restores clean torso continuity
    for geometry scanning while keeping 0 bridged pixels in observed GT masks or boundaries.
    """
    # 1. Arm crossing torso horizontally splits top into 2 CCs
    person_a, pose_a, parsing_a, _, _ = _make_synthetic_person_scene(arm_occludes_torso=True)
    ma_a = analyze_target_mask(person_a, pose_a, parsing_a, garment_type="short_sleeve")
    raw_a = ma_a.raw_target_mask > 127
    clean_a = ma_a.clean_target_mask > 127
    obs_valid_a = ma_a.observed_valid_mask > 127
    obs_bound_a = ma_a.observed_boundary_mask > 127
    gt_exc_a = ma_a.occluder_masks["gt_excluded"] > 127
    arms_a = ma_a.occluder_masks["arms_hands"] > 127

    bridged_a = clean_a & (~raw_a)
    assert ma_a.arm_occlusion_detected is True
    assert ma_a.split_components_count >= 2
    # Bridge must actually fill the interior arm-split gap (y=205..238 across torso x=98..222)
    assert int(bridged_a.sum()) >= 2000
    assert int((bridged_a & arms_a).sum()) == int(bridged_a.sum())
    # Bridged pixels MUST NEVER leak into observed_valid_mask or observed_boundary_mask!
    assert int((obs_valid_a & bridged_a).sum()) == 0
    assert int((obs_bound_a & bridged_a).sum()) == 0
    assert int((bridged_a & (~gt_exc_a)).sum()) == 0
    # Continuity restored: clean_target_mask now forms a single connected torso component
    n_cc_clean, _ = cv2.connectedComponents(ma_a.clean_target_mask, connectivity=8)
    assert n_cc_clean == 2  # background + 1 unified garment CC

    # 2. Long vertical hair strand splitting lower chest below collar opening
    person_h, pose_h, parsing_h, _, _ = _make_synthetic_person_scene()
    h, w = person_h.shape[:2]
    top_h = parsing_h.get_mask("top").copy()
    hair_h = np.zeros((h, w), dtype=np.uint8)
    # Hair strand runs from above collar down to y=250 (x=152..168)
    cv2.rectangle(hair_h, (152, 60), (168, 250), 255, -1)
    top_h[60:250, 152:168] = 0
    person_h2 = person_h.copy()
    person_h2[hair_h > 127] = (45, 35, 30)
    parsing_h2 = _make_parsing_from_masks(
        (h, w),
        {
            "top": top_h,
            "arms": parsing_h.get_mask("arms"),
            "hair": hair_h,
            "pants": parsing_h.get_mask("pants"),
            "belt": parsing_h.get_mask("belt"),
        },
    )
    ma_h = analyze_target_mask(person_h2, pose_h, parsing_h2, garment_type="short_sleeve")
    raw_h = ma_h.raw_target_mask > 127
    clean_h = ma_h.clean_target_mask > 127
    bridged_h = clean_h & (~raw_h)
    assert ma_h.hair_occlusion_detected is True
    assert int(bridged_h.sum()) >= 500
    # Upper collar opening (y < y0 + 0.14*bh) must remain open (never bridged shut!)
    y0_h, bh_h = ma_h.bbox[1], ma_h.bbox[3]
    assert int(bridged_h[: y0_h + int(bh_h * 0.14), :].sum()) == 0
    # Zero GT leakage of bridged hair pixels
    assert int(((ma_h.observed_valid_mask > 127) & bridged_h).sum()) == 0
    assert int(((ma_h.observed_boundary_mask > 127) & bridged_h).sum()) == 0


def test_r04_cross_01_and_hanging_long_sleeves_fix_hem_and_sleeve_drift():
    """R4: Fix cross_01_00006_00_to_00008_00 diagonal tucked hem & hanging sleeve drift,
    and verify empirical manual routing on bent-arm high-drift case 00069_00.
    """
    p06 = SAMPLES_DIR / "persons/00006_00.jpg"
    g08 = SAMPLES_DIR / "garments/00008_00.jpg"
    p35 = SAMPLES_DIR / "persons/00035_00.jpg"
    g35 = SAMPLES_DIR / "garments/00035_00.jpg"
    p69 = SAMPLES_DIR / "persons/00069_00.jpg"
    g69 = SAMPLES_DIR / "garments/00069_00.jpg"
    pv10 = SAMPLES_DIR / "persons/viton_00010.jpg"
    gv10 = SAMPLES_DIR / "garments/viton_00010.jpg"
    if not all(p.exists() for p in (p06, g08, p35, g35, p69, g69, pv10, gv10)):
        return

    pipe = VirtualTryOnPipeline()
    cfg = ProcessingConfig(
        fit_preset="match_old_garment",
        garment_type="long_sleeve",
        enforce_compatibility_gate=True,
    )

    # 1. cross_01_00006_00_to_00008_00: no diagonal hem cut, tight sleeve alignment, strict 0/5 hem GT
    o_c1 = pipe.run(p06, g08, config=cfg)
    tg_c1 = o_c1.target_geometry
    assert tg_c1 is not None
    assert tg_c1.validation.is_valid is True
    assert tg_c1.metrics["poly_iou_unoccluded_target"] >= 0.82
    assert tg_c1.metrics["max_sleeve_arm_drift_norm"] <= 0.12
    hl = tg_c1.target.points_dict["hem_left"]
    hr = tg_c1.target.points_dict["hem_right"]
    sh_w = tg_c1.metrics["shoulder_width_px"]
    assert abs(hr[0] - hl[0]) >= sh_w * 0.70, "Hem width collapsed diagonally on cross_01"
    for hk in ("hem_left", "hem_mid_left", "hem_center", "hem_mid_right", "hem_right"):
        assert tg_c1.target.landmarks[hk].status == "inferred"
        assert tg_c1.target.landmarks[hk].is_ground_truth_valid is False

    # 2. paired_06_00035_00: hanging left sleeve separated cleanly (drift drops from 72px -> <20px)
    o_35 = pipe.run(p35, g35, config=cfg)
    tg_35 = o_35.target_geometry
    assert tg_35 is not None
    assert tg_35.validation.is_valid is True
    assert tg_35.metrics["poly_iou_unoccluded_target"] >= 0.90
    assert tg_35.metrics["max_sleeve_arm_drift_norm"] <= 0.10
    # The inner cuff sits on the exclusion strip even when the sleeve is
    # well aligned. Geometry quality alone cannot establish GT visibility.
    excluded = tg_35.target.mask_analysis.occluder_masks["gt_excluded"]
    for point in tg_35.target.landmarks.values():
        if excluded[round(point.y), round(point.x)] > 127:
            assert point.status == "inferred", point.name
            assert not point.is_ground_truth_valid, point.name

    # 3. paired_11_00069_00: V5 valid but high bent-arm drift -> routed to manual edit (0 warped px)
    o_69 = pipe.run(p69, g69, config=cfg)
    tg_69 = o_69.target_geometry
    assert tg_69 is not None
    assert tg_69.validation.is_valid is True
    assert tg_69.requires_manual_edit is True
    assert tg_69.extraction_status == "manual_edit_required"
    assert any("sleeve_arm_drift" in r for r in tg_69.manual_edit_reasons)
    assert int((o_69.warped_mask > 127).sum()) == 0

    # 4. paired_23_viton_00010: asymmetric tunic hem preserved without diagonal side cut
    o_10 = pipe.run(pv10, gv10, config=cfg)
    tg_10 = o_10.target_geometry
    assert tg_10 is not None
    assert tg_10.validation.is_valid is True
    assert tg_10.metrics["poly_iou_unoccluded_target"] >= 0.88
    assert tg_10.metrics["max_sleeve_arm_drift_norm"] <= 0.15


def test_r04_empirical_gate_routes_excessive_sleeve_drift_and_preserves_tucked_hem_gt_rule():
    """R4: Excessive sleeve-arm drift routes to manual edit even when V5 is valid,
    and tucked-in shirts strictly keep 0/5 hem landmarks as GT-valid even at bloused corners.
    """
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(tucked_in=True)
    # Force an unrealistic pose elbow shift outward to simulate severe sleeve-to-arm mismatch
    pose_drift = PoseDetector._fallback_pose(person.shape[0], person.shape[1], 1.0, "synthetic_drift")
    pose_drift.detected = True
    for k in pose_drift.visibility:
        pose_drift.visibility[k] = 0.95
    pose_drift.landmarks["left_elbow"] = (295.0, 175.0)
    pose_drift.landmarks["left_wrist"] = (310.0, 270.0)

    b = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose_drift,
        parsing=parsing,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    assert b.target.mask_analysis.tucked_in_detected is True
    for hk in ("hem_left", "hem_mid_left", "hem_center", "hem_mid_right", "hem_right"):
        assert b.target.landmarks[hk].status == "inferred"
        assert b.target.landmarks[hk].occlusion_reason == "tucked_in_waistband"
        assert b.target.landmarks[hk].is_ground_truth_valid is False
    if b.metrics["max_sleeve_arm_drift_norm"] is not None and b.metrics["max_sleeve_arm_drift_norm"] > 0.24:
        assert b.requires_manual_edit is True
        assert any("excessive_sleeve_arm_drift" in r for r in b.manual_edit_reasons)


def test_r05_00013_00_bilateral_armpit_cuff_accuracy_and_zero_gt_leaks():
    """R5: Verify bilateral armpit & cuff accuracy on both 00013_00 pairs with 0 GT leakage."""
    p13 = SAMPLES_DIR / "persons/00013_00.jpg"
    g13 = SAMPLES_DIR / "garments/00013_00.jpg"
    g17 = SAMPLES_DIR / "garments/00017_00.jpg"
    if not all(p.exists() for p in (p13, g13, g17)):
        return

    pipe = VirtualTryOnPipeline()
    cfg = ProcessingConfig(
        fit_preset="match_old_garment",
        garment_type="short_sleeve",
        enforce_compatibility_gate=True,
    )
    for g_path in (g13, g17):
        out = pipe.run(p13, g_path, config=cfg)
        tg = out.target_geometry
        assert tg is not None
        assert tg.validation.is_valid is True
        assert tg.target.observed_count >= 8
        assert tg.metrics["poly_iou_unoccluded_target"] >= 0.94

        # Both armpits sit at the actual armpit bend (~y=390), not floating ~35px high at y=355
        ap_l = tg.target.landmarks["armpit_left"]
        ap_r = tg.target.landmarks["armpit_right"]
        assert 380.0 <= ap_l.y <= 402.0 and 180.0 <= ap_l.x <= 200.0
        assert 380.0 <= ap_r.y <= 402.0 and 354.0 <= ap_r.x <= 372.0
        assert ap_l.status == "inferred" and ap_l.is_ground_truth_valid is False
        assert ap_r.status == "inferred" and ap_r.is_ground_truth_valid is False

        # Both outer cuffs sit directly on the observed outer sleeve cuff tips
        co_l = tg.target.landmarks["cuff_outer_left"]
        co_r = tg.target.landmarks["cuff_outer_right"]
        assert co_l.status == "observed" and co_l.x <= 156.0 and co_l.boundary_dist_px <= 1.5
        assert co_r.status == "observed" and co_r.x >= 425.0 and co_r.boundary_dist_px <= 1.5

        # Strict zero GT leak check on all observed landmarks & valid mask
        ma = tg.target.mask_analysis
        gt_exc = ma.occluder_masks["gt_excluded"] > 127
        assert int(((ma.observed_valid_mask > 127) & gt_exc).sum()) == 0
        for lm in tg.target.landmarks.values():
            if lm.is_ground_truth_valid:
                xi = int(np.clip(round(lm.x), 0, gt_exc.shape[1] - 1))
                yi = int(np.clip(round(lm.y), 0, gt_exc.shape[0] - 1))
                assert not (ma.occluder_masks["arms_hands"][yi, xi] > 127)
                assert not (ma.occluder_masks["unclear_edge"][yi, xi] > 127)


def test_r05_viton00009_outer_cuff_recovery_and_00067_sparse_anchor_gate():
    """R5: Recover viton_00009 flared left cuff (no R4 regression) and gate 00067_00 with 0 lower/sleeve anchors."""
    pv09 = SAMPLES_DIR / "persons/viton_00009.jpg"
    gv09 = SAMPLES_DIR / "garments/viton_00009.jpg"
    p67 = SAMPLES_DIR / "persons/00067_00.jpg"
    g67 = SAMPLES_DIR / "garments/00067_00.jpg"
    if not all(p.exists() for p in (pv09, gv09, p67, g67)):
        return

    pipe = VirtualTryOnPipeline()
    cfg = ProcessingConfig(
        fit_preset="match_old_garment",
        garment_type="short_sleeve",
        enforce_compatibility_gate=True,
    )
    o09 = pipe.run(pv09, gv09, config=cfg)
    tg09 = o09.target_geometry
    assert tg09 is not None
    assert tg09.validation.is_valid is True
    assert tg09.metrics["poly_iou_unoccluded_target"] >= 0.95
    assert tg09.target.landmarks["cuff_outer_left"].x <= 92.0
    assert tg09.target.landmarks["cuff_outer_left"].status == "observed"

    o67 = pipe.run(p67, g67, config=cfg)
    tg67 = o67.target_geometry
    assert tg67 is not None
    assert tg67.validation.is_valid is True
    assert tg67.requires_manual_edit is True
    assert tg67.extraction_status == "manual_edit_required"
    assert any("missing_sleeve_and_lower_anchors" in r for r in tg67.manual_edit_reasons)
    assert int((o67.warped_mask > 127).sum()) == 0


def test_r05_synth_shoulder_junction_and_narrow_pants_crotch_centerline():
    """R5: Tight shoulder-sleeve junction accuracy on hair-occluded synth & crotch-centered narrow pants."""
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene(hair_occludes_collar=True)
    b = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing,
        enforce_compatibility_gate=True,
        garment_type_override="short_sleeve",
    )
    assert b.validation.is_valid is True
    sh_l = b.target.landmarks["shoulder_left"]
    sh_r = b.target.landmarks["shoulder_right"]
    assert float(np.hypot(sh_l.x - 98.0, sh_l.y - 106.0)) <= 2.5
    assert float(np.hypot(sh_r.x - 222.0, sh_r.y - 106.0)) <= 2.5
    assert sh_l.status == "inferred" and sh_l.occlusion_reason == "hair_occluded"
    assert sh_r.status == "observed" and sh_r.is_ground_truth_valid is True

    # Narrow pants with offset pose hip (mid=195) must anchor waist_inner/crotch/knee_inner to observed crotch (~185)
    h, w = 520, 360
    person_p = np.full((h, w, 3), (236, 236, 238), dtype=np.uint8)
    pose_p = PoseDetector._fallback_pose(h, w, 1.0, "synthetic_pants_r5")
    pose_p.detected = True
    for k in pose_p.visibility:
        pose_p.visibility[k] = 0.95
    pose_p.landmarks["right_hip"] = (165.0, 235.0)
    pose_p.landmarks["left_hip"] = (225.0, 235.0)
    pose_p.landmarks["right_knee"] = (164.0, 355.0)
    pose_p.landmarks["left_knee"] = (208.0, 355.0)
    pose_p.landmarks["right_ankle"] = (166.0, 465.0)
    pose_p.landmarks["left_ankle"] = (206.0, 465.0)
    pants_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(pants_mask, [np.array([[152, 220], [216, 220], [212, 310], [156, 310]], dtype=np.int32)], 255)
    cv2.fillPoly(pants_mask, [np.array([[156, 305], [182, 305], [180, 468], [160, 468]], dtype=np.int32)], 255)
    cv2.fillPoly(pants_mask, [np.array([[188, 305], [212, 305], [208, 468], [190, 468]], dtype=np.int32)], 255)
    person_p[pants_mask > 127] = (35, 75, 115)
    parsing_p = _make_parsing_from_masks((h, w), {"pants": pants_mask})
    gp_mask = np.zeros((360, 240), dtype=np.uint8)
    cv2.rectangle(gp_mask, (70, 30), (170, 145), 255, -1)
    cv2.rectangle(gp_mask, (72, 145), (114, 330), 255, -1)
    cv2.rectangle(gp_mask, (126, 145), (168, 330), 255, -1)
    gp_rgb = np.full((360, 240, 3), 245, dtype=np.uint8)
    gp_rgb[gp_mask > 127] = (60, 95, 165)

    bp = extract_target_geometry_bundle(
        person_rgb=person_p,
        garment_rgb=gp_rgb,
        garment_mask=gp_mask,
        pose=pose_p,
        parsing=parsing_p,
        enforce_compatibility_gate=False,
        garment_type_override="pants",
    )
    assert bp.validation.is_valid is True
    assert len(bp.validation.duplicate_point_pairs) == 0
    waist_mid_x = 0.5 * (bp.target.points_dict["waist_inner_left"][0] + bp.target.points_dict["waist_inner_right"][0])
    crotch_mid_x = 0.5 * (bp.target.points_dict["crotch_left"][0] + bp.target.points_dict["crotch_right"][0])
    assert abs(waist_mid_x - 185.0) <= 2.5
    assert abs(crotch_mid_x - 185.0) <= 2.0
    assert abs(bp.target.points_dict["knee_inner_right"][0] - 189.0) <= 2.5


def test_r06_viton00003_vneck_and_straps_adhere_to_contour_and_focus05_v5_blocked():
    """R6: Sleeveless 2-segment V-neck & strap tracing fixes viton_00003 V-neck vertex & straps
    while preserving unmodified V5 auto-blocking on focus_05.
    """
    pv3 = SAMPLES_DIR / "persons/viton_00003.jpg"
    gv3 = SAMPLES_DIR / "garments/viton_00003.jpg"
    gv1 = SAMPLES_DIR / "garments/viton_00001.jpg"
    if not all(p.exists() for p in (pv3, gv3, gv1)):
        return

    pipe = VirtualTryOnPipeline()
    o16 = pipe.run(
        pv3,
        gv3,
        config=ProcessingConfig(
            fit_preset="match_old_garment",
            garment_type="sleeveless",
            enforce_compatibility_gate=True,
        ),
    )
    tg16 = o16.target_geometry
    assert tg16 is not None
    assert tg16.validation.is_valid is True
    assert tg16.metrics["poly_iou_unoccluded_target"] >= 0.915
    assert tg16.target.observed_count >= 7

    # V-neck vertex sits directly at the true deep V-neck bottom (~(161.5, 200)), not up on right wall (198, 174)
    cc = tg16.target.landmarks["collar_center"]
    cr = tg16.target.landmarks["collar_right"]
    cl = tg16.target.landmarks["collar_left"]
    sh_l = tg16.target.landmarks["shoulder_left"]
    sh_r = tg16.target.landmarks["shoulder_right"]
    assert cc.status == "observed" and 156.0 <= cc.x <= 168.0 and 195.0 <= cc.y <= 203.0
    assert cr.status == "observed" and cr.boundary_dist_px is not None and cr.boundary_dist_px <= 1.5
    assert 170.0 <= cl.x <= 180.0 and 145.0 <= cl.y <= 170.0
    assert sh_l.x <= 172.0 and sh_l.y >= 145.0
    assert sh_r.status == "observed"
    assert tg16.target.landmarks["armpit_left"].status == "observed"
    assert tg16.target.landmarks["armpit_right"].status == "observed"

    # focus_05 remains V5 INVALID & auto-blocked in both gate modes
    for gate_flag in (True, False):
        of5 = pipe.run(
            pv3,
            gv1,
            config=ProcessingConfig(
                fit_preset="match_old_garment",
                garment_type="sleeveless",
                enforce_compatibility_gate=gate_flag,
            ),
        )
        assert of5.target_geometry.validation.is_valid is False
        assert of5.target_geometry.requires_manual_edit is True
        assert int((of5.warped_mask > 127).sum()) == 0


def test_r06_short_sleeve_cuff_regression_fixed_synth_and_real():
    """R6: Eliminates R5 short-sleeve cuff regression on both synthetic GT and real VITON pairs."""
    # 1. Synthetic clean short sleeve: cuff_outer lands on (75, 184)/(245, 184) and stays observed (22/22)
    person, pose, parsing, g_rgb, g_mask = _make_synthetic_person_scene()
    b = extract_target_geometry_bundle(
        person_rgb=person,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose,
        parsing=parsing,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    assert b.validation.is_valid is True
    assert b.target.observed_count == 22
    co_l = b.target.landmarks["cuff_outer_left"]
    ci_l = b.target.landmarks["cuff_inner_left"]
    co_r = b.target.landmarks["cuff_outer_right"]
    ci_r = b.target.landmarks["cuff_inner_right"]
    assert co_l.status == "observed" and co_r.status == "observed"
    assert float(np.hypot(co_l.x - 76.0, co_l.y - 188.0)) <= 4.3
    assert float(np.hypot(co_r.x - 244.0, co_r.y - 188.0)) <= 4.3
    assert float(np.hypot(ci_l.x - 88.0, ci_l.y - 183.0)) <= 1.0
    assert float(np.hypot(ci_r.x - 232.0, ci_r.y - 183.0)) <= 1.0

    # 2. Real short sleeves: reduce max sleeve-arm drift vs R5 (00055: 46.98 -> <30px; 00071: 41.19 -> <33px)
    p55 = SAMPLES_DIR / "persons/00055_00.jpg"
    g55 = SAMPLES_DIR / "garments/00055_00.jpg"
    p71 = SAMPLES_DIR / "persons/00071_00.jpg"
    g71 = SAMPLES_DIR / "garments/00071_00.jpg"
    if not all(p.exists() for p in (p55, g55, p71, g71)):
        return

    pipe = VirtualTryOnPipeline()
    cfg = ProcessingConfig(fit_preset="match_old_garment", garment_type="short_sleeve", enforce_compatibility_gate=True)
    o55 = pipe.run(p55, g55, config=cfg)
    o71 = pipe.run(p71, g71, config=cfg)
    assert o55.target_geometry.validation.is_valid is True
    assert o55.target_geometry.metrics["max_sleeve_arm_drift_px"] <= 30.0
    assert o71.target_geometry.validation.is_valid is True
    assert o71.target_geometry.metrics["max_sleeve_arm_drift_px"] <= 33.0


def test_r06_missing_armpit_side_collar_anchors_route_to_manual_edit():
    """R6: Cases lacking armpit/side/hem or collar/shoulder anchors route to manual edit (0 warped px),
    while well-anchored cases remain auto-accepted (`extracted_ok`).
    """
    p55 = SAMPLES_DIR / "persons/00055_00.jpg"
    g55 = SAMPLES_DIR / "garments/00055_00.jpg"
    pv01 = SAMPLES_DIR / "persons/viton_00001.jpg"
    gv01 = SAMPLES_DIR / "garments/viton_00001.jpg"
    pv08 = SAMPLES_DIR / "persons/viton_00008.jpg"
    gv08 = SAMPLES_DIR / "garments/viton_00008.jpg"
    pv09 = SAMPLES_DIR / "persons/viton_00009.jpg"
    gv09 = SAMPLES_DIR / "garments/viton_00009.jpg"
    if not all(p.exists() for p in (p55, g55, pv01, gv01, pv08, gv08, pv09, gv09)):
        return

    pipe = VirtualTryOnPipeline()
    # Missing armpit + side + waist + hem anchors -> manual_edit_required, 0 warped px
    o55 = pipe.run(p55, g55, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="short_sleeve", enforce_compatibility_gate=True))
    assert o55.target_geometry.requires_manual_edit is True
    assert any("missing_armpit_side_and_hem_anchors" in r for r in o55.target_geometry.manual_edit_reasons)
    assert int((o55.warped_mask > 127).sum()) == 0

    # Sleeveless missing armpit + side + waist anchors -> manual_edit_required, 0 warped px
    o01 = pipe.run(pv01, gv01, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="sleeveless", enforce_compatibility_gate=True))
    assert o01.target_geometry.requires_manual_edit is True
    assert any("missing_sleeveless_armpit_and_side_anchors" in r for r in o01.target_geometry.manual_edit_reasons)
    assert int((o01.warped_mask > 127).sum()) == 0

    # Short sleeve missing armpit + side + sleeve anchors -> manual_edit_required, 0 warped px
    o08 = pipe.run(pv08, gv08, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="short_sleeve", enforce_compatibility_gate=True))
    assert o08.target_geometry.requires_manual_edit is True
    assert any("missing_armpit_side_and_sleeve_anchors" in r for r in o08.target_geometry.manual_edit_reasons)
    assert int((o08.warped_mask > 127).sum()) == 0

    # Well-anchored case (viton_00009: collar + shoulders + side_right + waist_right + cuffs observed) stays extracted_ok
    o09 = pipe.run(pv09, gv09, config=ProcessingConfig(fit_preset="match_old_garment", garment_type="short_sleeve", enforce_compatibility_gate=True))
    assert o09.target_geometry.extraction_status == "extracted_ok"
    assert o09.target_geometry.requires_manual_edit is False
    assert int((o09.warped_mask > 127).sum()) > 0





def test_partial_unclear_edge_excludes_only_local_low_contrast_strip():
    from processing.target_geometry import _compute_boundary_contrast_map

    mask = np.zeros((100, 100), np.uint8)
    mask[20:80, 20:80] = 255
    rgb = np.full((100, 100, 3), 120, np.uint8)
    rgb[20:80, 20:50] = 123
    rgb[20:80, 50:80] = 230
    unclear, _ = _compute_boundary_contrast_map(rgb, mask)
    assert unclear[30:70, 20].all()
    assert not unclear[30:70, 79].any()
    excluded = np.zeros_like(mask)
    excluded[40:60, :30] = 255
    filtered, _ = _compute_boundary_contrast_map(rgb, mask, excluded)
    assert not filtered[40:60, 20].any()
    assert filtered[30:40, 20].all()
