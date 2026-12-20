"""Targeted unit and regression tests for M02.2:
Garment structure classification and same-category compatibility rules."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import pytest

from config import ProcessingConfig, SAMPLES_DIR
from processing.garment_compatibility import (
    GarmentStructureProfile,
    MAX_PARTIAL_COLLAR_DEPTH_DELTA,
    MIN_COLLAR_CONFIDENCE,
    MIN_OVERALL_CONFIDENCE,
    MIN_PARTIAL_COLLAR_CONFIDENCE,
    MIN_SHOULDER_CONFIDENCE,
    MIN_SLEEVE_CONFIDENCE,
    assess_garment_compatibility,
    classify_product_garment,
    classify_worn_garment,
    evaluate_garment_compatibility,
    visualize_compatibility_diagnostics,
)
from processing.human_parsing import HumanParsingResult
from processing.landmark_matching import ManualAdjustments
from processing.pipeline import VirtualTryOnPipeline
from processing.pose_detection import PoseDetector


def _make_profile(
    *,
    source: str,
    category: str = "top",
    garment_type: str = "short_sleeve",
    sleeve_type: str = "short_sleeve",
    collar_type: str = "round_neck",
    shoulder_structure: str = "regular_shoulder",
    body_structure: str = "standard_torso",
    conf: float = 0.90,
    occlusion_flags: list[str] | None = None,
    metrics: dict | None = None,
) -> GarmentStructureProfile:
    return GarmentStructureProfile(
        source=source,
        category=category,
        garment_type=garment_type,
        sleeve_type=sleeve_type,
        collar_type=collar_type,
        shoulder_structure=shoulder_structure,
        body_structure=body_structure,
        category_confidence=conf,
        sleeve_confidence=conf,
        collar_confidence=conf,
        shoulder_confidence=conf,
        body_confidence=conf,
        overall_confidence=conf,
        occlusion_flags=list(occlusion_flags or []),
        metrics=dict(metrics or {}),
    )


def _synthetic_long_sleeve_mask(h: int = 380, w: int = 320) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((h, w), dtype=np.uint8)
    # Torso
    cv2.rectangle(mask, (95, 50), (225, 310), 255, -1)
    # Round neckline cutout
    cv2.ellipse(mask, (160, 50), (38, 28), 0, 0, 180, 0, -1)
    # Left and right long sleeves separated from torso
    cv2.fillPoly(mask, [np.array([[95, 55], [60, 75], [35, 340], [72, 340], [95, 130]], dtype=np.int32)], 255)
    cv2.fillPoly(mask, [np.array([[225, 55], [260, 75], [285, 340], [248, 340], [225, 130]], dtype=np.int32)], 255)
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    rgb[mask > 127] = (30, 45, 90)
    return rgb, mask


def _synthetic_camisole_vneck_mask(h: int = 380, w: int = 240) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((h, w), dtype=np.uint8)
    # Two thin spaghetti straps
    cv2.rectangle(mask, (52, 20), (62, 115), 255, -1)
    cv2.rectangle(mask, (178, 20), (188, 115), 255, -1)
    # Torso with V-neck
    poly = np.array(
        [[48, 100], [120, 145], [192, 100], [206, 355], [34, 355]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [poly], 255)
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    rgb[mask > 127] = (40, 40, 48)
    return rgb, mask


def _synthetic_pants_mask(h: int = 420, w: int = 300) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.array(
        [
            [80, 30], [220, 30], [220, 120], [190, 160],
            [235, 400], [175, 400], [150, 190], [125, 400],
            [65, 400], [110, 160], [80, 120],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [poly], 255)
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    rgb[mask > 127] = (60, 95, 160)
    return rgb, mask


def _synthetic_skirt_mask(h: int = 400, w: int = 320) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.array([[110, 30], [210, 30], [285, 375], [35, 375]], dtype=np.int32)
    cv2.fillPoly(mask, [poly], 255)
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    rgb[mask > 127] = (25, 25, 30)
    return rgb, mask


def test_synthetic_product_classification_covers_major_structures():
    ls_rgb, ls_mask = _synthetic_long_sleeve_mask()
    ls_prof = classify_product_garment(ls_rgb, ls_mask)
    assert ls_prof.category == "top"
    assert ls_prof.garment_type == "long_sleeve"
    assert ls_prof.sleeve_type == "long_sleeve"
    assert ls_prof.shoulder_structure == "regular_shoulder"
    assert ls_prof.collar_type == "round_neck"

    cam_rgb, cam_mask = _synthetic_camisole_vneck_mask()
    cam_prof = classify_product_garment(cam_rgb, cam_mask)
    assert cam_prof.category == "top"
    assert cam_prof.garment_type == "sleeveless"
    assert cam_prof.sleeve_type == "sleeveless"
    assert cam_prof.shoulder_structure == "spaghetti_strap"
    assert cam_prof.collar_type == "v_neck"

    p_rgb, p_mask = _synthetic_pants_mask()
    p_prof = classify_product_garment(p_rgb, p_mask)
    assert p_prof.category == "bottom"
    assert p_prof.garment_type == "pants"

    s_rgb, s_mask = _synthetic_skirt_mask()
    s_prof = classify_product_garment(s_rgb, s_mask)
    assert s_prof.category == "bottom"
    assert s_prof.garment_type == "skirt"


def test_decision_rules_distinguish_same_category_from_structural_compatibility():
    long_top = _make_profile(
        source="product",
        garment_type="long_sleeve",
        sleeve_type="long_sleeve",
        shoulder_structure="regular_shoulder",
        collar_type="round_neck",
    )
    cami = _make_profile(
        source="person_worn",
        garment_type="sleeveless",
        sleeve_type="sleeveless",
        shoulder_structure="spaghetti_strap",
        collar_type="v_neck",
    )
    dec = evaluate_garment_compatibility(long_top, cami)
    assert dec.same_category is True
    assert dec.structurally_compatible is False
    assert dec.auto_fit_allowed is False
    assert dec.decision == "reject"
    assert dec.axes["sleeve"].status == "incompatible"
    assert dec.axes["shoulder"].status == "incompatible"
    assert len(dec.reasons) > 0

    # Cross-category must set same_category=False and reject
    pants = _make_profile(
        source="product",
        category="bottom",
        garment_type="pants",
        sleeve_type="none",
        collar_type="none",
        shoulder_structure="none",
        body_structure="pants_full",
    )
    cross_dec = evaluate_garment_compatibility(pants, cami)
    assert cross_dec.same_category is False
    assert cross_dec.structurally_compatible is False
    assert cross_dec.decision == "reject"
    assert len(cross_dec.reasons) > 0


def test_low_confidence_or_missing_parsing_requests_manual_edit():
    prod = _make_profile(source="product", conf=0.90)
    low_pers = _make_profile(source="person_worn", conf=0.45)
    dec = evaluate_garment_compatibility(prod, low_pers)
    assert dec.same_category is True
    assert dec.auto_fit_allowed is False
    assert dec.decision == "manual_edit_required"
    assert any("tin cậy" in r.lower() or "thủ công" in r.lower() for r in dec.reasons)

    # Unavailable parsing / fallback pose must also request manual edit
    pose = PoseDetector._fallback_pose(480, 320, 0.0, "unit")
    worn = classify_worn_garment(np.zeros((480, 320, 3), dtype=np.uint8), pose, parsing=None)
    assert worn.category == "unknown"
    assert "parsing_unavailable" in worn.occlusion_flags
    assert "pose_not_detected" in worn.occlusion_flags
    dec2 = evaluate_garment_compatibility(prod, worn)
    assert dec2.decision == "manual_edit_required"
    assert dec2.auto_fit_allowed is False
    assert len(dec2.reasons) > 0


@pytest.fixture(scope="module")
def shared_pipeline() -> VirtualTryOnPipeline:
    return VirtualTryOnPipeline()


def _assess_sample_pair(pipe: VirtualTryOnPipeline, person_name: str, garment_name: str):
    p_path = SAMPLES_DIR / "persons" / person_name
    g_path = SAMPLES_DIR / "garments" / garment_name
    if not p_path.exists() or not g_path.exists():
        pytest.skip(f"Missing sample pair {person_name} / {garment_name}")
    ctx = pipe.prepare_context(p_path, g_path, config=ProcessingConfig())
    dec = assess_garment_compatibility(
        ctx.person_rgb,
        ctx.garment_rgb,
        ctx.refined_mask,
        ctx.pose,
        ctx.human_parsing if ctx.human_parsing.available else None,
        soft_alpha=ctx.soft_alpha,
        segmentation_info=ctx.segmentation_info,
    )
    return ctx, dec


def test_sample_1_and_2_long_sleeve_vs_spaghetti_strap_incompatible(shared_pipeline: VirtualTryOnPipeline):
    # Mẫu 1 (viton_00000: physically 3/4 sleeve -> sleeve_type="three_quarter_sleeve",
    # canonical garment_type="long_sleeve") vs Mẫu 2 (viton_00001: spaghetti-strap camisole)
    ctx_12, dec_12 = _assess_sample_pair(shared_pipeline, "viton_00000.jpg", "viton_00001.jpg")
    assert dec_12.person_profile.garment_type == "long_sleeve"
    assert dec_12.person_profile.sleeve_type == "three_quarter_sleeve"
    assert 1.15 <= dec_12.person_profile.metrics["eff_reach"] <= 1.60
    assert dec_12.product_profile.garment_type == "sleeveless"
    assert dec_12.product_profile.sleeve_type == "sleeveless"
    assert dec_12.product_profile.shoulder_structure == "spaghetti_strap"

    ctx_21, dec_21 = _assess_sample_pair(shared_pipeline, "viton_00001.jpg", "viton_00000.jpg")
    assert dec_21.product_profile.garment_type == "long_sleeve"
    assert dec_21.product_profile.sleeve_type == "three_quarter_sleeve"
    assert 0.60 <= dec_21.product_profile.metrics["sleeve_reach_y"] <= 0.80
    assert dec_21.person_profile.garment_type == "sleeveless"
    assert dec_21.person_profile.sleeve_type == "sleeveless"
    assert dec_21.person_profile.shoulder_structure == "spaghetti_strap"

    for (pname, gname), (ctx, dec) in (
        (("viton_00000.jpg", "viton_00001.jpg"), (ctx_12, dec_12)),
        (("viton_00001.jpg", "viton_00000.jpg"), (ctx_21, dec_21)),
    ):
        assert dec.same_category is True, f"{pname} + {gname} are both tops"
        assert dec.structurally_compatible is False, f"{pname} + {gname} must be structurally incompatible"
        assert dec.auto_fit_allowed is False
        assert dec.decision == "reject"
        assert dec.axes["sleeve"].status == "incompatible"
        assert dec.axes["shoulder"].status == "incompatible"
        assert len(dec.reasons) > 0
        vis = visualize_compatibility_diagnostics(
            ctx.person_rgb, ctx.garment_rgb, ctx.refined_mask, ctx.pose, ctx.human_parsing, dec, case_label=f"{pname}+{gname}"
        )
        assert vis.ndim == 3 and vis.shape[2] == 3


def test_full_long_sleeve_distinction_vs_three_quarter_and_spaghetti_strap(shared_pipeline: VirtualTryOnPipeline):
    # Verify true wrist-length long_sleeve (00006_00.jpg) classifies as sleeve_type="long_sleeve"
    # (distinct from Mẫu 1's 3/4 sleeve) and also rejects against Mẫu 2 (viton_00001.jpg) in both directions.
    _, dec_p = _assess_sample_pair(shared_pipeline, "00006_00.jpg", "viton_00001.jpg")
    assert dec_p.person_profile.garment_type == "long_sleeve"
    assert dec_p.person_profile.sleeve_type == "long_sleeve"
    assert dec_p.person_profile.metrics["eff_reach"] >= 1.80
    assert dec_p.same_category is True
    assert dec_p.structurally_compatible is False
    assert dec_p.decision == "reject"
    assert dec_p.axes["sleeve"].status == "incompatible"
    assert dec_p.axes["shoulder"].status == "incompatible"

    _, dec_g = _assess_sample_pair(shared_pipeline, "viton_00001.jpg", "00006_00.jpg")
    assert dec_g.product_profile.garment_type == "long_sleeve"
    assert dec_g.product_profile.sleeve_type == "long_sleeve"
    assert dec_g.product_profile.metrics["sleeve_reach_y"] >= 0.90
    assert dec_g.same_category is True
    assert dec_g.structurally_compatible is False
    assert dec_g.decision == "reject"
    assert dec_g.axes["sleeve"].status == "incompatible"
    assert dec_g.axes["shoulder"].status == "incompatible"


def test_sample_3_and_2_evaluates_shoulder_and_collar_structure(shared_pipeline: VirtualTryOnPipeline):
    # Mẫu 3 (viton_00002: short-sleeve V-neck regular_shoulder) vs Mẫu 2 (viton_00001: spaghetti-strap V-neck camisole)
    _, dec_3_on_2 = _assess_sample_pair(shared_pipeline, "viton_00001.jpg", "viton_00002.jpg")
    assert dec_3_on_2.same_category is True
    assert dec_3_on_2.structurally_compatible is False
    assert dec_3_on_2.auto_fit_allowed is False
    assert dec_3_on_2.decision == "manual_edit_required"
    assert dec_3_on_2.product_profile.shoulder_structure == "regular_shoulder"
    assert dec_3_on_2.person_profile.shoulder_structure == "spaghetti_strap"
    assert dec_3_on_2.axes["shoulder"].status == "incompatible"
    assert dec_3_on_2.product_profile.collar_type == "v_neck"
    assert dec_3_on_2.person_profile.collar_type == "v_neck"
    assert dec_3_on_2.axes["collar"].status == "compatible"
    assert len(dec_3_on_2.reasons) > 0

    _, dec_2_on_3 = _assess_sample_pair(shared_pipeline, "viton_00002.jpg", "viton_00001.jpg")
    assert dec_2_on_3.same_category is True
    assert dec_2_on_3.structurally_compatible is False
    assert dec_2_on_3.auto_fit_allowed is False
    assert dec_2_on_3.decision == "reject"
    assert dec_2_on_3.product_profile.shoulder_structure == "spaghetti_strap"
    assert dec_2_on_3.person_profile.shoulder_structure == "regular_shoulder"
    assert dec_2_on_3.axes["shoulder"].status == "incompatible"
    assert dec_2_on_3.product_profile.collar_type == "v_neck"
    assert "low_contrast_collar_rgb_refined" in dec_2_on_3.product_profile.occlusion_flags
    assert dec_2_on_3.person_profile.collar_type == "v_neck"
    assert dec_2_on_3.axes["collar"].status == "compatible"
    assert len(dec_2_on_3.reasons) > 0

    # Verify compatibility gate strictly blocks auto-warp in BOTH directions of 3<->2
    p2, g2 = SAMPLES_DIR / "persons" / "viton_00001.jpg", SAMPLES_DIR / "garments" / "viton_00001.jpg"
    p3, g3 = SAMPLES_DIR / "persons" / "viton_00002.jpg", SAMPLES_DIR / "garments" / "viton_00002.jpg"
    out_3_to_2 = shared_pipeline.run(
        p3, g2,
        config=ProcessingConfig(garment_type="sleeveless", enforce_compatibility_gate=True, enable_old_garment_restore=False),
    )
    assert out_3_to_2.compatibility is not None
    assert out_3_to_2.compatibility.decision == "reject"
    assert out_3_to_2.compatibility.auto_fit_allowed is False
    assert int((out_3_to_2.warped_mask > 127).sum()) == 0
    assert np.array_equal(out_3_to_2.result_rgb, out_3_to_2.person_rgb)

    out_2_to_3 = shared_pipeline.run(
        p2, g3,
        config=ProcessingConfig(garment_type="short_sleeve", enforce_compatibility_gate=True, enable_old_garment_restore=False),
    )
    assert out_2_to_3.compatibility is not None
    assert out_2_to_3.compatibility.decision == "manual_edit_required"
    assert out_2_to_3.compatibility.auto_fit_allowed is False
    assert int((out_2_to_3.warped_mask > 127).sum()) == 0
    assert np.array_equal(out_2_to_3.result_rgb, out_2_to_3.person_rgb)


def test_sample_compatible_and_cross_category_cases(shared_pipeline: VirtualTryOnPipeline):
    # Same-category structurally compatible pairs -> auto_fit
    for pname, gname in (
        ("viton_00000.jpg", "viton_00000.jpg"),
        ("viton_00001.jpg", "viton_00001.jpg"),
        ("viton_00002.jpg", "viton_00002.jpg"),
        ("00006_00.jpg", "00008_00.jpg"),
        ("00013_00.jpg", "00055_00.jpg"),
        ("fullbody.png", "quan.png"),
    ):
        _, dec = _assess_sample_pair(shared_pipeline, pname, gname)
        assert dec.same_category is True, f"Expected same_category=True for {pname}+{gname}"
        assert dec.structurally_compatible is True, f"Expected compatible for {pname}+{gname}: {dec.reasons}"
        assert dec.decision == "auto_fit", f"Expected auto_fit for {pname}+{gname}, got {dec.decision}: {dec.reasons}"

    # Cross-category -> same_category=False, reject
    for pname, gname in (("fullbody.png", "dam.png"), ("00013_00.jpg", "dam.png")):
        _, dec = _assess_sample_pair(shared_pipeline, pname, gname)
        assert dec.same_category is False
        assert dec.decision == "reject"

    # Half-body cropped person wearing jeans + full pants product -> rejected due to missing lower-body coverage
    _, dec_crop = _assess_sample_pair(shared_pipeline, "00013_00.jpg", "quan.png")
    assert dec_crop.same_category is True
    assert dec_crop.structurally_compatible is False
    assert dec_crop.decision == "reject"
    assert len(dec_crop.reasons) > 0

    # Same category (bottom) but pants vs skirt -> structurally incompatible reject
    _, dec_skirt = _assess_sample_pair(shared_pipeline, "fullbody.png", "vay.png")
    assert dec_skirt.same_category is True
    assert dec_skirt.structurally_compatible is False
    assert dec_skirt.decision == "reject"


def test_pipeline_compatibility_gate_and_manual_override_preserved(shared_pipeline: VirtualTryOnPipeline):
    p_path = SAMPLES_DIR / "persons" / "viton_00000.jpg"
    g_path = SAMPLES_DIR / "garments" / "viton_00001.jpg"
    if not p_path.exists() or not g_path.exists():
        pytest.skip("Missing viton_00000 / viton_00001")

    cfg_gate = ProcessingConfig(
        garment_type="sleeveless",
        enforce_compatibility_gate=True,
        enable_old_garment_restore=False,
    )
    out_auto = shared_pipeline.run(p_path, g_path, config=cfg_gate)
    assert out_auto.compatibility is not None
    assert out_auto.compatibility.decision == "reject"
    # Gated auto-fit leaves original person image untouched
    assert np.array_equal(out_auto.result_rgb, out_auto.person_rgb)
    assert int((out_auto.warped_mask > 127).sum()) == 0

    # Manual override (Req 8) must still render when user explicitly supplies ManualAdjustments
    out_manual = shared_pipeline.run(
        p_path,
        g_path,
        config=cfg_gate,
        adjustments=ManualAdjustments(dx=0.0, dy=0.0),
    )
    assert out_manual.compatibility is not None
    assert out_manual.compatibility.decision == "reject"
    assert "compatibility_check" in out_manual.timings_ms


def test_collar_round_vs_high_neck_safety_and_confidence_thresholds():
    # 1. high_neck vs round_neck must NOT silently auto_fit -> manual_edit_required
    prod_round = _make_profile(source="product", collar_type="round_neck", metrics={"neck_depth": 0.09})
    pers_high = _make_profile(source="person_worn", collar_type="high_neck", metrics={"neck_depth": 0.03})
    dec_hr = evaluate_garment_compatibility(prod_round, pers_high)
    assert dec_hr.same_category is True
    assert dec_hr.auto_fit_allowed is False
    assert dec_hr.decision == "manual_edit_required"
    assert dec_hr.axes["collar"].status == "partial"
    assert len(dec_hr.reasons) > 0

    # 2. Same collar with low collar_confidence (< MIN_COLLAR_CONFIDENCE) must downgrade to manual_edit_required
    prod_ok = _make_profile(source="product", collar_type="round_neck", conf=0.90, metrics={"neck_depth": 0.08})
    pers_low_col = _make_profile(source="person_worn", collar_type="round_neck", conf=0.90, metrics={"neck_depth": 0.08})
    pers_low_col.collar_confidence = MIN_COLLAR_CONFIDENCE - 0.05
    dec_low_col = evaluate_garment_compatibility(prod_ok, pers_low_col)
    assert dec_low_col.same_category is True
    assert dec_low_col.auto_fit_allowed is False
    assert dec_low_col.decision == "manual_edit_required"
    assert any("cổ" in r.lower() for r in dec_low_col.reasons)

    # 3. Low sleeve or shoulder confidence below threshold downgrades to manual_edit_required
    pers_low_slv = _make_profile(source="person_worn", conf=0.90)
    pers_low_slv.sleeve_confidence = MIN_SLEEVE_CONFIDENCE - 0.05
    dec_low_slv = evaluate_garment_compatibility(prod_ok, pers_low_slv)
    assert dec_low_slv.decision == "manual_edit_required"
    assert dec_low_slv.auto_fit_allowed is False

    pers_low_sh = _make_profile(source="person_worn", conf=0.90)
    pers_low_sh.shoulder_confidence = MIN_SHOULDER_CONFIDENCE - 0.05
    dec_low_sh = evaluate_garment_compatibility(prod_ok, pers_low_sh)
    assert dec_low_sh.decision == "manual_edit_required"
    assert dec_low_sh.auto_fit_allowed is False

    # 4. Partial collar mismatch (v_neck vs round_neck) with large depth delta or borderline collar confidence -> manual_edit_required
    prod_v_deep = _make_profile(source="product", collar_type="v_neck", conf=0.90, metrics={"neck_depth": 0.22})
    pers_round_shallow = _make_profile(source="person_worn", collar_type="round_neck", conf=0.90, metrics={"neck_depth": 0.08})
    assert abs(0.22 - 0.08) > MAX_PARTIAL_COLLAR_DEPTH_DELTA
    dec_depth = evaluate_garment_compatibility(prod_v_deep, pers_round_shallow)
    assert dec_depth.decision == "manual_edit_required"
    assert dec_depth.auto_fit_allowed is False

    prod_v_border = _make_profile(source="product", collar_type="v_neck", conf=0.90, metrics={"neck_depth": 0.12})
    prod_v_border.collar_confidence = MIN_PARTIAL_COLLAR_CONFIDENCE - 0.04
    pers_round_close = _make_profile(source="person_worn", collar_type="round_neck", conf=0.90, metrics={"neck_depth": 0.09})
    dec_border = evaluate_garment_compatibility(prod_v_border, pers_round_close)
    assert dec_border.decision == "manual_edit_required"
    assert dec_border.auto_fit_allowed is False

    # 5. Overall confidence just below MIN_OVERALL_CONFIDENCE -> manual_edit_required
    pers_low_all = _make_profile(source="person_worn", conf=0.85)
    pers_low_all.overall_confidence = MIN_OVERALL_CONFIDENCE - 0.02
    dec_low_all = evaluate_garment_compatibility(prod_ok, pers_low_all)
    assert dec_low_all.decision == "manual_edit_required"
    assert dec_low_all.auto_fit_allowed is False


def test_real_samples_round_neck_vs_high_neck_accuracy_and_gating(shared_pipeline: VirtualTryOnPipeline):
    # Previously misclassified round_neck persons must now classify as round_neck and auto_fit on paired GT
    for sample_name in ("00055_00.jpg", "00057_00.jpg", "00071_00.jpg", "viton_00006.jpg", "00035_00.jpg"):
        _, dec = _assess_sample_pair(shared_pipeline, sample_name, sample_name)
        assert dec.person_profile.collar_type == "round_neck", f"{sample_name} person collar={dec.person_profile.collar_type}"
        assert dec.product_profile.collar_type == "round_neck", f"{sample_name} product collar={dec.product_profile.collar_type}"
        assert dec.decision == "auto_fit", f"{sample_name} paired should auto_fit, got {dec.decision}: {dec.reasons}"

    # True high_neck paired samples must classify as high_neck on both sides
    for sample_name in ("00064_00.jpg", "00069_00.jpg", "viton_00009.jpg"):
        _, dec = _assess_sample_pair(shared_pipeline, sample_name, sample_name)
        assert dec.person_profile.collar_type == "high_neck", f"{sample_name} person collar={dec.person_profile.collar_type}"
        assert dec.product_profile.collar_type == "high_neck", f"{sample_name} product collar={dec.product_profile.collar_type}"
        assert dec.decision == "auto_fit", f"{sample_name} paired high_neck should auto_fit, got {dec.decision}: {dec.reasons}"

    # Cross-collar high_neck vs round_neck (same short_sleeve + regular_shoulder) must NOT auto_fit
    _, dec_cross_hr = _assess_sample_pair(shared_pipeline, "00013_00.jpg", "viton_00009.jpg")
    assert dec_cross_hr.same_category is True
    assert dec_cross_hr.person_profile.collar_type == "round_neck"
    assert dec_cross_hr.product_profile.collar_type == "high_neck"
    assert dec_cross_hr.auto_fit_allowed is False
    assert dec_cross_hr.decision == "manual_edit_required"
    assert len(dec_cross_hr.reasons) > 0


def test_missing_parsing_and_gate_blocks_autowarp_for_manual_and_allows_autofit(shared_pipeline: VirtualTryOnPipeline):
    p_mau1 = SAMPLES_DIR / "persons" / "viton_00000.jpg"
    g_mau1 = SAMPLES_DIR / "garments" / "viton_00000.jpg"
    p_mau2 = SAMPLES_DIR / "persons" / "viton_00001.jpg"
    g_mau3 = SAMPLES_DIR / "garments" / "viton_00002.jpg"
    if not all(p.exists() for p in (p_mau1, g_mau1, p_mau2, g_mau3)):
        pytest.skip("Missing viton_00000..00002 samples")

    # 1. Explicit unavailable HumanParsingResult object -> manual_edit_required
    ctx_ok = shared_pipeline.prepare_context(p_mau1, g_mau1, config=ProcessingConfig())
    unavail_parsing = HumanParsingResult(
        label_map=np.zeros(ctx_ok.person_rgb.shape[:2], dtype=np.uint8),
        class_masks={},
        orig_shape=ctx_ok.person_rgb.shape[:2],
        backend_used="none",
        available=False,
        elapsed_ms=0.0,
        note="Human parsing disabled",
    )
    dec_unavail = assess_garment_compatibility(
        ctx_ok.person_rgb,
        ctx_ok.garment_rgb,
        ctx_ok.refined_mask,
        ctx_ok.pose,
        unavail_parsing,
    )
    assert dec_unavail.decision == "manual_edit_required"
    assert dec_unavail.auto_fit_allowed is False
    assert "parsing_unavailable" in dec_unavail.person_profile.occlusion_flags

    # 2. Pipeline with human_parsing_backend="none" + enforce_compatibility_gate=True blocks auto-warp
    cfg_no_parse_gate = ProcessingConfig(
        human_parsing_backend="none",
        garment_type="long_sleeve",
        enforce_compatibility_gate=True,
        enable_old_garment_restore=False,
    )
    out_no_parse = shared_pipeline.run(p_mau1, g_mau1, config=cfg_no_parse_gate)
    assert out_no_parse.compatibility is not None
    assert out_no_parse.compatibility.decision == "manual_edit_required"
    assert out_no_parse.compatibility.auto_fit_allowed is False
    assert int((out_no_parse.warped_mask > 127).sum()) == 0
    assert np.array_equal(out_no_parse.result_rgb, out_no_parse.person_rgb)

    # 3. Pipeline gate blocks auto-warp on manual_edit_required structural case (Mẫu 2 person + Mẫu 3 product)
    cfg_gate_m3 = ProcessingConfig(
        garment_type="short_sleeve",
        enforce_compatibility_gate=True,
        enable_old_garment_restore=False,
    )
    out_m2_m3 = shared_pipeline.run(p_mau2, g_mau3, config=cfg_gate_m3)
    assert out_m2_m3.compatibility is not None
    assert out_m2_m3.compatibility.decision == "manual_edit_required"
    assert int((out_m2_m3.warped_mask > 127).sum()) == 0
    assert np.array_equal(out_m2_m3.result_rgb, out_m2_m3.person_rgb)

    # 4. Pipeline gate ALLOWS auto-warp when decision == auto_fit (Mẫu 1 paired)
    cfg_gate_ok = ProcessingConfig(
        garment_type="long_sleeve",
        enforce_compatibility_gate=True,
        enable_old_garment_restore=False,
    )
    out_ok = shared_pipeline.run(p_mau1, g_mau1, config=cfg_gate_ok)
    assert out_ok.compatibility is not None
    assert out_ok.compatibility.decision == "auto_fit"
    assert out_ok.compatibility.auto_fit_allowed is True
    assert int((out_ok.warped_mask > 127).sum()) > 500


def test_real_unpaired_autofit_and_natural_low_confidence_blocking(shared_pipeline: VirtualTryOnPipeline):
    # 1. Valid unpaired cross-garment AUTO_FIT (00006_00 long_sleeve + 00008_00 long_sleeve)
    p_ls = SAMPLES_DIR / "persons" / "00006_00.jpg"
    g_ls = SAMPLES_DIR / "garments" / "00008_00.jpg"
    # 2. Structurally compatible real pair blocked purely by natural hair-occlusion low collar confidence
    p_low = SAMPLES_DIR / "persons" / "viton_00004.jpg"
    g_low = SAMPLES_DIR / "garments" / "00034_00.jpg"
    if not all(p.exists() for p in (p_ls, g_ls, p_low, g_low)):
        pytest.skip("Missing 00006_00 / 00008_00 / viton_00004 / 00034_00 samples")

    cfg_auto = ProcessingConfig(
        garment_type="long_sleeve",
        enforce_compatibility_gate=True,
        enable_old_garment_restore=False,
    )
    out_auto = shared_pipeline.run(p_ls, g_ls, config=cfg_auto)
    assert out_auto.compatibility is not None
    assert out_auto.compatibility.same_category is True
    assert out_auto.compatibility.structurally_compatible is True
    assert out_auto.compatibility.auto_fit_allowed is True
    assert out_auto.compatibility.decision == "auto_fit"
    assert out_auto.compatibility.person_profile.sleeve_type == "long_sleeve"
    assert out_auto.compatibility.product_profile.sleeve_type == "long_sleeve"
    assert int((out_auto.warped_mask > 127).sum()) > 5000

    cfg_low = ProcessingConfig(
        garment_type="sleeveless",
        enforce_compatibility_gate=True,
        enable_old_garment_restore=False,
    )
    out_low = shared_pipeline.run(p_low, g_low, config=cfg_low)
    assert out_low.compatibility is not None
    assert out_low.compatibility.same_category is True
    assert out_low.compatibility.structurally_compatible is True
    assert all(ax.status == "compatible" for ax in out_low.compatibility.axes.values())
    assert out_low.compatibility.person_profile.collar_confidence < MIN_COLLAR_CONFIDENCE
    assert "hair_occludes_neckline" in out_low.compatibility.person_profile.occlusion_flags
    assert out_low.compatibility.auto_fit_allowed is False
    assert out_low.compatibility.decision == "manual_edit_required"
    assert int((out_low.warped_mask > 127).sum()) == 0
    assert np.array_equal(out_low.result_rgb, out_low.person_rgb)


def test_low_contrast_open_neckline_refinement_and_unverified_uncertainty():
    # Case A: Clean studio background + off-white V-neck camisole whose segmentation mask
    # rounded the V-bottom into a scoop and smeared the right strap edge.
    h, w = 380, 240
    true_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(true_mask, (52, 20), (62, 115), 255, -1)
    cv2.rectangle(true_mask, (178, 20), (188, 115), 255, -1)
    v_poly = np.array([[48, 100], [120, 148], [192, 100], [206, 355], [34, 355]], dtype=np.int32)
    cv2.fillPoly(true_mask, [v_poly], 255)

    # Off-white warm fabric (243, 245, 239) on neutral white studio bg (246, 246, 246): L2 diff ~ 7.7
    rgb_clean = np.full((h, w, 3), 246, dtype=np.uint8)
    rgb_clean[true_mask > 127] = (243, 245, 239)

    # Corrupted/rounded segmentation mask that flattens the V-bottom into a wide U/scoop
    rounded_mask = true_mask.copy()
    cv2.ellipse(rounded_mask, (120, 98), (58, 49), 0, 0, 180, 0, -1)

    prof_refined = classify_product_garment(rgb_clean, rounded_mask)
    assert prof_refined.collar_type == "v_neck"
    assert "low_contrast_collar_edge" in prof_refined.occlusion_flags
    assert "low_contrast_collar_rgb_refined" in prof_refined.occlusion_flags
    assert prof_refined.metrics["low_contrast_collar_rgb_refined"] is True
    assert prof_refined.metrics["neck_apex_xy"] is not None

    # Case B: Unresolvable near-zero contrast (fabric == bg +/- 1 on noisy background) ->
    # cannot verify neckline via RGB -> must flag uncertainty and block blind auto_fit.
    rng = np.random.default_rng(42)
    noisy_bg = np.clip(246 + rng.integers(-6, 7, size=(h, w, 3)), 0, 255).astype(np.uint8)
    rgb_unresolvable = noisy_bg.copy()
    rgb_unresolvable[rounded_mask > 127] = np.clip(
        245 + rng.integers(-1, 2, size=(int((rounded_mask > 127).sum()), 3)), 0, 255
    ).astype(np.uint8)

    prof_uncertain = classify_product_garment(rgb_unresolvable, rounded_mask)
    assert "low_contrast_collar_edge" in prof_uncertain.occlusion_flags
    assert "uncertain_low_contrast_collar" in prof_uncertain.occlusion_flags
    assert prof_uncertain.collar_confidence < MIN_COLLAR_CONFIDENCE

    worn_match = _make_profile(
        source="person_worn",
        garment_type="sleeveless",
        sleeve_type="sleeveless",
        shoulder_structure="spaghetti_strap",
        collar_type=prof_uncertain.collar_type,
        conf=0.90,
        metrics={"neck_depth": prof_uncertain.metrics["neck_depth"]},
    )
    dec_uncertain = evaluate_garment_compatibility(prof_uncertain, worn_match)
    assert dec_uncertain.same_category is True
    assert dec_uncertain.auto_fit_allowed is False
    assert dec_uncertain.decision == "manual_edit_required"
    assert any("cổ" in r.lower() for r in dec_uncertain.reasons)
