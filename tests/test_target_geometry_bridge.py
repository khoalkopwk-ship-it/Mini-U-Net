"""Standalone unit & integration tests for M02.3 interior occluder bridging.

Verifies `bridge_interior_occluder` directly in isolation as well as through
`analyze_target_mask` to guarantee:
  1. Horizontal & diagonal crossing arms restore single-component torso continuity.
  2. Vertical chest hair strands are bridged below the collar opening without sealing the neckline.
  3. Exterior occluders outside `torso_inner_box` and oversized gaps are NEVER bridged.
  4. 0% of bridged pixels ever leak into `observed_valid_mask`, `observed_boundary_mask`,
     or ground-truth-valid landmarks.
"""

from __future__ import annotations

import cv2
import numpy as np

from processing.target_geometry import (
    analyze_target_mask,
    bridge_interior_occluder,
    extract_target_geometry_bundle,
)
from tests.test_target_geometry import _make_parsing_from_masks, _make_synthetic_person_scene


def test_bridge_direct_horizontal_arm_split_unit():
    """Direct standalone unit test of `bridge_interior_occluder` on horizontal split."""
    h, w = 300, 220
    raw = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(raw, (60, 40), (160, 240), 255, -1)
    arm = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(arm, (40, 130), (180, 158), 255, -1)
    raw[arm > 127] = 0

    torso_box = np.zeros((h, w), dtype=np.uint8)
    torso_box[40:241, 65:156] = 255

    bridged = bridge_interior_occluder(
        raw_mask=raw,
        occ_mask_u8=arm,
        torso_inner_box=torso_box,
        bbox=(60, 40, 100, 200),
        morph_k=21,
    )
    bridged_b = bridged > 127
    # Must fill interior gap strictly inside arm & torso_box
    assert int(bridged_b.sum()) >= 2000
    assert int((bridged_b & ~(arm > 127)).sum()) == 0
    assert int((bridged_b & ~(torso_box > 127)).sum()) == 0

    clean = cv2.bitwise_or(raw, bridged)
    n_cc_raw, _ = cv2.connectedComponents(raw, connectivity=8)
    n_cc_clean, _ = cv2.connectedComponents(clean, connectivity=8)
    assert n_cc_raw == 3  # background + 2 split pieces
    assert n_cc_clean == 2  # background + 1 unified torso


def test_bridge_direct_diagonal_arm_split_unit():
    """Diagonal crossing forearm splits torso and is cleanly bridged inside torso_inner_box."""
    h, w = 320, 240
    raw = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(raw, (65, 50), (175, 260), 255, -1)
    arm = np.zeros((h, w), dtype=np.uint8)
    cv2.line(arm, (45, 195), (195, 115), 255, thickness=22)
    raw[arm > 127] = 0

    torso_box = np.zeros((h, w), dtype=np.uint8)
    torso_box[50:261, 70:171] = 255

    bridged = bridge_interior_occluder(
        raw_mask=raw,
        occ_mask_u8=arm,
        torso_inner_box=torso_box,
        bbox=(65, 50, 110, 210),
        morph_k=21,
    )
    assert int((bridged > 127).sum()) >= 1200
    assert int(((bridged > 127) & ~(arm > 127)).sum()) == 0
    clean = cv2.bitwise_or(raw, bridged)
    n_cc_clean, _ = cv2.connectedComponents(clean, connectivity=8)
    assert n_cc_clean == 2


def test_bridge_rejects_exterior_occluder_and_oversized_gap():
    """Occluders outside `torso_inner_box` or exceeding `max_col_gap` must NOT be bridged."""
    h, w = 320, 240
    raw = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(raw, (70, 50), (170, 250), 255, -1)
    torso_box = np.zeros((h, w), dtype=np.uint8)
    torso_box[50:251, 74:167] = 255

    # 1. Exterior bare arm completely outside torso_inner_box -> 0 bridged pixels
    ext_arm = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(ext_arm, (20, 100), (68, 260), 255, -1)
    b_ext = bridge_interior_occluder(raw, ext_arm, torso_box, bbox=(70, 50, 100, 200), morph_k=21)
    assert int((b_ext > 127).sum()) == 0

    # 2. Oversized vertical cutout (> 50% of torso height) -> column bridge must not fill middle
    raw_big_gap = raw.copy()
    big_occ = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(big_occ, (60, 80), (180, 220), 255, -1)  # 140px gap on 200px height (>28% max_col_gap)
    raw_big_gap[big_occ > 127] = 0
    b_big = bridge_interior_occluder(raw_big_gap, big_occ, torso_box, bbox=(70, 50, 100, 200), morph_k=21)
    # Center band of the oversized gap must remain unbridged (0 px at y=145..155)
    assert int((b_big[145:155, :] > 127).sum()) == 0


def test_bridge_arm_and_hair_end_to_end_zero_gt_leakage():
    """End-to-end arm-split and hair-split bridging keeps 0% GT leakage in masks & landmarks."""
    # A. Arm crossing torso horizontally
    person_a, pose_a, parsing_a, g_rgb, g_mask = _make_synthetic_person_scene(arm_occludes_torso=True)
    bundle_a = extract_target_geometry_bundle(
        person_rgb=person_a,
        garment_rgb=g_rgb,
        garment_mask=g_mask,
        pose=pose_a,
        parsing=parsing_a,
        enforce_compatibility_gate=False,
        garment_type_override="short_sleeve",
    )
    ma_a = bundle_a.target.mask_analysis
    bridged_a = (ma_a.clean_target_mask > 127) & ~(ma_a.raw_target_mask > 127)
    assert int(bridged_a.sum()) >= 2000
    assert int(((ma_a.observed_valid_mask > 127) & bridged_a).sum()) == 0
    assert int(((ma_a.observed_boundary_mask > 127) & bridged_a).sum()) == 0
    assert int((bridged_a & ~(ma_a.occluder_masks["gt_excluded"] > 127)).sum()) == 0
    for lm in bundle_a.target.landmarks.values():
        if lm.is_ground_truth_valid:
            xi = int(np.clip(round(lm.x), 0, bridged_a.shape[1] - 1))
            yi = int(np.clip(round(lm.y), 0, bridged_a.shape[0] - 1))
            assert not bridged_a[yi, xi], f"GT-valid landmark {lm.name} sits on bridged pixel"

    # B. Long vertical hair strand splitting chest below collar cutout
    person_h, pose_h, parsing_h, _, _ = _make_synthetic_person_scene()
    h, w = person_h.shape[:2]
    top_h = parsing_h.get_mask("top").copy()
    hair_h = np.zeros((h, w), dtype=np.uint8)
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
    bridged_h = (ma_h.clean_target_mask > 127) & ~(ma_h.raw_target_mask > 127)
    y0_h, bh_h = ma_h.bbox[1], ma_h.bbox[3]
    assert int(bridged_h.sum()) >= 500
    assert int(bridged_h[: y0_h + int(bh_h * 0.14), :].sum()) == 0
    assert int(((ma_h.observed_valid_mask > 127) & bridged_h).sum()) == 0
    assert int(((ma_h.observed_boundary_mask > 127) & bridged_h).sum()) == 0
