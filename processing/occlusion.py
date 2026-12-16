"""Occlusion protection masks for face, hair, bare neck, and foreground arms/hands.

Upgraded V3 occlusion logic:
- Uses unified Human Parsing (`fashn_onnx` / optional `schp_*`) when available so
  face, hair, bare neck, and foreground hands/crossing forearms are cleanly
  separated from old clothing (`top` / `dress` / `pants`).
- NEVER uses the full person silhouette (`person_fg`) to blindly protect the
  collar/shoulder zone (fixes the Stage 0 baseline bug where old-shirt collar
  pixels were protected by `hair_neck_mask` and punched holes in the new garment).
- Uses pose + garment-type awareness for arms:
  * Hands are protected in front of garments.
  * Forearms crossing inside the torso interior are protected on top of the garment.
  * Arms hanging at sides are allowed to be covered by new sleeves (especially
    long sleeves or slightly longer short sleeves), while hands stay intact.
- Graceful CPU fallback (`heuristic_fallback`) when human parsing is disabled or
  unavailable: restricts neck protection strictly to skin pixels and hair dome
  strictly above chin level so old clothing at the collar is still never protected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from processing.human_parsing import HumanParsingResult
from processing.landmark_matching import MatchedLandmarks
from processing.pose_detection import PoseResult


@dataclass
class OcclusionMasks:
    """Individual and combined occlusion protection masks (float32 in [0, 1])."""

    face_mask: np.ndarray
    hair_neck_mask: np.ndarray
    arm_hand_mask: np.ndarray
    combined_mask: np.ndarray  # 1.0 = keep original person pixel on top
    old_garment_mask: Optional[np.ndarray] = None  # uint8 {0, 255} old clothing to replace
    backend_used: str = "heuristic_fallback"


def _detect_skin_mask(image_rgb: np.ndarray) -> np.ndarray:
    """Classical YCrCb + HSV skin likelihood mask (uint8 {0, 255})."""
    ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
    skin_ycrcb = cv2.inRange(
        ycrcb,
        np.array([40, 133, 77], dtype=np.uint8),
        np.array([255, 178, 127], dtype=np.uint8),
    )
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    skin_hsv = cv2.inRange(
        hsv,
        np.array([0, 20, 50], dtype=np.uint8),
        np.array([30, 210, 255], dtype=np.uint8),
    )
    skin = cv2.bitwise_and(skin_ycrcb, skin_hsv)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
    return skin


def _draw_capsule(
    canvas: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    radius: int,
    value: int = 255,
) -> None:
    """Draw a rounded limb segment capsule between p1 and p2."""
    pt1 = (int(round(p1[0])), int(round(p1[1])))
    pt2 = (int(round(p2[0])), int(round(p2[1])))
    r = max(2, int(radius))
    cv2.line(canvas, pt1, pt2, value, thickness=2 * r, lineType=cv2.LINE_AA)
    cv2.circle(canvas, pt1, r, value, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, pt2, r, value, -1, lineType=cv2.LINE_AA)


def _to_soft(mask_u8: np.ndarray, feather_sigma: float) -> np.ndarray:
    f = (mask_u8 > 127).astype(np.float32)
    if feather_sigma > 0.1 and f.max() > 0:
        k = max(3, int(round(feather_sigma * 4)) | 1)
        f = cv2.GaussianBlur(f, (k, k), sigmaX=feather_sigma)
    return np.clip(f, 0.0, 1.0).astype(np.float32)


def _build_torso_interior_polygon(
    matched: MatchedLandmarks,
    pose: PoseResult,
    h: int,
    w: int,
) -> np.ndarray:
    """Mask of the torso interior where crossing forearms/hands genuinely sit in front."""
    torso = pose.get_image_ordered_torso()
    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    h_l = np.array(torso["hip_left"], dtype=np.float32)
    h_r = np.array(torso["hip_right"], dtype=np.float32)

    shoulder_w = max(20.0, float(np.linalg.norm(s_r - s_l)))
    inset = shoulder_w * 0.06
    p_tl = s_l + np.array([inset, shoulder_w * 0.10], dtype=np.float32)
    p_tr = s_r + np.array([-inset, shoulder_w * 0.10], dtype=np.float32)
    p_br = h_r + np.array([-inset * 0.5, shoulder_w * 0.25], dtype=np.float32)
    p_bl = h_l + np.array([inset * 0.5, shoulder_w * 0.25], dtype=np.float32)

    poly = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.int32)
    poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, h - 1)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly, 255)
    return mask


def _build_from_human_parsing(
    person_rgb: np.ndarray,
    pose: PoseResult,
    matched: MatchedLandmarks,
    parsing: HumanParsingResult,
    garment_type: str = "short_sleeve",
    feather_sigma: float = 1.5,
) -> OcclusionMasks:
    """Build precise occlusion masks directly from semantic human parsing + pose."""
    h, w = person_rgb.shape[:2]
    lm = pose.landmarks
    torso = pose.get_image_ordered_torso()

    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    shoulder_w = max(20.0, float(np.linalg.norm(s_r - s_l)))
    shoulder_mid = 0.5 * (s_l + s_r)
    nose = np.array(lm["nose"], dtype=np.float32)
    l_ear = np.array(lm["left_ear"], dtype=np.float32)
    r_ear = np.array(lm["right_ear"], dtype=np.float32)
    head_w = max(float(np.linalg.norm(l_ear - r_ear)) * 0.72, shoulder_w * 0.28)
    head_h = head_w * 1.32

    old_garment_u8 = parsing.get_old_garment_mask(garment_type)
    not_old_garment = cv2.bitwise_not(old_garment_u8)

    # 1. Face & head accessories (strictly excluding old clothing)
    face_u8 = parsing.get_mask("face", "glasses", "hat", "jewelry")
    face_u8 = cv2.bitwise_and(face_u8, not_old_garment)

    # 2. Hair & upper bare neck (strictly excluding old clothing!)
    hair_u8 = cv2.bitwise_and(parsing.get_mask("hair"), not_old_garment)

    # Bare neck skin (`torso` above the garment collar center or upper neck below chin)
    # Kept strictly non-overlapping with old_garment so old shirt collars are NEVER protected.
    torso_skin_u8 = parsing.get_mask("torso")
    chin_y = float(nose[1] + head_h * 0.58)
    collar_c_y = float(matched.body_dict.get("collar_center", (shoulder_mid[0], shoulder_mid[1]))[1])
    # Only protect bare neck skin near/above the upper collar transition (protects chin/upper neck
    # from riding collars without protecting bare midriff below a crop top).
    neck_cutoff_y = int(np.clip(min(collar_c_y, shoulder_mid[1] + shoulder_w * 0.08), 0, h))
    neck_band = np.zeros((h, w), dtype=np.uint8)
    neck_top_y = int(np.clip(chin_y - head_h * 0.25, 0, h))
    if neck_cutoff_y > neck_top_y:
        neck_band[neck_top_y:neck_cutoff_y, :] = 255
    neck_u8 = cv2.bitwise_and(torso_skin_u8, neck_band)
    neck_u8 = cv2.bitwise_and(neck_u8, not_old_garment)

    hair_neck_u8 = cv2.bitwise_or(hair_u8, neck_u8)

    # 3. Foreground Arms & Hands (pose + garment-type aware)
    hands_u8 = cv2.bitwise_and(parsing.get_mask("hands"), not_old_garment)
    arms_u8 = cv2.bitwise_and(parsing.get_mask("arms"), not_old_garment)
    torso_interior = _build_torso_interior_polygon(matched, pose, h, w)

    # Always protect hands (fingers/palms in front of waist, pockets, or sleeve cuffs)
    arm_u8 = hands_u8.copy()

    # Protect bare arms that genuinely cross IN FRONT of the torso interior
    # (e.g., clasped hands/forearms across waist in 00069_00.jpg).
    crossing_arms = cv2.bitwise_and(arms_u8, torso_interior)
    arm_u8 = cv2.bitwise_or(arm_u8, crossing_arms)

    # Also check pose-based crossing forearms (wrist enters torso interior zone)
    torso_x_min = min(s_l[0], s_r[0]) + shoulder_w * 0.05
    torso_x_max = max(s_l[0], s_r[0]) - shoulder_w * 0.05
    forearm_radius = max(8, int(round(shoulder_w * 0.14)))
    for side in ("left", "right"):
        e_key = f"{side}_elbow"
        w_key = f"{side}_wrist"
        if pose.visibility.get(w_key, 0.0) < 0.35 or pose.visibility.get(e_key, 0.0) < 0.35:
            continue
        elbow = lm[e_key]
        wrist = lm[w_key]
        wrist_over_torso = (torso_x_min <= wrist[0] <= torso_x_max) and (
            wrist[1] >= shoulder_mid[1]
        )
        if wrist_over_torso:
            capsule = np.zeros((h, w), dtype=np.uint8)
            _draw_capsule(capsule, elbow, wrist, forearm_radius)
            # Protect bare arm pixels along the crossing forearm
            arm_u8 = cv2.bitwise_or(arm_u8, cv2.bitwise_and(capsule, arms_u8))

    # For hanging arms outside the torso:
    # - Long sleeves should cover hanging arms, while `hands_u8` remains protected.
    # - Short sleeves / dresses: allow new slightly wider/longer short sleeves to cover
    #   upper arms, while protecting lower forearms near wrists (below mid-forearm) so
    #   hands & lower forearms stay cleanly on top if near the torso/skirt hem.
    gt = garment_type.lower().strip()
    if gt != "long_sleeve":
        for side in ("left", "right"):
            e_key = f"{side}_elbow"
            w_key = f"{side}_wrist"
            if pose.visibility.get(w_key, 0.0) < 0.35 or pose.visibility.get(e_key, 0.0) < 0.35:
                continue
            elbow = np.array(lm[e_key], dtype=np.float32)
            wrist = np.array(lm[w_key], dtype=np.float32)
            mid_forearm = 0.45 * elbow + 0.55 * wrist
            lower_cap = np.zeros((h, w), dtype=np.uint8)
            _draw_capsule(
                lower_cap,
                (float(mid_forearm[0]), float(mid_forearm[1])),
                (float(wrist[0]), float(wrist[1])),
                max(8, int(round(shoulder_w * 0.15))),
            )
            arm_u8 = cv2.bitwise_or(arm_u8, cv2.bitwise_and(lower_cap, arms_u8))

    # Final strict guarantee: old garment pixels are NEVER placed in the protection mask
    arm_u8 = cv2.bitwise_and(arm_u8, not_old_garment)
    combined_u8 = cv2.bitwise_or(cv2.bitwise_or(face_u8, hair_neck_u8), arm_u8)

    # Use a crisp, tight feather sigma (<=1.5) for semantic masks so protection doesn't
    # bleed into adjacent garment boundaries (prevents soft halo leaks at collar/hair).
    sigma = float(min(feather_sigma, 1.5))
    return OcclusionMasks(
        face_mask=_to_soft(face_u8, sigma),
        hair_neck_mask=_to_soft(hair_neck_u8, sigma),
        arm_hand_mask=_to_soft(arm_u8, sigma),
        combined_mask=_to_soft(combined_u8, sigma),
        old_garment_mask=old_garment_u8,
        backend_used=parsing.backend_used,
    )


def _build_heuristic_fallback(
    person_rgb: np.ndarray,
    pose: PoseResult,
    matched: MatchedLandmarks,
    garment_type: str = "short_sleeve",
    feather_sigma: float = 2.0,
) -> OcclusionMasks:
    """CPU fallback occlusion when human parsing is unavailable.

    Fixed relative to legacy V2/V3 baseline:
    - Does NOT intersect neck or lower hair dome with full `person_fg` below chin
      level, eliminating false protection of old-shirt collar pixels.
    - Intersects neck strictly with `skin_mask`.
    """
    h, w = person_rgb.shape[:2]
    lm = pose.landmarks
    torso = pose.get_image_ordered_torso()

    s_l = np.array(torso["shoulder_left"], dtype=np.float32)
    s_r = np.array(torso["shoulder_right"], dtype=np.float32)
    shoulder_w = max(20.0, float(np.linalg.norm(s_r - s_l)))
    shoulder_mid = 0.5 * (s_l + s_r)

    nose = np.array(lm["nose"], dtype=np.float32)
    l_ear = np.array(lm["left_ear"], dtype=np.float32)
    r_ear = np.array(lm["right_ear"], dtype=np.float32)
    ear_w = float(np.linalg.norm(l_ear - r_ear))
    head_w = max(ear_w * 0.72, shoulder_w * 0.28)
    head_h = head_w * 1.32

    skin_mask = _detect_skin_mask(person_rgb)
    person_fg = (
        (pose.person_mask >= 0.45).astype(np.uint8) * 255
        if pose.person_mask is not None
        else np.full((h, w), 255, dtype=np.uint8)
    )

    # 1. Face Protection Mask (strict head/face ellipse around nose & ears)
    face_u8 = np.zeros((h, w), dtype=np.uint8)
    face_center = (int(round(nose[0])), int(round(nose[1] - head_h * 0.05)))
    cv2.ellipse(
        face_u8,
        face_center,
        (max(8, int(round(head_w * 0.92))), max(10, int(round(head_h * 0.92)))),
        0.0,
        0.0,
        360.0,
        255,
        -1,
        lineType=cv2.LINE_AA,
    )
    face_u8 = cv2.bitwise_and(face_u8, person_fg)

    # 2. Hair (strictly above chin level) & Bare Neck (strictly skin pixels only!)
    hair_neck_u8 = np.zeros((h, w), dtype=np.uint8)
    chin_y = float(nose[1] + head_h * 0.60)

    hair_roi = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        hair_roi,
        (int(round(nose[0])), int(round(nose[1] - head_h * 0.16))),
        (max(12, int(round(head_w * 1.50))), max(14, int(round(head_h * 1.25)))),
        0.0,
        0.0,
        360.0,
        255,
        -1,
        lineType=cv2.LINE_AA,
    )
    above_chin = np.zeros((h, w), dtype=np.uint8)
    above_chin[: int(np.clip(chin_y, 0, h)), :] = 255
    hair_part = cv2.bitwise_and(cv2.bitwise_and(hair_roi, person_fg), above_chin)
    hair_neck_u8 = cv2.bitwise_or(hair_neck_u8, hair_part)

    # Neck trapezoid intersected STRICTLY with skin_mask (never person_fg!)
    neck_top_half = head_w * 0.42
    collar_c = np.array(matched.body_dict.get("collar_center", shoulder_mid), dtype=np.float32)
    collar_l = matched.body_dict.get("collar_left", (shoulder_mid[0] - head_w * 0.6, shoulder_mid[1]))
    collar_r = matched.body_dict.get("collar_right", (shoulder_mid[0] + head_w * 0.6, shoulder_mid[1]))
    neck_poly = np.array(
        [
            [nose[0] - neck_top_half, chin_y],
            [nose[0] + neck_top_half, chin_y],
            [collar_r[0], collar_r[1]],
            [collar_c[0], collar_c[1]],
            [collar_l[0], collar_l[1]],
        ],
        dtype=np.int32,
    )
    neck_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(neck_u8, [neck_poly], 255)
    neck_refined = cv2.bitwise_and(neck_u8, skin_mask)
    hair_neck_u8 = cv2.bitwise_or(hair_neck_u8, neck_refined)

    # 3. Forearm & Hand Occlusion Mask
    arm_u8 = np.zeros((h, w), dtype=np.uint8)
    forearm_radius = max(8, int(round(shoulder_w * 0.13)))
    hand_radius = max(10, int(round(shoulder_w * 0.16)))
    torso_x_min = min(s_l[0], s_r[0]) + shoulder_w * 0.05
    torso_x_max = max(s_l[0], s_r[0]) - shoulder_w * 0.05

    for side in ("left", "right"):
        e_key = f"{side}_elbow"
        w_key = f"{side}_wrist"
        i_key = f"{side}_index"
        p_key = f"{side}_pinky"
        if pose.visibility.get(w_key, 0.0) < 0.35 or pose.visibility.get(e_key, 0.0) < 0.35:
            continue

        elbow = lm[e_key]
        wrist = lm[w_key]
        index = lm.get(i_key, wrist)
        pinky = lm.get(p_key, wrist)
        hand_center = (0.5 * (index[0] + pinky[0]), 0.5 * (index[1] + pinky[1]))

        hand_roi = np.zeros((h, w), dtype=np.uint8)
        _draw_capsule(hand_roi, wrist, hand_center, hand_radius)
        arm_u8 = cv2.bitwise_or(arm_u8, cv2.bitwise_and(hand_roi, skin_mask))

        wrist_over_torso = (torso_x_min <= wrist[0] <= torso_x_max) and (
            wrist[1] >= shoulder_mid[1]
        )
        if wrist_over_torso:
            limb_roi = np.zeros((h, w), dtype=np.uint8)
            _draw_capsule(limb_roi, elbow, wrist, forearm_radius)
            arm_u8 = cv2.bitwise_or(arm_u8, cv2.bitwise_and(limb_roi, skin_mask))

    combined_u8 = cv2.bitwise_or(cv2.bitwise_or(face_u8, hair_neck_u8), arm_u8)
    return OcclusionMasks(
        face_mask=_to_soft(face_u8, feather_sigma),
        hair_neck_mask=_to_soft(hair_neck_u8, feather_sigma),
        arm_hand_mask=_to_soft(arm_u8, feather_sigma),
        combined_mask=_to_soft(combined_u8, feather_sigma),
        old_garment_mask=None,
        backend_used="heuristic_fallback",
    )


def build_occlusion_masks(
    person_rgb: np.ndarray,
    pose: PoseResult,
    matched: MatchedLandmarks,
    feather_sigma: float = 1.6,
    parsing: Optional[HumanParsingResult] = None,
    garment_type: str = "short_sleeve",
) -> OcclusionMasks:
    """Build face, hair/neck, and foreground arm/hand occlusion masks on the person canvas."""
    if parsing is not None and parsing.available:
        return _build_from_human_parsing(
            person_rgb,
            pose,
            matched,
            parsing=parsing,
            garment_type=garment_type,
            feather_sigma=feather_sigma,
        )
    return _build_heuristic_fallback(
        person_rgb,
        pose,
        matched,
        garment_type=garment_type,
        feather_sigma=feather_sigma,
    )


def visualize_occlusion_masks(
    person_rgb: np.ndarray, masks: OcclusionMasks
) -> np.ndarray:
    """Color-coded visualization: Red=Face, Green=Hair/Neck, Blue=Arms/Hands, Yellow border=Old Garment."""
    vis = person_rgb.astype(np.float32).copy()
    overlay = np.zeros_like(vis)
    overlay[:, :, 0] = masks.face_mask * 255.0
    overlay[:, :, 1] = masks.hair_neck_mask * 255.0
    overlay[:, :, 2] = masks.arm_hand_mask * 255.0

    alpha = np.clip(masks.combined_mask * 0.55, 0.0, 0.55)[:, :, None]
    blended = vis * (1.0 - alpha) + overlay * alpha
    out = np.clip(blended, 0, 255).astype(np.uint8)

    if masks.old_garment_mask is not None and masks.old_garment_mask.max() > 127:
        contours, _ = cv2.findContours(
            masks.old_garment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, (255, 220, 0), 2, lineType=cv2.LINE_AA)

    label = f"Occlusion ({masks.backend_used})"
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    return out
