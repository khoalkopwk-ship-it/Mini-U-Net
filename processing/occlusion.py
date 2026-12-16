"""Occlusion protection masks for face, hair, neck, and foreground arms/hands.

In 2D Virtual Try-On without generative inpainting, protecting non-garment
regions is essential for visual realism:
1. Face mask: prevents collars or high necklines from covering the chin/face.
2. Hair & Neck mask: preserves hair falling over shoulders and bare neck skin
   above the garment's collar curve.
3. Arm / Hand occlusion mask: keeps forearms and hands that cross in front of
   the torso (or hang over sleeve edges) naturally in front of the new garment.

Uses MediaPipe Pose landmarks + optional MediaPipe person silhouette + classical
YCrCb skin-tone segmentation (no heavy human-parsing network required).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

from processing.landmark_matching import MatchedLandmarks
from processing.pose_detection import PoseResult


@dataclass
class OcclusionMasks:
    """Individual and combined occlusion protection masks (float32 in [0, 1])."""

    face_mask: np.ndarray
    hair_neck_mask: np.ndarray
    arm_hand_mask: np.ndarray
    combined_mask: np.ndarray  # 1.0 = keep original person pixel on top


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


def build_occlusion_masks(
    person_rgb: np.ndarray,
    pose: PoseResult,
    matched: MatchedLandmarks,
    feather_sigma: float = 2.0,
) -> OcclusionMasks:
    """Build face, hair/neck, and arm/hand occlusion masks on the person canvas."""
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

    # -------------------------------------------------------------------------
    # 1. Face Protection Mask (strict head/face ellipse around nose & ears)
    # -------------------------------------------------------------------------
    face_u8 = np.zeros((h, w), dtype=np.uint8)
    face_center = (int(round(nose[0])), int(round(nose[1] - head_h * 0.05)))
    cv2.ellipse(
        face_u8,
        face_center,
        (max(8, int(round(head_w))), max(10, int(round(head_h)))),
        0.0,
        0.0,
        360.0,
        255,
        -1,
        lineType=cv2.LINE_AA,
    )

    # -------------------------------------------------------------------------
    # 2. Hair & Neck Protection Mask
    # -------------------------------------------------------------------------
    hair_neck_u8 = np.zeros((h, w), dtype=np.uint8)

    # Upper hair dome (above shoulders, restricted to person silhouette if available)
    hair_roi = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        hair_roi,
        (int(round(nose[0])), int(round(nose[1] - head_h * 0.12))),
        (max(12, int(round(head_w * 1.65))), max(14, int(round(head_h * 1.45)))),
        0.0,
        0.0,
        360.0,
        255,
        -1,
        lineType=cv2.LINE_AA,
    )
    # Only protect hair outside the torso core (above collar level or dark hair pixels)
    hair_in_person = cv2.bitwise_and(hair_roi, person_fg)
    # Keep hair pixels that lie above shoulder midpoint OR match dark/low-saturation head hair
    collar_c = np.array(matched.body_dict["collar_center"], dtype=np.float32)
    above_collar = np.zeros((h, w), dtype=np.uint8)
    above_collar[: int(np.clip(collar_c[1], 0, h)), :] = 255
    hair_part = cv2.bitwise_and(hair_in_person, above_collar)
    hair_neck_u8 = cv2.bitwise_or(hair_neck_u8, hair_part)

    # Neck trapezoid connecting chin down to the garment's collar curve
    chin_y = float(nose[1] + head_h * 0.62)
    neck_top_half = head_w * 0.45
    collar_l = matched.body_dict["collar_left"]
    collar_r = matched.body_dict["collar_right"]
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
    # Intersect neck region with skin/person mask so background isn't wrongly protected
    neck_refined = cv2.bitwise_and(neck_u8, cv2.bitwise_or(skin_mask, person_fg))
    hair_neck_u8 = cv2.bitwise_or(hair_neck_u8, neck_refined)

    # -------------------------------------------------------------------------
    # 3. Forearm & Hand Occlusion Mask
    # -------------------------------------------------------------------------
    arm_u8 = np.zeros((h, w), dtype=np.uint8)
    forearm_radius = max(8, int(round(shoulder_w * 0.14)))
    hand_radius = max(10, int(round(shoulder_w * 0.17)))

    # Torso interior zone: forearms/hands entering INSIDE this zone genuinely cross
    # in front of the chest/stomach (prevents resting arms at sides from clipping long sleeves)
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

        # Draw candidate forearm + hand capsule
        limb_roi = np.zeros((h, w), dtype=np.uint8)
        _draw_capsule(limb_roi, elbow, wrist, forearm_radius)
        hand_center = (
            0.5 * (index[0] + pinky[0]),
            0.5 * (index[1] + pinky[1]),
        )
        _draw_capsule(limb_roi, wrist, hand_center, hand_radius)

        # Always keep skin pixels inside forearm/hand capsule; also keep full
        # hand/wrist capsule if the wrist crosses in front of the torso!
        wrist_over_torso = (torso_x_min <= wrist[0] <= torso_x_max) and (
            wrist[1] >= shoulder_mid[1]
        )
        if wrist_over_torso:
            limb_refined = cv2.bitwise_and(limb_roi, person_fg)
        else:
            # Outside torso center, protect bare skin on forearms/hands so sleeves don't paint over wrists
            limb_refined = cv2.bitwise_and(limb_roi, skin_mask)

        arm_u8 = cv2.bitwise_or(arm_u8, limb_refined)

    # Combine & feather smoothly
    combined_u8 = cv2.bitwise_or(cv2.bitwise_or(face_u8, hair_neck_u8), arm_u8)

    def _to_soft(m: np.ndarray) -> np.ndarray:
        f = (m > 127).astype(np.float32)
        if feather_sigma > 0.1 and f.max() > 0:
            k = max(3, int(round(feather_sigma * 4)) | 1)
            f = cv2.GaussianBlur(f, (k, k), sigmaX=feather_sigma)
        return np.clip(f, 0.0, 1.0)

    return OcclusionMasks(
        face_mask=_to_soft(face_u8),
        hair_neck_mask=_to_soft(hair_neck_u8),
        arm_hand_mask=_to_soft(arm_u8),
        combined_mask=_to_soft(combined_u8),
    )


def visualize_occlusion_masks(
    person_rgb: np.ndarray, masks: OcclusionMasks
) -> np.ndarray:
    """Color-coded visualization: Red=Face, Green=Hair/Neck, Blue=Arms/Hands."""
    vis = person_rgb.astype(np.float32).copy()
    overlay = np.zeros_like(vis)
    overlay[:, :, 0] = masks.face_mask * 255.0
    overlay[:, :, 1] = masks.hair_neck_mask * 255.0
    overlay[:, :, 2] = masks.arm_hand_mask * 255.0

    alpha = np.clip(masks.combined_mask * 0.55, 0.0, 0.55)[:, :, None]
    blended = vis * (1.0 - alpha) + overlay * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
