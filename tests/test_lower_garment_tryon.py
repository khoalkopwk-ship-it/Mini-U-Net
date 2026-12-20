from __future__ import annotations

import cv2
import numpy as np
import pytest

from processing.geometric_transform import build_anatomical_mesh
from processing.landmark_matching import detect_garment_landmarks_v2, match_garment_to_body
from processing.pipeline import VirtualTryOnPipeline
from processing.pose_detection import PoseDetector
from config import ProcessingConfig


def _pants_mask() -> np.ndarray:
    mask = np.zeros((420, 320), dtype=np.uint8)
    cv2.fillPoly(
        mask,
        [
            np.array(
                [
                    [90, 30], [230, 30], [230, 125], [195, 160],
                    [245, 400], [185, 400], [160, 190], [130, 400],
                    [75, 400], [125, 160], [90, 125],
                ],
                dtype=np.int32,
            )
        ],
        255,
    )
    return mask


def _skirt_mask() -> np.ndarray:
    mask = np.zeros((420, 320), dtype=np.uint8)
    cv2.fillPoly(
        mask,
        [np.array([[125, 30], [195, 30], [280, 400], [40, 400]], dtype=np.int32)],
        255,
    )
    return mask


def _dress_mask() -> np.ndarray:
    mask = np.zeros((420, 320), dtype=np.uint8)
    cv2.fillPoly(
        mask,
        [
            np.array(
                [
                    [112, 30], [145, 55], [175, 55], [208, 30],
                    [258, 76], [230, 145], [208, 135], [205, 215],
                    [270, 360], [50, 360], [115, 215], [112, 135],
                    [90, 145], [62, 76],
                ],
                dtype=np.int32,
            )
        ],
        255,
    )
    return mask


def test_pants_landmarks_keep_two_legs_separate_and_build_mesh():
    points, _ = detect_garment_landmarks_v2(_pants_mask(), "pants")
    assert points["hem_outer_left"][0] < points["hem_inner_left"][0]
    assert points["hem_inner_right"][0] < points["hem_outer_right"][0]
    assert points["crotch_left"][1] < points["knee_outer_left"][1] < points["hem_outer_left"][1]

    pose = PoseDetector._fallback_pose(600, 384, 0.0, "test")
    matched = match_garment_to_body(_pants_mask(), pose, garment_type="pants")
    src, dst, triangles, _ = build_anatomical_mesh(matched)
    assert len(triangles) > 0
    assert src.shape == dst.shape
    assert matched.body_dict["hem_outer_left"][1] > matched.body_dict["knee_outer_left"][1]


def test_skirt_and_shorts_have_distinct_body_landmark_schemas():
    skirt = match_garment_to_body(_skirt_mask(), PoseDetector._fallback_pose(600, 384, 0.0, "test"), garment_type="skirt")
    shorts = match_garment_to_body(_pants_mask(), PoseDetector._fallback_pose(600, 384, 0.0, "test"), garment_type="shorts")

    assert "hem_center" in skirt.body_dict
    assert "collar_center" not in skirt.body_dict
    assert "knee_outer_left" not in shorts.body_dict
    assert "crotch_left" in shorts.body_dict
    assert len(build_anatomical_mesh(skirt)[2]) > 0
    assert len(build_anatomical_mesh(shorts)[2]) > 0


def test_short_dress_uses_dress_geometry_and_a_knee_bounded_hem():
    pose = PoseDetector._fallback_pose(600, 384, 0.0, "test")
    matched = match_garment_to_body(_dress_mask(), pose, garment_type="short_dress")

    assert len(matched.names) == 26
    assert matched.hem_clipped is False
    assert matched.body_dict["hem_center"][1] < pose.landmarks["left_knee"][1]


@pytest.mark.parametrize(
    ("garment_type", "mask"),
    (("pants", _pants_mask()), ("shorts", _pants_mask()), ("skirt", _skirt_mask())),
)
def test_pipeline_renders_lower_garment_types(garment_type, mask):
    rgba = np.full((*mask.shape, 4), 220, dtype=np.uint8)
    rgba[:, :, :3] = (45, 80, 155)
    rgba[:, :, 3] = mask
    person = np.full((600, 384, 3), 190, dtype=np.uint8)
    config = ProcessingConfig(
        segmentation_method="alpha",
        human_parsing_backend="none",
        garment_type=garment_type,
        warp_method="mesh",
        enable_guided_filter=False,
        enable_old_garment_restore=False,
    )

    output = VirtualTryOnPipeline().run(person, rgba, config=config)
    assert output.result_rgb.shape == person.shape
    assert output.matched_landmarks.garment_type == garment_type
