from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from processing.body_validation import validate_person_coverage
from processing.pose_detection import PoseResult
from processing.preprocessing import load_image_rgb
from ui.sample_images import (
    classify_garment,
    collect_garment_examples,
    collect_person_examples,
)


def _visible_pose() -> PoseResult:
    points = {
        "left_shoulder": (150.0, 100.0),
        "right_shoulder": (250.0, 100.0),
        "left_elbow": (130.0, 190.0),
        "right_elbow": (270.0, 190.0),
        "left_wrist": (120.0, 260.0),
        "right_wrist": (280.0, 260.0),
        "left_hip": (170.0, 260.0),
        "right_hip": (230.0, 260.0),
        "left_knee": (175.0, 370.0),
        "right_knee": (225.0, 370.0),
        "left_ankle": (180.0, 470.0),
        "right_ankle": (220.0, 470.0),
        "left_foot": (178.0, 490.0),
        "right_foot": (222.0, 490.0),
    }
    return PoseResult(
        landmarks=points,
        visibility={name: 0.9 for name in points},
        image_shape=(512, 400),
    )


def test_sample_collection_supports_all_formats_and_uncapped_count(tmp_path, monkeypatch):
    import ui.sample_images as samples

    persons = tmp_path / "persons"
    garments = tmp_path / "garments"
    persons.mkdir()
    garments.mkdir()
    for index in range(8):
        (persons / f"person_{index}.jpg").touch()
    (persons / "ignored.gif").touch()
    for name in ("ao.png", "quan.jpeg", "vay.webp", "dam.jpg"):
        (garments / name).touch()
    (garments / "nested").mkdir()
    (garments / "nested" / "quan_ngan.JPEG").touch()
    monkeypatch.setattr(samples, "SAMPLES_DIR", tmp_path)

    assert len(collect_person_examples()) == 8
    assert len(collect_garment_examples()) == 5
    assert [Path(path).name for path in collect_garment_examples("shorts")] == ["quan_ngan.JPEG"]


def test_existing_garment_names_are_classified_into_requested_groups():
    root = Path("dataset") / "samples" / "garments"
    assert classify_garment(root / "dam.png", root) == "long_dress"
    assert classify_garment(root / "quan.png", root) == "pants"
    assert classify_garment(root / "vay.png", root) == "skirt"
    assert classify_garment(root / "dam_ngan.webp", root) == "short_dress"
    assert classify_garment(root / "quan_ngan.jpg", root) == "shorts"
    assert classify_garment(root / "đầm_ngắn.webp", root) == "short_dress"
    assert classify_garment(root / "quần_dài.jpeg", root) == "pants"
    assert classify_garment(root / "chân_váy.png", root) == "skirt"
    assert classify_garment(root / "00017_00.jpg", root) == "shirt"


def test_repository_samples_are_discovered_without_a_six_image_limit():
    persons = collect_person_examples()
    assert len(persons) > 6
    assert any(Path(path).name == "fullbody.png" for path in persons)
    assert any(Path(path).name == "dam.png" for path in collect_garment_examples("long_dress"))


def test_person_coverage_requires_visible_feet_for_full_length_garments():
    pose = _visible_pose()
    assert validate_person_coverage(pose, "pants") is None

    pose.landmarks["left_foot"] = (178.0, 511.0)
    issue = validate_person_coverage(pose, "long_dress")
    assert issue is not None
    assert "bàn chân/cổ chân" in issue
    assert "left_foot" in issue


def test_person_coverage_blocks_cropped_knees_but_allows_shirts():
    pose = _visible_pose()
    pose.visibility["left_knee"] = 0.1
    assert validate_person_coverage(pose, "short_sleeve") is None
    assert "đầu gối/hông" in validate_person_coverage(pose, "shorts")


def test_external_webp_upload_can_be_loaded(tmp_path):
    source = np.full((24, 32, 3), (30, 120, 210), dtype=np.uint8)
    path = tmp_path / "external_person.webp"
    Image.fromarray(source).save(path, format="WEBP")

    loaded = load_image_rgb(path)
    assert loaded.shape == source.shape
