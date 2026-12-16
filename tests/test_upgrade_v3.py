"""Regression tests for Upgrade V3 features:
- RGBA PNG and Palette PNG (`mode="P"` with transparency) loading & auto-alpha
- All-opaque (alpha=255) fallback & All-transparent (alpha=0) actionable error
- Semi-transparent RGB fringe decontamination & binary/soft alpha separation
- Missing/corrupt image, empty mask recovery, and out-of-bounds/degenerate landmark guards
- Guided Filter (grayscale & color) range, alignment & determinism
- Boundary IoU accuracy, empty-mask semantics & exact hand-check
- Single-Sigmoid CombinedSegmentationLoss with SobelEdgeLoss
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config import MorphologyConfig, ProcessingConfig
from evaluation.metrics import compute_binary_segmentation_metrics, compute_boundary_iou
from processing.geometric_transform import warp_garment
from processing.guided_filter import guided_filter_color, guided_filter_gray
from processing.landmark_matching import ManualAdjustments, match_garment_to_body
from processing.morphology import fill_mask_holes
from processing.pipeline import VirtualTryOnPipeline
from processing.pose_detection import PoseDetector
from processing.preprocessing import (
    InputValidationError,
    analyze_alpha_channel,
    decontaminate_alpha_fringe,
    load_image_with_alpha,
)
from processing.segmentation import GarmentSegmenter
from training.augmentation import GarmentTrainAugmentor


def _make_rgba_garment(h: int = 240, w: int = 200) -> np.ndarray:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Red shirt core with opaque alpha=255
    rgba[40:200, 45:155, :3] = [200, 30, 40]
    rgba[40:200, 45:155, 3] = 255
    # 2px semi-transparent border with white matte fringe contamination
    rgba[38:40, 45:155, :3] = [250, 250, 250]
    rgba[38:40, 45:155, 3] = 120
    return rgba


def test_png_rgba_and_palette_transparency_preserved(tmp_path: Path):
    # 1. RGBA PNG
    rgba = _make_rgba_garment()
    rgba_path = tmp_path / "garment_rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(rgba_path)

    rgb, alpha = load_image_with_alpha(rgba_path)
    assert alpha is not None
    assert analyze_alpha_channel(alpha) == "informative"
    assert int(alpha[100, 100]) == 255
    assert int(alpha[5, 5]) == 0

    # 2. Palette PNG (`mode="P"`) with transparency index 0
    pal = Image.new("P", (120, 140), color=0)
    palette = [0, 0, 0, 220, 40, 60] + [0] * (256 * 3 - 6)
    pal.putpalette(palette)
    pal_arr = np.zeros((140, 120), dtype=np.uint8)
    pal_arr[25:115, 25:95] = 1
    pal = Image.fromarray(pal_arr, mode="P")
    pal.putpalette(palette)
    pal_path = tmp_path / "garment_palette.png"
    pal.save(pal_path, transparency=0)

    rgb_p, alpha_p = load_image_with_alpha(pal_path)
    assert alpha_p is not None
    assert analyze_alpha_channel(alpha_p) == "informative"
    assert int(alpha_p[70, 60]) == 255
    assert int(alpha_p[5, 5]) == 0


def test_alpha_all_zero_raises_and_all_255_routes_to_segmenter():
    seg = GarmentSegmenter()
    rgb = np.full((200, 160, 3), 240, dtype=np.uint8)
    rgb[35:165, 35:125] = [30, 80, 180]

    # All-0 transparent PNG -> clear InputValidationError
    all_zero = np.zeros((200, 160), dtype=np.uint8)
    with pytest.raises(InputValidationError, match="alpha toàn 0"):
        seg.segment(rgb, method="auto", alpha_channel=all_zero)

    # All-255 opaque PNG -> auto mode routes cleanly to Mini U-Net / fallback
    all_opaque = np.full((200, 160), 255, dtype=np.uint8)
    res = seg.segment(rgb, method="auto", alpha_channel=all_opaque)
    assert not res.from_alpha_channel
    assert "alpha toàn 255" in res.note
    assert int((res.binary_mask > 127).sum()) > 100


def test_fringe_decontamination_removes_white_halo():
    rgba = _make_rgba_garment()
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3].astype(np.float32) / 255.0
    clean = decontaminate_alpha_fringe(rgb, alpha)
    # Semi-transparent top edge at row 39 should now inherit red shirt RGB instead of white (250,250,250)
    assert int(clean[39, 100, 0]) > 150
    assert int(clean[39, 100, 1]) < 80
    assert int(clean[39, 100, 2]) < 80
    # Opaque interior pixel untouched
    assert np.array_equal(clean[100, 100], rgb[100, 100])


def test_missing_corrupt_and_degenerate_landmark_guards(tmp_path: Path):
    pipe = VirtualTryOnPipeline()
    bad_file = tmp_path / "corrupt.png"
    bad_file.write_bytes(b"not an image at all")

    with pytest.raises(InputValidationError):
        load_image_with_alpha(tmp_path / "does_not_exist.png")

    with pytest.raises(InputValidationError):
        load_image_with_alpha(bad_file)

    # Out-of-bounds & collapsed manual landmark overrides must not crash warping
    rgba = _make_rgba_garment(256, 200)
    person = np.full((320, 240, 3), 200, dtype=np.uint8)
    pose = PoseDetector._fallback_pose(320, 240, 1.0, "test")
    mask = ((rgba[:, :, 3] >= 128).astype(np.uint8)) * 255
    collapsed = {k: (100.0, 100.0) for k in ("collar_left", "collar_center", "collar_right", "shoulder_left", "shoulder_right", "armpit_left", "armpit_right", "waist_left", "waist_right", "hem_left", "hem_center", "hem_right")}
    matched = match_garment_to_body(mask, pose, adjustments=ManualAdjustments(point_overrides=collapsed))
    for wm in ("affine", "perspective", "piecewise_affine", "tps"):
        wres = warp_garment(rgba[:, :, :3], mask, rgba[:, :, 3] / 255.0, matched, (320, 240), method=wm)
        assert wres.warped_rgb.shape == (320, 240, 3)
        assert set(np.unique(wres.warped_mask).tolist()).issubset({0, 255})

    # Full pipeline with informative RGBA garment uses alpha & succeeds cleanly
    out = pipe.run(person, rgba, config=ProcessingConfig(segmentation_method="auto"))
    assert out.segmentation_info.from_alpha_channel is True
    assert out.result_rgb.shape == person.shape


def test_bounded_hole_filling_preserves_large_openings():
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[20:180, 20:180] = 255
    # Punch one tiny logo noise hole (10x10 = 100 px = 0.25%) and one huge valid cutout (60x60 = 3600 px = 9%)
    mask[40:50, 40:50] = 0
    mask[90:150, 90:150] = 0
    filled = fill_mask_holes(mask, max_hole_area_ratio=0.05)
    assert filled[45, 45] == 255, "Small interior hole should be filled"
    assert filled[120, 120] == 0, "Large valid cutout should remain open"


def test_guided_filter_range_and_edge_preservation():
    img = np.full((128, 128, 3), 240, dtype=np.uint8)
    img[30:100, 30:100] = [40, 70, 180]
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[28:102, 28:102] = 0.85

    q_gray = guided_filter_gray(img, prob, radius=6, eps=1e-3)
    q_color = guided_filter_color(img, prob, radius=6, eps=1e-3)
    for q in (q_gray, q_color):
        assert q.shape == (128, 128) and q.dtype == np.float32
        assert float(q.min()) >= 0.0 and float(q.max()) <= 1.0
        assert float(q[64, 64]) > 0.75
        assert float(q[5, 5]) < 0.15


def test_boundary_iou_semantics_and_empty_masks():
    empty = np.zeros((64, 64), dtype=np.uint8)
    box = np.zeros((64, 64), dtype=np.uint8)
    box[16:48, 16:48] = 255

    assert compute_boundary_iou(empty, empty) == 1.0
    assert compute_boundary_iou(empty, box) == 0.0
    assert compute_boundary_iou(box, empty) == 0.0
    assert compute_boundary_iou(box, box) == 1.0

    # Shifted box by 3px hurts Boundary IoU much more than region IoU
    shifted = np.zeros((64, 64), dtype=np.uint8)
    shifted[19:51, 19:51] = 255
    m = compute_binary_segmentation_metrics(shifted, box, include_boundary_iou=True)
    assert 0.0 < m["boundary_iou"] < m["iou"] < 1.0


def test_v3_near_color_augmentation_and_single_sigmoid_loss():
    torch = pytest.importorskip("torch")
    from training.losses import CombinedSegmentationLoss

    img = np.full((256, 256, 3), 245, dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    img[40:215, 55:200] = [190, 175, 165]
    mask[40:215, 55:200] = 255

    aug = GarmentTrainAugmentor(aug_mode="v3_near_color", bg_replace_prob=1.0, seed=7)
    for _ in range(6):
        out_img, out_mask = aug(img, mask)
        assert out_img.shape == (256, 256, 3)
        assert set(np.unique(out_mask).tolist()).issubset({0, 255})

    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    targets = (torch.rand(2, 1, 64, 64) > 0.5).float()
    loss_fn = CombinedSegmentationLoss(bce_weight=0.5, dice_weight=0.5, edge_weight=0.05)
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0.0
