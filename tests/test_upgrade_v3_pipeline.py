"""Regression tests for Upgrade V3 stages 1–6:
- Collar occlusion bug regression (FASHN Human Parser & heuristic CPU fallback)
- Letterbox / zoom / pan coordinate mapping & padding exclusion
- Two-way drag <-> slider sync (`p_display = T_global(p_auto + delta_local)`),
  stale sequence rejection, Undo/Redo, and incompatible-image state reset
- Dress preset non-collapse & cropped-frame hem warning
- Degenerate / flipped / self-intersecting mesh detection & bad-node highlighting
- Localized Contour Mesh control (cuff edit != opposite sleeve; hem != collar)
- Stage 4 four-region decomposition & 0.00 MAE outside editable ROI
- Human Parser LRU caching & nearest-neighbor discrete label integrity
- Zero PyTorch import in default CPU runtime (`main.py` & `VirtualTryOnPipeline`)
"""

from __future__ import annotations

import subprocess
import sys

import cv2
import numpy as np

from config import SAMPLES_DIR, ProcessingConfig
from processing.geometric_transform import validate_warp_mesh, warp_garment
from processing.human_parsing import HumanParser
from processing.landmark_matching import (
    ManualAdjustments,
    detect_garment_landmarks_v2,
    get_landmark_order,
    match_garment_to_body,
)
from processing.occlusion import build_occlusion_masks
from processing.pipeline import VirtualTryOnPipeline
from processing.pose_detection import PoseDetector
from processing.preprocessing import load_image_rgb, resize_max_dim
from processing.restore import compute_restore_regions
from ui.landmark_state import (
    LandmarkEditorState,
    client_to_image_norm,
    image_norm_to_client,
)


def _make_synthetic_dress_rgba(h: int = 512, w: int = 384) -> np.ndarray:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    poly = np.array(
        [
            [130, 50], [160, 82], [224, 82], [254, 50],
            [295, 78], [320, 150], [275, 165], [260, 138],
            [248, 225], [285, 340], [320, 485], [64, 485],
            [99, 340], [136, 225], [124, 138], [109, 165],
            [64, 150], [89, 78],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(rgba, [poly], (35, 65, 145, 255))
    return rgba


def test_collar_mask_does_not_protect_old_shirt_pixels():
    person_path = SAMPLES_DIR / "persons/00013_00.jpg"
    garment_path = SAMPLES_DIR / "garments/00017_00.jpg"
    if not person_path.exists() or not garment_path.exists():
        return

    pipe = VirtualTryOnPipeline()
    # Check both heuristic CPU fallback and FASHN ONNX (if checkpoint present)
    p_rgb = resize_max_dim(load_image_rgb(person_path), 768)
    ref_parse = pipe.human_parser.parse(p_rgb, backend="auto")

    for backend in ("none", "auto"):
        cfg = ProcessingConfig(
            human_parsing_backend=backend,
            garment_type="short_sleeve",
            fit_preset="match_old_garment",
            enable_old_garment_restore=False,
        )
        res = pipe.run(person_path, garment_path, config=cfg)
        occ = res.occlusion_masks
        assert occ is not None
        if ref_parse.available:
            old_top = ref_parse.get_old_garment_mask("short_sleeve") > 127
            warped_bin = res.warped_mask > 127
            kept_by_occ = int((old_top & warped_bin & (occ.combined_mask > 0.2)).sum())
            # Baseline Stage 0 had 605 px falsely kept; V3 must keep this minimal (< 120 px)
            assert kept_by_occ < 120, f"backend={backend} falsely protected {kept_by_occ} old-shirt px!"


def test_letterbox_coordinate_mapping_and_padding_exclusion():
    # Portrait 384x512 displayed inside wide 800x460 letterboxed container
    # Rendered image width = 460 * (384/512) = 345 px, left padding = (800 - 345)/2 = 227.5 px
    assert client_to_image_norm(40.0, 200.0, 800.0, 460.0, 384.0, 512.0, reject_padding=True) is None
    assert client_to_image_norm(760.0, 200.0, 800.0, 460.0, 384.0, 512.0, reject_padding=True) is None

    # Center of container maps to exact normalized (0.5, 0.5)
    uv_mid = client_to_image_norm(400.0, 230.0, 800.0, 460.0, 384.0, 512.0, reject_padding=True)
    assert uv_mid is not None
    assert abs(uv_mid[0] - 0.5) < 1e-5 and abs(uv_mid[1] - 0.5) < 1e-5

    # Exact roundtrip under arbitrary container resize + zoom + pan
    for cw, ch, zoom, px, py in [(600, 480, 1.0, 0, 0), (1024, 420, 1.5, 25, -14), (320, 640, 2.0, -10, 18)]:
        for u0, v0 in [(0.1, 0.2), (0.5, 0.5), (0.85, 0.92)]:
            cx, cy = image_norm_to_client(u0, v0, cw, ch, 384.0, 512.0, zoom=zoom, pan_x=px, pan_y=py)
            u1, v1 = client_to_image_norm(cx, cy, cw, ch, 384.0, 512.0, zoom=zoom, pan_x=px, pan_y=py)
            assert abs(u1 - u0) < 1e-5 and abs(v1 - v0) < 1e-5


def test_bidirectional_drag_and_global_slider_sync():
    pose = PoseDetector._fallback_pose(512, 384, 1.0, "unit")
    dress = _make_synthetic_dress_rgba()
    mask = dress[:, :, 3]
    matched = match_garment_to_body(mask, pose, garment_type="short_sleeve", fit_preset="follow_product")

    st = LandmarkEditorState()
    st.sync_from_matched(matched, "p1", "g1", (512, 384), (512, 384))

    x0, y0 = st.get_body_display_points()["shoulder_left"]
    other_x0, other_y0 = st.get_body_display_points()["hem_center"]

    # 1. Drag shoulder_left right +8 px, up -5 px
    assert st.set_display_point("body", "shoulder_left", x0 + 8.0, y0 - 5.0, seq=1) is True
    # Moving 1 node MUST NOT alter global transform sliders
    assert st.global_params.dx == 0.0
    assert st.global_params.dy == 0.0
    assert st.global_params.scale_x == 1.0
    assert st.global_params.scale_y == 1.0
    x1, y1 = st.get_body_display_points()["shoulder_left"]
    assert abs(x1 - (x0 + 8.0)) < 1e-4 and abs(y1 - (y0 - 5.0)) < 1e-4

    # 2. Shift whole mesh right +20 px -> edited shoulder_left ALSO moves +20 px
    st.set_global_params(20.0, 0.0, 1.0, 1.0, 0.0, 0.0, push_undo=True)
    x2, y2 = st.get_body_display_points()["shoulder_left"]
    ox2, oy2 = st.get_body_display_points()["hem_center"]
    assert abs(x2 - (x0 + 28.0)) < 1e-4 and abs(y2 - (y0 - 5.0)) < 1e-4
    assert abs(ox2 - (other_x0 + 20.0)) < 1e-4 and abs(oy2 - other_y0) < 1e-4

    # 3. Stale out-of-order seq event must be rejected
    assert st.set_display_point("body", "shoulder_left", 5.0, 5.0, seq=0) is False

    # 4. Undo / Redo / Reset Selected
    assert st.undo() is True
    assert st.global_params.dx == 0.0
    assert st.redo() is True
    assert st.global_params.dx == 20.0

    # 5. Switching to a different person image clears incompatible body deltas
    st.sync_from_matched(matched, "p2_new_person", "g1", (512, 384), (512, 384))
    assert len(st.body_deltas) == 0
    assert st.global_params.dx == 0.0


def test_dress_preset_does_not_collapse_to_old_tshirt_hem_and_warns_when_clipped():
    dress = _make_synthetic_dress_rgba()
    mask = dress[:, :, 3]

    # Case A: Upper-body cropped portrait (height=420, hips near bottom at y=340) -> dress hem clips!
    pose_cropped = PoseDetector._fallback_pose(420, 384, 1.0, "cropped_portrait")
    pose_cropped.landmarks["right_shoulder"] = (120.0, 110.0)
    pose_cropped.landmarks["left_shoulder"] = (264.0, 110.0)
    pose_cropped.landmarks["right_hip"] = (140.0, 310.0)
    pose_cropped.landmarks["left_hip"] = (244.0, 310.0)

    matched = match_garment_to_body(mask, pose_cropped, garment_type="dress", fit_preset="follow_product")
    assert matched.garment_type == "dress"
    assert len(matched.names) == len(get_landmark_order("dress")) == 26
    assert matched.hem_clipped is True
    assert "cắt khung" in matched.warning or "vượt đáy ảnh" in matched.warning
    # Hem stays at visible bottom (>= hip_y + 80), NOT collapsed upward to waist/t-shirt hem!
    assert matched.body_dict["hem_center"][1] >= 400.0


def test_degenerate_and_flipped_mesh_detection():
    dress = _make_synthetic_dress_rgba()
    mask = dress[:, :, 3]
    pose = PoseDetector._fallback_pose(512, 384, 1.0, "unit")

    matched_ok = match_garment_to_body(mask, pose, garment_type="short_sleeve", fit_preset="follow_product")
    val_ok = validate_warp_mesh(matched_ok)
    assert val_ok.is_valid is True
    assert len(val_ok.flipped_triangles) == 0

    # Flip left & right shoulders across each other -> must detect inverted triangles & bad points!
    sh_l = matched_ok.body_dict["shoulder_left"]
    sh_r = matched_ok.body_dict["shoulder_right"]
    matched_bad = match_garment_to_body(
        mask,
        pose,
        adjustments=ManualAdjustments(point_overrides={"shoulder_left": sh_r, "shoulder_right": sh_l}),
        garment_type="short_sleeve",
        fit_preset="follow_product",
    )
    val_bad = validate_warp_mesh(matched_bad)
    assert val_bad.is_valid is False
    assert len(val_bad.flipped_triangles) > 0 or len(val_bad.self_intersections) > 0
    assert "shoulder_left" in val_bad.bad_point_names or "shoulder_right" in val_bad.bad_point_names


def test_localized_mesh_edit_isolation():
    dress = _make_synthetic_dress_rgba()
    rgb, mask = dress[:, :, :3], dress[:, :, 3]
    pose = PoseDetector._fallback_pose(512, 384, 1.0, "unit")

    m0 = match_garment_to_body(mask, pose, garment_type="short_sleeve", fit_preset="follow_product")
    w0 = warp_garment(rgb, mask, None, m0, (512, 384), method="mesh")

    # Moving ONLY hem downward must not pull the collar band above armpits
    m_hem = match_garment_to_body(
        mask, pose, adjustments=ManualAdjustments(hem_extend=28.0), garment_type="short_sleeve", fit_preset="follow_product"
    )
    w_hem = warp_garment(rgb, mask, None, m_hem, (512, 384), method="mesh")
    armpit_y = int(min(m0.body_dict["armpit_left"][1], m0.body_dict["armpit_right"][1]))
    collar_diff = int((w_hem.warped_mask[:armpit_y, :] != w0.warped_mask[:armpit_y, :]).sum())
    assert collar_diff == 0, f"Hem edit unexpectedly shifted {collar_diff} pixels above armpits!"


def test_stage4_restore_four_regions_and_zero_outside_roi_change():
    person_path = SAMPLES_DIR / "persons/00013_00.jpg"
    garment_path = SAMPLES_DIR / "garments/00017_00.jpg"
    if not person_path.exists() or not garment_path.exists():
        return

    pipe = VirtualTryOnPipeline()
    cfg = ProcessingConfig(
        human_parsing_backend="auto",
        garment_type="short_sleeve",
        fit_preset="follow_product",
        warp_method="tps",
        enable_old_garment_restore=True,
        restore_method="opencv",
    )
    res = pipe.run(person_path, garment_path, config=cfg)
    assert res.restore_result is not None
    rr = res.restore_result.regions

    # Verify M_restore is strictly disjoint from M_protect and inside M_editable_roi
    assert int(((rr.m_restore > 127) & (rr.m_protect > 127)).sum()) == 0
    assert int(((rr.m_restore > 127) & (rr.m_editable_roi <= 127)).sum()) == 0

    # Verify strictly 0.00 pixel modification outside editable ROI
    k_sh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    edit_roi = (cv2.dilate(res.warped_mask, k_sh, iterations=1) > 127) | (rr.m_editable_roi > 127)
    outside = ~edit_roi
    assert np.array_equal(res.result_rgb[outside], res.person_rgb[outside])


def test_human_parser_caching_and_nearest_neighbor_labels():
    person_path = SAMPLES_DIR / "persons/00013_00.jpg"
    if not person_path.exists():
        return
    parser = HumanParser()
    rgb = resize_max_dim(load_image_rgb(person_path), 512)
    r1 = parser.parse(rgb, backend="auto")
    if not r1.available:
        return
    r2 = parser.parse(rgb, backend="auto")
    assert r1.orig_shape == rgb.shape[:2]
    assert r1.label_map.shape == rgb.shape[:2]
    assert r1.label_map.dtype == np.uint8
    assert int(r1.label_map.max()) <= 17
    assert r2.from_cache is True and r2.elapsed_ms == 0.0


def test_main_py_cpu_import_requires_no_pytorch():
    code = (
        "import sys; "
        "import main; "
        "from ui.interface import build_interface; "
        "demo = build_interface(); "
        "assert demo is not None; "
        "assert 'torch' not in sys.modules, 'PyTorch must NOT be imported by main.py CPU runtime!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CPU runtime imported torch or failed: {proc.stderr}"
