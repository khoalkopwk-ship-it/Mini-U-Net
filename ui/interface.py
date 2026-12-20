"""Gradio 6 web interface for Mini-U-Net Virtual Try-On V5 Stage A.

Interactive UI features retained from V3:
- Official Gradio 6 dual-SVG drag-and-drop landmark canvas (`gr.HTML` with
  `html_template`, `css_template`, `js_on_load`, and `trigger("input", ...)`).
  Supports both mouse & touch, zoom (100/150/200%), letterbox-safe exact
  `getScreenCTM().inverse()` mapping, and simultaneous source (garment) +
  target (person) node editing.
- True two-way synchronization between dragged nodes and X/Y + global sliders
  using `p_display = T_global(p_auto + delta_local)` with analytic inverse.
- Fast drag/release re-rendering from cached `PreparedTryOnContext` (never
  re-runs Mini U-Net, Guided Filter, MediaPipe Pose, or Human Parsing on drag)
  with monotonic sequence guard against stale preview overwrites.
- Undo / Redo per drag, Reset Selected Node, Reset All, and last-valid-preview
  retention when user drags create an invalid/flipped mesh.
- Full controls for Garment Type (`short_sleeve`, `long_sleeve`, `dress`),
  Fit Preset (`match_old_garment`, `follow_product`), Human Parsing backend,
  Warp Method (`tps`, `mesh`, `piecewise_affine`, `perspective`, `affine`),
  and Exposed Old-Garment Restoration (`auto`, `opencv`, `lama_onnx`, `none`).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np

from config import (
    DEFAULT_PROCESSING_CONFIG,
    MorphologyConfig,
    OUTPUT_DIR,
    ProcessingConfig,
    ensure_directories,
)
from processing.landmark_matching import get_landmark_order
from processing.pipeline import PreparedTryOnContext, TryOnOutput, VirtualTryOnPipeline
from processing.preprocessing import InputValidationError
from processing.body_validation import validate_person_coverage
from ui.interactive_canvas import (
    create_interactive_landmark_canvas,
    encode_rgb_to_data_uri,
    serialize_canvas_value,
)
from ui.landmark_state import LandmarkEditorState
from ui.sample_images import (
    GARMENT_CATEGORIES,
    collect_garment_examples,
    collect_person_examples,
    garment_category_for_type,
)


def _collect_examples() -> Tuple[List[str], List[str]]:
    return collect_person_examples(), collect_garment_examples()


def _format_timings_markdown(
    out: TryOnOutput,
    warp_method: str,
) -> str:
    rows = "\n".join(
        f"| `{stage}` | {ms:.2f} ms |" for stage, ms in out.timings_ms.items()
    )
    parsing_backend = out.human_parsing.backend_used if out.human_parsing else "none"
    occ_backend = out.occlusion_masks.backend_used if out.occlusion_masks else "off"
    mesh_status = (
        "Hợp lệ (0 lỗi)"
        if (out.warp_validation is None or out.warp_validation.is_valid)
        else f"⚠ {out.warp_validation.warning}"
    )
    return (
        f"### Thông số xử lý (CPU Pipeline)\n"
        f"- **Tổng thời gian:** `{out.total_ms:.1f} ms` ({1000.0 / max(1.0, out.total_ms):.2f} FPS)\n"
        f"- **Phân đoạn áo:** `{out.segmentation_info.method_used}`\n"
        f"- **Human Parsing / Occlusion:** `{parsing_backend}` / `{occ_backend}`\n"
        f"- **Loại đồ / Preset / Warp:** `{out.matched_landmarks.garment_type}` · `{out.matched_landmarks.fit_preset}` · `{warp_method}`\n"
        f"- **Kiểm tra lưới warp:** {mesh_status}\n"
        f"- **Ghi chú:** {out.notes}\n\n"
        f"| Giai đoạn | Thời gian |\n|---|---:|\n{rows}\n"
    )


def _save_download_png(result_rgb: np.ndarray) -> str:
    dl_dir = OUTPUT_DIR / "tryon_results"
    dl_dir.mkdir(parents=True, exist_ok=True)
    dl_path = Path(tempfile.mktemp(prefix="tryon_v3_", suffix=".png", dir=str(dl_dir)))
    cv2.imwrite(str(dl_path), cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR))
    return str(dl_path)


def _make_landmarks_pair(out: TryOnOutput) -> np.ndarray:
    gh, gw = out.garment_landmarks_vis.shape[:2]
    bh, bw = out.body_targets_vis.shape[:2]
    target_h = max(gh, bh)
    g_vis_r = cv2.resize(out.garment_landmarks_vis, (int(gw * target_h / gh), target_h))
    b_vis_r = cv2.resize(out.body_targets_vis, (int(bw * target_h / bh), target_h))
    return np.hstack([g_vis_r, b_vis_r])


def build_interface() -> gr.Blocks:
    """Create the Gradio 6 Blocks application for Mini-U-Net Virtual Try-On V5."""
    ensure_directories()
    pipeline = VirtualTryOnPipeline()
    person_examples = collect_person_examples()
    default_cfg = DEFAULT_PROCESSING_CONFIG
    garment_examples = collect_garment_examples(garment_category_for_type(default_cfg.garment_type))

    def _select_gallery_sample(paths: List[str], evt: gr.SelectData) -> Optional[str]:
        index = evt.index
        if isinstance(index, (tuple, list)):
            index = index[0] if index else -1
        if isinstance(index, int) and 0 <= index < len(paths):
            return paths[index]
        return None

    def _update_garment_gallery(garment_type: str):
        category = garment_category_for_type(garment_type)
        examples = collect_garment_examples(category)
        return gr.update(value=examples, label=f"Mẫu {GARMENT_CATEGORIES[category]}"), examples

    def _build_cfg(
        seg_method: str,
        prob_thresh: float,
        enable_guided_filter: bool,
        guided_radius: int,
        use_morphology: bool,
        human_parsing_backend: str,
        garment_type: str,
        fit_preset: str,
        warp_method: str,
        enable_color: bool,
        color_method: str,
        color_strength: float,
        enable_occlusion: bool,
        enable_restore: bool,
        restore_method: str,
        blending_method: str,
        feather_radius: int,
    ) -> ProcessingConfig:
        return ProcessingConfig(
            segmentation_method=seg_method,
            enable_guided_filter=bool(enable_guided_filter),
            guided_filter_radius=int(guided_radius),
            guided_filter_eps=default_cfg.guided_filter_eps,
            human_parsing_backend=human_parsing_backend,
            garment_type=garment_type,
            fit_preset=fit_preset,
            warp_method=warp_method,
            enable_color_correction=bool(enable_color),
            color_correction_method=color_method,
            color_strength=float(color_strength),
            enable_occlusion=bool(enable_occlusion),
            enable_old_garment_restore=bool(enable_restore),
            restore_method=restore_method,
            blending_method=blending_method,
            feather_radius=int(feather_radius),
            use_morphology=bool(use_morphology),
            morphology=MorphologyConfig(prob_threshold=float(prob_thresh)),
        )

    def _render_and_pack(
        ctx: PreparedTryOnContext,
        editor_state: LandmarkEditorState,
        session_cache: dict,
        cfg: ProcessingConfig,
        fallback_invalid: bool = True,
    ):
        result_signature = (
            ctx.person_sig,
            ctx.garment_sig,
            repr(cfg),
        )
        if session_cache.get("last_valid_signature") != result_signature:
            session_cache.pop("last_valid_result", None)
            session_cache.pop("last_valid_comparison", None)
            session_cache["last_valid_signature"] = result_signature

        adj = editor_state.to_adjustments()
        out = pipeline.render_from_context(ctx, config=cfg, adjustments=adj)

        # Keep last valid preview if user dragged nodes into a flipped/degenerate mesh
        mesh_invalid = bool(out.warp_validation and not out.warp_validation.is_valid)
        editor_state.bad_points = list(out.warp_validation.bad_point_names) if mesh_invalid else []
        warn_parts = []
        if out.matched_landmarks.warning:
            warn_parts.append(out.matched_landmarks.warning)
        if mesh_invalid and out.warp_validation:
            warn_parts.append(
                f"Biến dạng lưới không hợp lệ ({out.warp_validation.warning}) — giữ preview hợp lệ gần nhất và đánh dấu điểm đỏ."
            )
        editor_state.warning = " | ".join(warn_parts)

        if mesh_invalid and fallback_invalid and session_cache.get("last_valid_result") is not None:
            result_to_show = session_cache["last_valid_result"]
            comp_to_show = session_cache["last_valid_comparison"]
        else:
            result_to_show = out.result_rgb
            comp_to_show = out.comparison_rgb
            if not mesh_invalid:
                session_cache["last_valid_result"] = out.result_rgb
                session_cache["last_valid_comparison"] = out.comparison_rgb
                session_cache["last_valid_signature"] = result_signature

        # Encode background data URIs once per cached image pair
        uri_key = f"{ctx.person_sig}|{ctx.garment_sig}"
        if session_cache.get("uri_key") != uri_key:
            session_cache["uri_key"] = uri_key
            session_cache["garment_uri"] = encode_rgb_to_data_uri(ctx.garment_rgb)
            session_cache["person_uri"] = encode_rgb_to_data_uri(ctx.person_rgb)

        canvas_payload = editor_state.build_canvas_payload(
            garment_data_uri=session_cache["garment_uri"],
            person_data_uri=session_cache["person_uri"],
        )
        canvas_html_val = serialize_canvas_value(canvas_payload)

        sel_x, sel_y = editor_state.get_selected_display_xy()
        max_w = max(ctx.person_rgb.shape[1], ctx.garment_rgb.shape[1])
        max_h = max(ctx.person_rgb.shape[0], ctx.garment_rgb.shape[0])
        pt_choices = get_landmark_order(editor_state.garment_type)

        eff_alpha_u8 = (
            np.clip(out.effective_alpha * 255.0, 0, 255).astype(np.uint8)
            if out.effective_alpha is not None
            else out.warped_mask
        )
        restore_vis = getattr(out, "restore_vis", None)
        if restore_vis is None:
            restore_vis = out.human_parsing_vis if out.human_parsing_vis is not None else out.occlusion_vis

        dl_path = _save_download_png(result_to_show)
        timing_md = _format_timings_markdown(out, cfg.warp_method)
        landmarks_pair = _make_landmarks_pair(out)
        status_md = (
            f"Đang chọn: **{'Ảnh Người (Target)' if editor_state.selected_side == 'body' else 'Ảnh Áo (Source)'}** · "
            f"`{editor_state.selected_point}` → `({sel_x:.1f}, {sel_y:.1f})` | "
            f"Undo: `{len(editor_state.undo_stack)}` · Redo: `{len(editor_state.redo_stack)}`"
        )
        if editor_state.warning:
            status_md += f"\n\n> ⚠ {editor_state.warning}"

        return (
            editor_state,
            session_cache,
            result_to_show,
            comp_to_show,
            out.raw_mask,
            out.refined_mask,
            out.human_parsing_vis,
            out.occlusion_vis,
            eff_alpha_u8,
            restore_vis,
            landmarks_pair,
            out.warped_garment_rgb,
            timing_md,
            dl_path,
            canvas_html_val,
            editor_state.selected_side,
            gr.Dropdown(choices=pt_choices, value=editor_state.selected_point),
            gr.Slider(minimum=0, maximum=max_w, value=round(sel_x, 1)),
            gr.Slider(minimum=0, maximum=max_h, value=round(sel_y, 1)),
            status_md,
        )

    def run_full_tryon(
        person_img: Optional[str],
        garment_img: Optional[str],
        seg_method: str,
        prob_thresh: float,
        enable_guided_filter: bool,
        guided_radius: int,
        use_morphology: bool,
        human_parsing_backend: str,
        garment_type: str,
        fit_preset: str,
        warp_method: str,
        enable_color: bool,
        color_method: str,
        color_strength: float,
        enable_occlusion: bool,
        enable_restore: bool,
        restore_method: str,
        blending_method: str,
        feather_radius: int,
        dx: float,
        dy: float,
        scale_x: float,
        scale_y: float,
        shoulder_lift: float,
        hem_extend: float,
        editor_state: LandmarkEditorState,
        session_cache: dict,
    ):
        if not person_img or not garment_img:
            raise gr.Error("Vui lòng chọn hoặc tải lên cả ảnh người và ảnh trang phục.")

        cfg = _build_cfg(
            seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
            human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
            color_method, color_strength, enable_occlusion, enable_restore, restore_method,
            blending_method, feather_radius,
        )
        try:
            ctx = pipeline.prepare_context(person_img, garment_img, config=cfg)
            coverage_error = validate_person_coverage(ctx.pose, garment_type)
            if coverage_error:
                raise InputValidationError(coverage_error)
            # First run auto landmark detection to sync auto coordinates & schema
            base_out = pipeline.render_from_context(ctx, config=cfg, adjustments=None)
        except InputValidationError as exc:
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            raise gr.Error(
                f"Lỗi xử lý ảnh đầu vào ({type(exc).__name__}): {exc}."
            ) from exc

        session_cache = dict(session_cache or {})
        session_cache["ctx"] = ctx
        editor_state = editor_state or LandmarkEditorState()
        editor_state.sync_from_matched(
            base_out.matched_landmarks,
            person_sig=ctx.person_sig,
            garment_sig=ctx.garment_sig,
            person_hw=ctx.person_rgb.shape[:2],
            garment_hw=ctx.garment_rgb.shape[:2],
        )
        editor_state.set_global_params(dx, dy, scale_x, scale_y, shoulder_lift, hem_extend, push_undo=False)
        return _render_and_pack(ctx, editor_state, session_cache, cfg, fallback_invalid=False)

    def _require_ctx(session_cache: dict) -> Optional[PreparedTryOnContext]:
        if not session_cache:
            return None
        return session_cache.get("ctx")

    def on_canvas_interaction(
        seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
        human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
        color_method, color_strength, enable_occlusion, enable_restore, restore_method,
        blending_method, feather_radius,
        editor_state: LandmarkEditorState,
        session_cache: dict,
        evt: gr.EventData,
    ):
        ctx = _require_ctx(session_cache)
        if ctx is None or not editor_state.body_auto:
            return tuple([gr.update()] * 20)

        data = evt._data if isinstance(evt._data, dict) else {}
        ev_type = data.get("event", "select")
        side = data.get("side", "body")
        point_id = data.get("point_id", editor_state.selected_point)
        seq = data.get("seq")

        if ev_type == "select":
            if not editor_state.accept_seq(seq):
                return tuple([gr.update()] * 20)
            sx, sy = editor_state.select_node(side, point_id)
            canvas_html_val = serialize_canvas_value(
                editor_state.build_canvas_payload(
                    session_cache.get("garment_uri", ""),
                    session_cache.get("person_uri", ""),
                )
            )
            status_md = (
                f"Đã chọn: **{'Ảnh Người (Target)' if side == 'body' else 'Ảnh Áo (Source)'}** · "
                f"`{point_id}` → `({sx:.1f}, {sy:.1f})`"
            )
            # Only update selector, sliders, canvas highlight, and status — zero re-warp needed!
            out = [gr.update()] * 20
            out[0] = editor_state
            out[14] = canvas_html_val
            out[15] = editor_state.selected_side
            out[16] = point_id
            out[17] = round(sx, 1)
            out[18] = round(sy, 1)
            out[19] = status_md
            return tuple(out)

        # Drag completed -> update local delta via T_global^{-1} & re-render from cached context!
        x = float(data.get("x", 0.0))
        y = float(data.get("y", 0.0))
        changed = editor_state.set_display_point(side, point_id, x, y, push_undo=True, seq=seq)
        if not changed:
            # Stale event rejected cleanly
            return tuple([gr.update()] * 20)

        cfg = _build_cfg(
            seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
            human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
            color_method, color_strength, enable_occlusion, enable_restore, restore_method,
            blending_method, feather_radius,
        )
        return _render_and_pack(ctx, editor_state, session_cache, cfg, fallback_invalid=True)

    def on_node_xy_slider_change(
        side: str,
        point_id: str,
        nx: float,
        ny: float,
        seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
        human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
        color_method, color_strength, enable_occlusion, enable_restore, restore_method,
        blending_method, feather_radius,
        editor_state: LandmarkEditorState,
        session_cache: dict,
    ):
        ctx = _require_ctx(session_cache)
        if ctx is None or not editor_state.body_auto:
            return tuple([gr.update()] * 20)
        editor_state.set_display_point(side, point_id, float(nx), float(ny), push_undo=True)
        cfg = _build_cfg(
            seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
            human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
            color_method, color_strength, enable_occlusion, enable_restore, restore_method,
            blending_method, feather_radius,
        )
        return _render_and_pack(ctx, editor_state, session_cache, cfg, fallback_invalid=True)

    def on_select_dropdown_change(
        side: str,
        point_id: str,
        editor_state: LandmarkEditorState,
        session_cache: dict,
    ):
        if not editor_state.body_auto:
            return editor_state, gr.update(), gr.update(), gr.update(), gr.update()
        sx, sy = editor_state.select_node(side, point_id)
        canvas_val = serialize_canvas_value(
            editor_state.build_canvas_payload(
                session_cache.get("garment_uri", ""),
                session_cache.get("person_uri", ""),
            )
        )
        status_md = (
            f"Đang chọn: **{'Ảnh Người (Target)' if side == 'body' else 'Ảnh Áo (Source)'}** · "
            f"`{point_id}` → `({sx:.1f}, {sy:.1f})`"
        )
        return editor_state, canvas_val, round(sx, 1), round(sy, 1), status_md

    def on_global_sliders_change(
        dx, dy, scale_x, scale_y, shoulder_lift, hem_extend,
        seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
        human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
        color_method, color_strength, enable_occlusion, enable_restore, restore_method,
        blending_method, feather_radius,
        editor_state: LandmarkEditorState,
        session_cache: dict,
    ):
        ctx = _require_ctx(session_cache)
        if ctx is None or not editor_state.body_auto:
            return tuple([gr.update()] * 20)
        editor_state.set_global_params(dx, dy, scale_x, scale_y, shoulder_lift, hem_extend, push_undo=True)
        cfg = _build_cfg(
            seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
            human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
            color_method, color_strength, enable_occlusion, enable_restore, restore_method,
            blending_method, feather_radius,
        )
        return _render_and_pack(ctx, editor_state, session_cache, cfg, fallback_invalid=True)

    def _run_history_action(
        action: str,
        seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
        human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
        color_method, color_strength, enable_occlusion, enable_restore, restore_method,
        blending_method, feather_radius,
        editor_state: LandmarkEditorState,
        session_cache: dict,
    ):
        ctx = _require_ctx(session_cache)
        if ctx is None or not editor_state.body_auto:
            return tuple([gr.update()] * 26)
        if action == "undo":
            editor_state.undo()
        elif action == "redo":
            editor_state.redo()
        elif action == "reset_selected":
            editor_state.reset_selected()
        elif action == "reset_all":
            editor_state.reset_all()
        cfg = _build_cfg(
            seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
            human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
            color_method, color_strength, enable_occlusion, enable_restore, restore_method,
            blending_method, feather_radius,
        )
        packed = _render_and_pack(ctx, editor_state, session_cache, cfg, fallback_invalid=True)
        gp = editor_state.global_params
        return (*packed, gp.dx, gp.dy, gp.scale_x, gp.scale_y, gp.shoulder_lift, gp.hem_extend)

    with gr.Blocks(title="Mini-U-Net Virtual Try-On V5 (Stage A) — HCMUTE") as demo:
        editor_state_comp = gr.State(value=LandmarkEditorState())
        session_cache_comp = gr.State(value={})

        gr.Markdown(
            """
            # Mini-U-Net Virtual Try-On V5 — Stage A geometry safety (CPU pipeline)
            **Đồ án Xử lý ảnh số (HCMUTE)** — Kiến trúc nhẹ tham khảo FitDiT:
            *Mini U-Net ONNX (450,593 tham số) + Guided Filter + FASHN Human Parsing ONNX (tùy chọn) + Bộ điểm theo loại trang phục (22–26 điểm) + Kéo thả SVG đồng bộ 2 chiều + TPS / Contour Mesh Warp + Khôi phục áo cũ còn lộ.*
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                person_input = gr.Image(
                    label="1. Ảnh Người (Person) — JPG/JPEG/PNG/WebP",
                    type="filepath",
                    height=360,
                )
                person_gallery_paths = gr.State(person_examples)
                person_gallery = gr.Gallery(
                    value=person_examples,
                    label="Mẫu ảnh người (chọn ảnh đủ vùng cơ thể cần thử)",
                    columns=3,
                    height=260,
                    object_fit="contain",
                )

            with gr.Column(scale=1):
                garment_input = gr.Image(
                    label="2. Ảnh Trang Phục — JPG/JPEG/PNG/WebP (có thể tải ảnh ngoài)",
                    type="filepath",
                    image_mode=None,
                    height=360,
                )
                garment_gallery_paths = gr.State(garment_examples)
                garment_gallery = gr.Gallery(
                    value=garment_examples,
                    label=f"Mẫu {GARMENT_CATEGORIES[garment_category_for_type(default_cfg.garment_type)]}",
                    columns=3,
                    height=260,
                    object_fit="contain",
                )

            with gr.Column(scale=1):
                gr.Markdown("### Cấu hình Pipeline V5 - Stage A")
                with gr.Row():
                    garment_type = gr.Dropdown(
                        label="Loại trang phục / nhóm ảnh mẫu",
                        choices=[
                            ("Áo sát nách (18 điểm, topology armhole)", "sleeveless"),
                            ("Áo ngắn tay (22 điểm)", "short_sleeve"),
                            ("Áo dài tay (26 điểm)", "long_sleeve"),
                            ("Quần dài", "pants"),
                            ("Quần ngắn", "shorts"),
                            ("Chân váy", "skirt"),
                            ("Đầm ngắn (26 điểm)", "short_dress"),
                            ("Đầm dài (26 điểm)", "long_dress"),
                        ],
                        value=default_cfg.garment_type,
                    )
                    fit_preset = gr.Dropdown(
                        label="Ý định thử đồ (Preset)",
                        choices=[
                            ("Theo phom sản phẩm (Pose + tỉ lệ sản phẩm)", "follow_product"),
                            ("Khớp dáng áo cũ (Neo theo áo đang mặc)", "match_old_garment"),
                        ],
                        value=default_cfg.fit_preset,
                    )
                with gr.Row():
                    human_parsing_backend = gr.Dropdown(
                        label="Human Parsing (Phân đoạn người)",
                        choices=[
                            ("Tự động (FASHN ONNX → fallback CPU)", "auto"),
                            ("FASHN Human Parser (ONNX)", "fashn_onnx"),
                            ("Tắt (CPU cơ bản không parser)", "none"),
                        ],
                        value=default_cfg.human_parsing_backend,
                    )
                    warp_method = gr.Dropdown(
                        label="Biến đổi hình học (Warping)",
                        choices=[
                            ("Thin Plate Spline (TPS)", "tps"),
                            ("Contour Mesh (Kiểm soát cục bộ)", "mesh"),
                            ("Piecewise Affine (Delaunay)", "piecewise_affine"),
                            ("Perspective (Homography)", "perspective"),
                            ("Affine (6 DOF)", "affine"),
                        ],
                        value=default_cfg.warp_method,
                    )
                seg_method = gr.Dropdown(
                    label="Phân đoạn ảnh sản phẩm",
                    choices=[
                        ("Tự động (PNG Alpha → Mini U-Net ONNX FP32)", "auto"),
                        ("Mini U-Net (ONNX FP32)", "mini_unet_onnx"),
                        ("Mini U-Net (ONNX INT8)", "mini_unet_int8"),
                        ("Otsu Thresholding", "otsu"),
                        ("HSV Color Segmentation", "hsv"),
                        ("GrabCut", "grabcut"),
                        ("PNG Alpha Channel", "alpha"),
                    ],
                    value=default_cfg.segmentation_method,
                )
                with gr.Row():
                    prob_thresh = gr.Slider(0.1, 0.9, value=default_cfg.morphology.prob_threshold, step=0.05, label="Ngưỡng xác suất")
                    guided_radius = gr.Slider(2, 16, value=default_cfg.guided_filter_radius, step=2, label="Guided Filter r")
                with gr.Row():
                    use_morphology = gr.Checkbox(value=default_cfg.use_morphology, label="Morphology")
                    enable_guided_filter = gr.Checkbox(value=default_cfg.enable_guided_filter, label="Guided Filter")
                    enable_occlusion = gr.Checkbox(value=default_cfg.enable_occlusion, label="Che khuất (Mặt/Tóc/Tay)")
                with gr.Row():
                    enable_restore = gr.Checkbox(value=default_cfg.enable_old_garment_restore, label="Khôi phục vùng áo cũ lộ")
                    restore_method = gr.Dropdown(
                        label="Thuật toán khôi phục",
                        choices=[
                            ("Tự động (Biên nhỏ OpenCV / Vùng lớn LaMa)", "auto"),
                            ("OpenCV Inpainting (CPU nhanh)", "opencv"),
                            ("LaMa ONNX (Tùy chọn)", "lama_onnx"),
                            ("Tắt", "none"),
                        ],
                        value=default_cfg.restore_method,
                    )
                with gr.Row():
                    enable_color = gr.Checkbox(value=default_cfg.enable_color_correction, label="Cân bằng sáng")
                    color_method = gr.Dropdown(
                        label="Màu/Sáng", choices=["lab_hybrid", "lab", "histogram", "none"], value=default_cfg.color_correction_method
                    )
                    blending_method = gr.Dropdown(
                        label="Blending",
                        choices=[("Alpha", "alpha"), ("Poisson Normal", "poisson_normal"), ("Poisson Mixed", "poisson_mixed")],
                        value=default_cfg.blending_method,
                    )
                with gr.Row():
                    color_strength = gr.Slider(0.0, 1.0, value=default_cfg.color_strength, step=0.05, label="Cường độ sáng")
                    feather_radius = gr.Slider(1, 15, value=default_cfg.feather_radius, step=2, label="Feather (px)")

                run_btn = gr.Button("Chạy Thử Áo Ảo (Run Try-On)", variant="primary", size="lg")

        with gr.Row():
            result_output = gr.Image(label="Kết quả Thử Áo Hoàn Chỉnh", type="numpy", height=440)
            comparison_output = gr.Image(label="So sánh Trước & Sau (Before | After)", type="numpy", height=440)

        with gr.Row():
            download_file = gr.File(label="Tải ảnh kết quả (.png)")
            timing_output = gr.Markdown(value="*Nhấn **Chạy Thử Áo Ảo** để xem thời gian và thông số từng giai đoạn.*")

        with gr.Tabs():
            with gr.TabItem("Chỉnh điểm kéo thả trực tiếp & Đồng bộ Slider"):
                interactive_canvas = create_interactive_landmark_canvas()
                override_status = gr.Markdown("Nhấn **Chạy Thử Áo Ảo** để kích hoạt bộ chỉnh điểm kéo thả.")

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Chỉnh điểm đang chọn (Local Delta — không làm lệch slider toàn cục)")
                        with gr.Row():
                            side_picker = gr.Radio(
                                choices=[("Ảnh Người (Target)", "body"), ("Ảnh Áo (Source)", "garment")],
                                value="body",
                                label="Ảnh đang chỉnh",
                            )
                            point_picker = gr.Dropdown(
                                label="Tên điểm đang chọn",
                                choices=get_landmark_order("short_sleeve"),
                                value="shoulder_left",
                            )
                        with gr.Row():
                            node_x_sl = gr.Slider(0, 768, value=0, step=0.5, label="Tọa độ điểm X (px)")
                            node_y_sl = gr.Slider(0, 768, value=0, step=0.5, label="Tọa độ điểm Y (px)")
                        with gr.Row():
                            undo_btn = gr.Button("↶ Hoàn tác (Undo)")
                            redo_btn = gr.Button("↷ Làm lại (Redo)")
                            reset_sel_btn = gr.Button("Reset điểm đang chọn")
                            reset_all_btn = gr.Button("Reset toàn bộ", variant="stop")

                    with gr.Column(scale=1):
                        gr.Markdown("#### Biến đổi toàn lưới T_global (áp lên cả điểm đã kéo)")
                        with gr.Row():
                            dx_sl = gr.Slider(-120, 120, value=0, step=1, label="Dịch ngang dx (px)")
                            dy_sl = gr.Slider(-120, 120, value=0, step=1, label="Dịch dọc dy (px)")
                        with gr.Row():
                            sx_sl = gr.Slider(0.70, 1.40, value=1.0, step=0.02, label="Tỉ lệ rộng (scale_x)")
                            sy_sl = gr.Slider(0.70, 1.40, value=1.0, step=0.02, label="Tỉ lệ dài (scale_y)")
                        with gr.Row():
                            sh_lift_sl = gr.Slider(-60, 60, value=0, step=1, label="Nâng/hạ vai & cổ (px)")
                            hem_ext_sl = gr.Slider(-80, 120, value=0, step=1, label="Chỉnh độ dài gấu (px)")

            with gr.TabItem("Bước trung gian & Ảnh Debug (Parsing, Occlusion, Alpha, Restore)"):
                with gr.Row():
                    raw_mask_out = gr.Image(label="Mask áo thô (Raw)", type="numpy", height=300)
                    morph_mask_out = gr.Image(label="Mask áo sau Morphology", type="numpy", height=300)
                    warped_out = gr.Image(label="Áo sau Warp & Cân bằng sáng", type="numpy", height=300)
                with gr.Row():
                    parsing_out = gr.Image(label="Human Parsing (18 lớp ngữ nghĩa)", type="numpy", height=320)
                    occlusion_out = gr.Image(label="Bảo vệ che khuất + Viền áo cũ (vàng)", type="numpy", height=320)
                    eff_alpha_out = gr.Image(label="Alpha hiệu dụng sau che khuất", type="numpy", height=320)
                with gr.Row():
                    landmarks_pair_out = gr.Image(label="Điểm nguồn (trái) & Điểm đích (phải)", type="numpy", height=340)
                    restore_out = gr.Image(label="Vùng khôi phục áo cũ còn lộ (M_restore)", type="numpy", height=340)

        cfg_inputs = [
            seg_method, prob_thresh, enable_guided_filter, guided_radius, use_morphology,
            human_parsing_backend, garment_type, fit_preset, warp_method, enable_color,
            color_method, color_strength, enable_occlusion, enable_restore, restore_method,
            blending_method, feather_radius,
        ]
        global_sliders = [dx_sl, dy_sl, sx_sl, sy_sl, sh_lift_sl, hem_ext_sl]

        person_gallery.select(
            fn=_select_gallery_sample,
            inputs=[person_gallery_paths],
            outputs=[person_input],
        )
        garment_gallery.select(
            fn=_select_gallery_sample,
            inputs=[garment_gallery_paths],
            outputs=[garment_input],
        )
        garment_type.change(
            fn=_update_garment_gallery,
            inputs=[garment_type],
            outputs=[garment_gallery, garment_gallery_paths],
        )

        render_outputs = [
            editor_state_comp,
            session_cache_comp,
            result_output,
            comparison_output,
            raw_mask_out,
            morph_mask_out,
            parsing_out,
            occlusion_out,
            eff_alpha_out,
            restore_out,
            landmarks_pair_out,
            warped_out,
            timing_output,
            download_file,
            interactive_canvas,
            side_picker,
            point_picker,
            node_x_sl,
            node_y_sl,
            override_status,
        ]

        # 1. Full pipeline run
        run_btn.click(
            fn=run_full_tryon,
            inputs=[person_input, garment_input, *cfg_inputs, *global_sliders, editor_state_comp, session_cache_comp],
            outputs=render_outputs,
        )

        # 2. Direct SVG canvas node select / drag-end (uses cached context — zero re-segmentation!)
        interactive_canvas.input(
            fn=on_canvas_interaction,
            inputs=[*cfg_inputs, editor_state_comp, session_cache_comp],
            outputs=render_outputs,
        )

        # 3. Node selector -> updates X/Y sliders & canvas highlight
        for sel_comp in (side_picker, point_picker):
            sel_comp.change(
                fn=on_select_dropdown_change,
                inputs=[side_picker, point_picker, editor_state_comp, session_cache_comp],
                outputs=[editor_state_comp, interactive_canvas, node_x_sl, node_y_sl, override_status],
            )

        # 4. Node X/Y sliders release -> moves selected node & re-renders from cached context
        for xy_sl in (node_x_sl, node_y_sl):
            xy_sl.release(
                fn=on_node_xy_slider_change,
                inputs=[side_picker, point_picker, node_x_sl, node_y_sl, *cfg_inputs, editor_state_comp, session_cache_comp],
                outputs=render_outputs,
            )

        # 5. Global transform sliders release -> updates T_global & re-renders from cached context
        for g_sl in global_sliders:
            g_sl.release(
                fn=on_global_sliders_change,
                inputs=[*global_sliders, *cfg_inputs, editor_state_comp, session_cache_comp],
                outputs=render_outputs,
            )

        # 6. Undo / Redo / Reset Selected / Reset All
        for btn, act in (
            (undo_btn, "undo"),
            (redo_btn, "redo"),
            (reset_sel_btn, "reset_selected"),
            (reset_all_btn, "reset_all"),
        ):
            btn.click(
                fn=lambda *args, _act=act: _run_history_action(_act, *args),
                inputs=[*cfg_inputs, editor_state_comp, session_cache_comp],
                outputs=[*render_outputs, *global_sliders],
            )

    return demo
