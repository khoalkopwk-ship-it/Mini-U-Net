"""Gradio web interface for Lightweight Virtual Try-On V3.

Features (Section 12):
- Person image & Garment image inputs (plus curated VITON-HD example gallery)
- Segmentation method selector (Mini U-Net ONNX, INT8, Otsu, HSV, GrabCut, Alpha)
- Raw Predicted Mask & Post-Morphology Mask inspection
- Garment & Target Body Landmarks + Occlusion Mask visualization
- Interactive Manual Landmark Adjustment (sliders + direct click-on-image override)
- Geometric Warping method selector (TPS, Piecewise Affine, Perspective, Affine)
- Color correction, Occlusion protection, Blending mode (Alpha / Poisson) controls
- Warped Garment preview, Final Try-On output, Before/After comparison
- Per-stage CPU processing time table & downloadable result PNG

Zero PyTorch dependency at runtime (uses ONNX Runtime CPU by default).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np

from config import (
    MorphologyConfig,
    OUTPUT_DIR,
    ProcessingConfig,
    SAMPLES_DIR,
    ensure_directories,
)
from processing.landmark_matching import LANDMARK_ORDER, ManualAdjustments
from processing.pipeline import VirtualTryOnPipeline


def _collect_examples() -> Tuple[List[str], List[str]]:
    persons_dir = SAMPLES_DIR / "persons"
    garments_dir = SAMPLES_DIR / "garments"
    persons = sorted(str(p) for p in persons_dir.glob("*.*"))[:6] if persons_dir.exists() else []
    garments = sorted(str(p) for p in garments_dir.glob("*.*"))[:6] if garments_dir.exists() else []
    return persons, garments


def _format_timings_markdown(
    timings: Dict[str, float],
    total_ms: float,
    seg_method: str,
    warp_method: str,
    notes: str,
) -> str:
    rows = "\n".join(
        f"| `{stage}` | {ms:.2f} ms |" for stage, ms in timings.items()
    )
    return (
        f"### Thông số xử lý (CPU Inference)\n"
        f"- **Tổng thời gian:** `{total_ms:.1f} ms` ({1000.0 / max(1.0, total_ms):.2f} FPS)\n"
        f"- **Phân đoạn thực tế:** `{seg_method}`\n"
        f"- **Biến đổi hình học:** `{warp_method}`\n"
        f"- **Ghi chú:** {notes}\n\n"
        f"| Giai đoạn | Thời gian |\n|---|---:|\n{rows}\n"
    )


def build_interface() -> gr.Blocks:
    """Create the Gradio Blocks application for Lightweight Virtual Try-On V3."""
    ensure_directories()
    pipeline = VirtualTryOnPipeline()
    person_examples, garment_examples = _collect_examples()

    def run_tryon(
        person_img: Optional[np.ndarray],
        garment_img: Optional[np.ndarray],
        seg_method: str,
        prob_thresh: float,
        use_morphology: bool,
        warp_method: str,
        enable_color: bool,
        color_method: str,
        color_strength: float,
        enable_occlusion: bool,
        blending_method: str,
        feather_radius: int,
        dx: float,
        dy: float,
        scale_x: float,
        scale_y: float,
        shoulder_lift: float,
        hem_extend: float,
        manual_overrides: Dict[str, Tuple[float, float]],
    ):
        if person_img is None or garment_img is None:
            raise gr.Error("Vui lòng chọn hoặc tải lên cả ảnh người và ảnh trang phục.")

        cfg = ProcessingConfig(
            segmentation_method=seg_method,
            warp_method=warp_method,
            enable_color_correction=enable_color,
            color_correction_method=color_method,
            color_strength=color_strength,
            enable_occlusion=enable_occlusion,
            blending_method=blending_method,
            feather_radius=int(feather_radius),
            use_morphology=use_morphology,
            morphology=MorphologyConfig(prob_threshold=prob_thresh),
        )
        adj = ManualAdjustments(
            dx=float(dx),
            dy=float(dy),
            scale_x=float(scale_x),
            scale_y=float(scale_y),
            shoulder_lift=float(shoulder_lift),
            hem_extend=float(hem_extend),
            point_overrides=dict(manual_overrides) if manual_overrides else None,
        )

        out = pipeline.run(person_img, garment_img, config=cfg, adjustments=adj)

        # Save downloadable PNG
        dl_dir = OUTPUT_DIR / "tryon_results"
        dl_dir.mkdir(parents=True, exist_ok=True)
        dl_path = Path(tempfile.mktemp(prefix="tryon_v3_", suffix=".png", dir=str(dl_dir)))
        cv2.imwrite(str(dl_path), cv2.cvtColor(out.result_rgb, cv2.COLOR_RGB2BGR))

        timing_md = _format_timings_markdown(
            out.timings_ms,
            out.total_ms,
            out.segmentation_info.method_used,
            warp_method,
            out.notes,
        )

        # Combine Garment Landmarks + Body Targets side-by-side for compact display
        gh, gw = out.garment_landmarks_vis.shape[:2]
        bh, bw = out.body_targets_vis.shape[:2]
        target_h = max(gh, bh)
        g_vis_r = cv2.resize(out.garment_landmarks_vis, (int(gw * target_h / gh), target_h))
        b_vis_r = cv2.resize(out.body_targets_vis, (int(bw * target_h / bh), target_h))
        landmarks_pair = np.hstack([g_vis_r, b_vis_r])

        return (
            out.result_rgb,
            out.comparison_rgb,
            out.raw_mask,
            out.refined_mask,
            out.body_targets_vis,
            landmarks_pair,
            out.occlusion_vis,
            out.warped_garment_rgb,
            timing_md,
            str(dl_path),
        )

    def on_click_body_landmark(
        selected_point: str,
        overrides: Dict[str, Tuple[float, float]],
        evt: gr.SelectData,
    ):
        updated = dict(overrides or {})
        x, y = float(evt.index[0]), float(evt.index[1])
        updated[selected_point] = (x, y)
        status = f"Đã cập nhật điểm `{selected_point}` -> ({x:.0f}, {y:.0f}). Nhấn **Chạy Thử Áo Ảo** để áp dụng!"
        return updated, status

    def reset_manual_overrides():
        return (
            {},
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            "Đã đặt lại toàn bộ điểm chỉnh sửa thủ công về mặc định tự động.",
        )

    with gr.Blocks(title="Lightweight Virtual Try-On V3 — UTE Digital Image Processing") as demo:
        manual_overrides_state = gr.State(value={})

        gr.Markdown(
            """
            # Lightweight Virtual Try-On V3 (CPU-Friendly DIP + Mini U-Net)
            **Đồ án Xử lý ảnh số (UTE)** — Kiến trúc nhẹ thiết kế lại từ ý tưởng FitDiT:
            *Mini U-Net ONNX (< 0.5M tham số) + Morphology + MediaPipe Pose + 12-Point Semantic TPS/Piecewise Affine + LAB Harmonization + Occlusion Blending.*
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                person_input = gr.Image(label="1. Ảnh Người (Person)", type="numpy", height=380)
                if person_examples:
                    gr.Examples(examples=[[p] for p in person_examples], inputs=[person_input], label="Mẫu ảnh người (VITON-HD)")

            with gr.Column(scale=1):
                garment_input = gr.Image(label="2. Ảnh Trang Phục (Garment)", type="numpy", height=380)
                if garment_examples:
                    gr.Examples(examples=[[g] for g in garment_examples], inputs=[garment_input], label="Mẫu áo (VITON-HD)")

            with gr.Column(scale=1):
                gr.Markdown("### Cấu hình Pipeline")
                seg_method = gr.Dropdown(
                    label="Phương pháp phân đoạn trang phục",
                    choices=[
                        ("Mini U-Net (ONNX FP32 - Khuyên dùng)", "mini_unet_onnx"),
                        ("Mini U-Net (ONNX INT8)", "mini_unet_int8"),
                        ("Otsu Thresholding (Truyền thống)", "otsu"),
                        ("HSV Color Segmentation (Truyền thống)", "hsv"),
                        ("GrabCut (Truyền thống)", "grabcut"),
                        ("PNG Alpha Channel", "alpha"),
                    ],
                    value="mini_unet_onnx",
                )
                prob_thresh = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng xác suất (Threshold)")
                use_morphology = gr.Checkbox(value=True, label="Áp dụng Morphology (Opening/Closing/CC/Hole-Fill)")

                warp_method = gr.Dropdown(
                    label="Phương pháp biến đổi hình học (Warping)",
                    choices=[
                        ("Thin Plate Spline (TPS - 12 điểm ngữ nghĩa)", "tps"),
                        ("Piecewise Affine (Delaunay)", "piecewise_affine"),
                        ("Perspective (Homography)", "perspective"),
                        ("Affine (6 DOF)", "affine"),
                    ],
                    value="tps",
                )
                blending_method = gr.Dropdown(
                    label="Phương pháp phối trộn (Blending)",
                    choices=[
                        ("Opaque-Core Feathered Alpha (Khuyên dùng)", "alpha"),
                        ("Poisson Blending (Normal Clone)", "poisson_normal"),
                        ("Poisson Blending (Mixed Clone)", "poisson_mixed"),
                    ],
                    value="alpha",
                )
                with gr.Row():
                    enable_color = gr.Checkbox(value=True, label="Hiệu chỉnh ánh sáng")
                    enable_occlusion = gr.Checkbox(value=True, label="Bảo vệ mặt/tóc/cổ/tay")
                color_method = gr.Dropdown(
                    label="Thuật toán cân bằng ánh sáng",
                    choices=["lab_hybrid", "lab", "histogram", "none"],
                    value="lab_hybrid",
                )
                with gr.Row():
                    color_strength = gr.Slider(0.0, 1.0, value=0.45, step=0.05, label="Cường độ LAB/Hist")
                    feather_radius = gr.Slider(1, 15, value=5, step=2, label="Feather Radius (px)")

                run_btn = gr.Button("Chạy Thử Áo Ảo (Run Try-On)", variant="primary", size="lg")

        # Main Results Row
        with gr.Row():
            result_output = gr.Image(label="Kết quả Thử Áo Hoàn Chỉnh", type="numpy", height=440)
            comparison_output = gr.Image(label="So sánh Trước & Sau (Before | After)", type="numpy", height=440)

        with gr.Row():
            download_file = gr.File(label="Tải ảnh kết quả (.png)")
            timing_output = gr.Markdown(value="*Nhấn **Chạy Thử Áo Ảo** để xem thời gian xử lý từng giai đoạn.*")

        # Intermediate DIP Inspection & Manual Landmark Editing Tabs
        with gr.Tabs():
            with gr.TabItem("Bước trung gian (Masks & Warped Garment)"):
                with gr.Row():
                    raw_mask_out = gr.Image(label="Mask dự đoán thô (Raw Mask)", type="numpy", height=320)
                    morph_mask_out = gr.Image(label="Mask sau Morphology", type="numpy", height=320)
                    warped_out = gr.Image(label="Áo sau Biến dạng & Cân bằng sáng", type="numpy", height=320)
                with gr.Row():
                    landmarks_pair_out = gr.Image(label="Điểm đặc trưng Áo (trái) & Cơ thể (phải)", type="numpy", height=340)
                    occlusion_out = gr.Image(label="Mask che khuất (Đỏ: Mặt, Xanh lá: Tóc/Cổ, Xanh dương: Tay)", type="numpy", height=340)

            with gr.TabItem("Chỉnh sửa điểm đặc trưng thủ công (Manual Override)"):
                gr.Markdown(
                    "Nếu nhận diện tư thế hoặc kích thước áo chưa khớp hoàn hảo, bạn có thể tinh chỉnh bằng thanh trượt "
                    "**hoặc** chọn tên điểm bên dưới rồi **click trực tiếp** lên ảnh đích bên phải."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        dx_sl = gr.Slider(-120, 120, value=0, step=1, label="Dịch ngang dx (px)")
                        dy_sl = gr.Slider(-120, 120, value=0, step=1, label="Dịch dọc dy (px)")
                        sx_sl = gr.Slider(0.70, 1.40, value=1.0, step=0.02, label="Tỉ lệ rộng (scale_x)")
                        sy_sl = gr.Slider(0.70, 1.40, value=1.0, step=0.02, label="Tỉ lệ dài (scale_y)")
                        sh_lift_sl = gr.Slider(-60, 60, value=0, step=1, label="Nâng/hạ vai & cổ (px)")
                        hem_ext_sl = gr.Slider(-60, 80, value=0, step=1, label="Kéo dài/ngắn gấu áo (px)")
                        point_picker = gr.Dropdown(
                            label="Chọn điểm để click chỉnh sửa trực tiếp",
                            choices=LANDMARK_ORDER,
                            value="shoulder_left",
                        )
                        override_status = gr.Markdown("Chưa có điểm nào bị ghi đè thủ công.")
                        reset_btn = gr.Button("Đặt lại điểm mặc định (Reset)")
                    with gr.Column(scale=1):
                        body_click_canvas = gr.Image(
                            label="Click trực tiếp lên ảnh này để dời điểm đã chọn",
                            type="numpy",
                            height=460,
                        )

        inputs_list = [
            person_input,
            garment_input,
            seg_method,
            prob_thresh,
            use_morphology,
            warp_method,
            enable_color,
            color_method,
            color_strength,
            enable_occlusion,
            blending_method,
            feather_radius,
            dx_sl,
            dy_sl,
            sx_sl,
            sy_sl,
            sh_lift_sl,
            hem_ext_sl,
            manual_overrides_state,
        ]
        outputs_list = [
            result_output,
            comparison_output,
            raw_mask_out,
            morph_mask_out,
            body_click_canvas,
            landmarks_pair_out,
            occlusion_out,
            warped_out,
            timing_output,
            download_file,
        ]

        run_btn.click(fn=run_tryon, inputs=inputs_list, outputs=outputs_list)
        body_click_canvas.select(
            fn=on_click_body_landmark,
            inputs=[point_picker, manual_overrides_state],
            outputs=[manual_overrides_state, override_status],
        )
        reset_btn.click(
            fn=reset_manual_overrides,
            inputs=[],
            outputs=[
                manual_overrides_state,
                dx_sl,
                dy_sl,
                sx_sl,
                sy_sl,
                sh_lift_sl,
                hem_ext_sl,
                override_status,
            ],
        )

    return demo
