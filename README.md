# Mini-U-Net Virtual Try-On V5 — Stage A (Geometry Safety)

> **Trạng thái:** V5 Stage A bổ sung regularization landmark, kiểm tra mesh nghiêm ngặt hơn, fallback warp có validation và giữ ảnh người gốc khi mọi warp bị từ chối. Phần tài liệu/thí nghiệm V3 bên dưới là baseline lịch sử, không phải kết quả đánh giá V5. Xem [ARCHITECTURE_V5.md](docs/ARCHITECTURE_V5.md), [THEORY_V5.md](docs/THEORY_V5.md), [EVALUATION_V5.md](docs/EVALUATION_V5.md) và [LIMITATIONS.md](docs/LIMITATIONS.md).

**Đồ án cuối kỳ môn Xử lý ảnh số — Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE / UTE)**

> 📘 **Tài liệu cơ sở lý thuyết đầy đủ (tiếng Việt, có công thức LaTeX, ví dụ tính tay và đối chiếu mã nguồn):** [docs/THEORY.md](docs/THEORY.md)

Hệ thống **Thử Áo Ảo nhẹ (Lightweight Virtual Try-On V3)** lấy cảm hứng từ kiến trúc chức năng của **FitDiT**, nhưng thay thế toàn bộ các mô hình sinh ảnh khổng lồ (Stable Diffusion 3 MMDiT, dual CLIP encoders, DWPose, SCHP Human Parsing) bằng mô hình **Mini U-Net tự huấn luyện (`450,593` tham số)** kết hợp chặt chẽ với các **thuật toán Xử lý ảnh số (Digital Image Processing — DIP)** cổ điển để chạy mượt hoàn toàn trên **Windows CPU** mà **không cần GPU** và **không phụ thuộc PyTorch lúc inference**.

---

## Mục lục

1. [Phân tích mã nguồn FitDiT & Bảng so sánh kiến trúc](#1-phân-tích-mã-nguồn-fitdit--bảng-so-sánh-kiến-trúc)
2. [Kiến trúc Pipeline hai nhánh (Dual-Branch Architecture)](#2-kiến-trúc-pipeline-hai-nhánh)
3. [Phân tích chi tiết mô hình Mini U-Net](#3-phân-tích-chi-tiết-mô-hình-mini-u-net)
4. [Cơ sở học thuật Xử lý ảnh số (10 trụ cột DIP) & Hạn chế hệ thống](#4-cơ-sở-học-thuật-xử-lý-ảnh-số--hạn-chế)
5. [Dataset & Quy trình huấn luyện 3 giai đoạn](#5-dataset--quy-trình-huấn-luyện-3-giai-đoạn)
6. [Kết quả thực nghiệm đo kiểm thực tế (7 nhóm thí nghiệm)](#6-kết-quả-thực-nghiệm-đo-kiểm-thực-tế)
7. [Cấu trúc thư mục & Hướng dẫn cài đặt, chạy ứng dụng](#7-cấu-trúc-thư-mục--hướng-dẫn-chạy)

---

## 1. Phân tích mã nguồn FitDiT & Bảng so sánh kiến trúc

Qua phân tích trực tiếp mã nguồn kho lưu trữ [BoyuanJiang/FitDiT](https://github.com/BoyuanJiang/FitDiT):

- **Tiền xử lý (`gradio_sd3.py`, `src/utils_mask.py`)**: chuẩn hóa ảnh về kích thước chuẩn cao (`768×1024`, `1152×1536`, `1536×2048`) bằng `pad_and_resize` (nội suy Lanczos) và `unpad_and_resize`.
- **Nhận diện tư thế (`preprocess/dwpose/wholebody.py`)**: d  .
- **Phân đoạn người (`preprocess/humanparsing/run_parsing.py`, `parsing_api.py`)**: chạy đồng thời 2 mạng SCHP/AugmentCE2P ONNX (`parsing_atr.onnx` + `parsing_lip.onnx`) rồi hợp nhất nhãn; `src/utils_mask.py` (`get_mask_location`) tạo mặt nạ agnostic hình chữ nhật che vùng áo cũ rồi trừ vùng đầu/mặt/tóc (nhãn 1, 3, 11).
- **Mã hóa trang phục & điều kiện hóa tư thế (`src/pipeline_stable_diffusion_3_tryon.py`, `src/pose_guider.py`)**:
  - Mã hóa ngữ nghĩa áo bằng **2 mạng CLIP Vision lớn**: `openai/clip-vit-large-patch14` và `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k`.
  - Mã hóa ảnh áo & ảnh người bị che vào không gian ẩn 16 kênh bằng **SD3 AutoencoderKL (VAE)**.
  - Mã hóa ảnh khung xương tư thế bằng `PoseGuider` (4 tầng Conv2d+SiLU giảm mẫu, chiếu tuyến tính về 1536 chiều).
- **Cơ chế sinh ảnh (`src/transformer_sd3_garm.py`, `src/transformer_sd3_vton.py`)**:
  - Kiến trúc **Dual SD3 MMDiT**: `transformer_garm` chạy 1 lần ở bước `i=0` (`timestep=0`) để trích xuất đặc trưng `ref_key`, `ref_value` của áo; `transformer_vton` nhận tensor ẩn 33 kênh `[noisy_latents(16), vton_latents(16), mask(1)]`, chèn `pose_cond` và dùng `FlowMatchEulerDiscreteScheduler` khử nhiễu qua 15–30 bước với Classifier-Free Guidance.
  - Khi huấn luyện (theo bài báo FitDiT, arXiv:2411.10499), bổ sung **Frequency Distance Loss** (miền tần số FFT) để giữ họa tiết áo sắc nét.
- **Yêu cầu phần cứng & phụ thuộc**: `torch==2.4.0`, `diffusers==0.31.0`, `transformers==4.39.3`, `onnxruntime-gpu`, trọng số gated hàng chục GB trên Hugging Face, bắt buộc **NVIDIA CUDA GPU** (16–24 GB VRAM; kể cả chế độ `--aggressive_offload` vẫn cần GPU và chạy rất chậm).

### Bảng so sánh FitDiT gốc và Lightweight Virtual Try-On V3

| Thành phần | FitDiT gốc (`BoyuanJiang/FitDiT`) | Lightweight Virtual Try-On V3 (Đề xuất) | Lý do thiết kế lại |
|---|---|---|---|
| **Phân đoạn trang phục / người** | Dual SCHP/AugmentCE2P (`parsing_atr.onnx` + `parsing_lip.onnx`) | **Mini U-Net tự huấn luyện** (`450,593` tham số, ONNX FP32 `1.72 MB`) + Morphology + Baseline cổ điển (Otsu, HSV, GrabCut, Alpha) | Nhẹ hơn hàng trăm lần, chạy ~47 ms trên CPU, tách riêng rõ vai trò DL vs DIP |
| **Nhận diện tư thế** | DWPose (`yolox_l.onnx` + `dw-ll_ucoco_384.onnx`) | **MediaPipe Pose** (pretrained BlazePose + person mask) | Nhẹ, tích hợp sẵn, chạy ~50–108 ms trên Windows CPU |
| **Mã hóa đặc trưng áo** | Dual CLIP (`ViT-L/14` + `ViT-bigG/14`) + SD3 VAE | **Pixel RGB gốc + Đặc trưng đường biên/hình dạng (12 semantic landmarks)** | Bảo toàn tuyệt đối 100% chữ/logo/họa tiết thật của áo, không bị ảo giác sinh ảnh |
| **Biến dạng trang phục** | Garment Transformer (`SD3Transformer2DModel_Garm` cross-attention) | **Affine, Perspective, Piecewise Affine (Delaunay), Thin Plate Spline (TPS)** trên 12 điểm tương ứng ngữ nghĩa | Diễn giải toán học tường minh, biến dạng đồng bộ ảnh & mask trong ~13–39 ms |
| **Tổng hợp & Phối trộn** | Diffusion Transformer (`SD3Transformer2DModel_Vton`, 20–30 bước khử nhiễu) | **LAB + Controlled Histogram Matching + Opaque-Core Feathered Alpha Blending (+ tùy chọn Poisson Blending)** | Không cần GPU, không làm mờ chi tiết áo, giữ nguyên khuôn mặt/nền |
| **Hàm mất mát tần số / biên** | Frequency Distance Loss (FFT trên ảnh sinh) | `BCEWithLogitsLoss + SoftDiceLoss` (+ tùy chọn nghiên cứu **`SobelEdgeLoss`**) | Phù hợp trực tiếp bài toán phân đoạn nhị phân nhẹ |
| **Giao diện & Triển khai** | Gradio (đòi hỏi CUDA GPU, tải checkpoint nhiều GB) | **Gradio mới** tích hợp chỉnh sửa điểm thủ công (slider + click trực tiếp), **không cần PyTorch khi inference** | Chạy mượt trên laptop Windows CPU RAM 7.4 GB (~464 ms/ảnh, RAM < 0.8 GB) |

---

## 2. Kiến trúc Pipeline hai nhánh

Tách biệt hoàn toàn **quy trình huấn luyện** (`training/`) và **quy trình inference** (`processing/` + `ui/` + `main.py`):

```text
[Nhánh Trang phục (Garment Branch)]
  Garment Image ─► Preprocessing (Resize + Letterbox)
                ─► Mini U-Net ONNX (hoặc Otsu / HSV / GrabCut / Alpha)
                ─► Raw Mask ─► Morphology (Threshold → Opening → Closing → CC → Hole Fill → Feathering)
                ─► 12 Semantic Garment Landmarks (Collar, Shoulders, Armpits, Waist, Hem)

[Nhánh Người (Person Branch)]
  Person Image  ─► Preprocessing (Resize)
                ─► MediaPipe Pose ─► Body Landmarks (Shoulders, Elbows, Wrists, Hips, Face)
                ─► Occlusion Protection Mask (Face + Hair/Neck + Forearms/Hands via YCrCb Skin & Pose)

[Nhánh Hợp nhất (Fusion Branch)]
  12-Point Landmark Matching (+ Manual Override)
        ─► Synchronized Geometric Warping (Affine / Perspective / Piecewise Affine / TPS)
        ─► Illumination Harmonization (CIELAB L* Transfer + Controlled Histogram Matching)
        ─► Opaque-Core Alpha Blending / Optional Poisson Blending + Subtle Contact Shadow
        ─► Output Try-On Image + Before/After Comparison
```

---

## 3. Phân tích chi tiết mô hình Mini U-Net

Định nghĩa tại [models/mini_unet.py](file:///e:/v2/models/mini_unet.py), tự xây dựng hoàn toàn bằng PyTorch (không dùng backbone ResNet hay Transformer).

### Cấu hình & Số tham số đo kiểm thực tế (`python -m models.mini_unet`)

- **Chế độ mặc định (`upsample_mode="bilinear"`)**: **450,593 tham số** (trainable: `450,593`, `< 0.5M`, đạt mục tiêu `< 1M` tham số!).
- **Chế độ thay thế (`upsample_mode="transpose"`)**: **482,737 tham số**.
- **Đầu ra**: 1 kênh **raw logits** (chưa qua Sigmoid trong `forward()` để `BCEWithLogitsLoss` ổn định số học; Sigmoid chỉ áp dụng khi tính xác suất/inference).

### Kích thước Tensor qua từng tầng (đầu vào `256 × 256`)

| Tầng | Thành phần | Kích thước Tensor đầu ra |
|---|---|---|
| Input | Ảnh RGB chuẩn hóa `[0, 1]` | `(1, 3, 256, 256)` |
| Encoder 1 | `DoubleConv(3 → 16)` (2× Conv3×3 + BN + ReLU) | `(1, 16, 256, 256)` *(Skip 1)* |
| MaxPool 1 | `MaxPool2d(2, stride=2)` | `(1, 16, 128, 128)` |
| Encoder 2 | `DoubleConv(16 → 32)` | `(1, 32, 128, 128)` *(Skip 2)* |
| MaxPool 2 | `MaxPool2d(2, stride=2)` | `(1, 32, 64, 64)` |
| Encoder 3 | `DoubleConv(32 → 64)` | `(1, 64, 64, 64)` *(Skip 3)* |
| MaxPool 3 | `MaxPool2d(2, stride=2)` | `(1, 64, 32, 32)` |
| Bottleneck | `DoubleConv(64 → 128)` | `(1, 128, 32, 32)` |
| Decoder 3 | `Upsample(×2) + Conv1×1(128→64) + Cat(Skip 3) + DoubleConv(128→64)` | `(1, 64, 64, 64)` |
| Decoder 2 | `Upsample(×2) + Conv1×1(64→32) + Cat(Skip 2) + DoubleConv(64→32)` | `(1, 32, 128, 128)` |
| Decoder 1 | `Upsample(×2) + Conv1×1(32→16) + Cat(Skip 1) + DoubleConv(32→16)` | `(1, 16, 256, 256)` |
| Output Head | `Conv2d(16 → 1, kernel_size=1)` | `(1, 1, 256, 256)` *(Logits)* |

### Giải thích cơ chế & Liên hệ Xử lý ảnh số

- **Chức năng Encoder**: giảm dần kích thước không gian (`256 → 128 → 64 → 32`) và tăng dần số kênh đặc trưng (`16 → 32 → 64 → 128`) để mở rộng vùng cảm nhận (receptive field), giúp mạng hiểu ngữ cảnh toàn cục của chiếc áo (phân biệt cổ áo, tay áo, gấu áo ngay cả khi áo màu trắng trùng nền trắng).
- **Chức năng Decoder**: khôi phục độ phân giải không gian (`32 → 64 → 128 → 256`) để dự đoán nhãn từng điểm ảnh.
- **Skip Connections**: nối trực tiếp feature map độ phân giải cao từ Encoder sang Decoder cùng cấp, khôi phục thông tin biên sắc nét vốn bị suy hao qua các bước `MaxPool2d`.
- **Lý do chọn kiến trúc nhỏ**: bài toán phân đoạn nhị phân 1 vật thể chính (áo) có độ phức tạp ngữ nghĩa thấp hơn nhiều so với phân đoạn đa lớp cảnh đường phố; mạng `~450K` tham số tránh overfitting trên tập dữ liệu nhỏ (599 ảnh), kích thước trọng số chỉ `1.72 MB` và đạt `~47 ms` trên CPU.
- **Liên hệ Convolution trong CNN với phép lọc ảnh trong Xử lý ảnh số**: mỗi tầng `Conv2d(kernel_size=3)` thực hiện phép tích chập rời rạc 2D trên miền không gian tương tự các bộ lọc cổ điển (Gaussian làm mịn, Sobel/Prewitt phát hiện biên ngang/dọc, Laplacian tăng cường biên). Điểm khác biệt cốt lõi là thay vì dùng ma trận mặt nạ cố định thiết kế thủ công, Mini U-Net tự động học hàng trăm bộ lọc `3×3` phân cấp qua lan truyền ngược để thích nghi với nhiều màu vải, nếp gấp và nền phức tạp.

---

## 4. Cơ sở học thuật Xử lý ảnh số & Hạn chế

Trong hệ thống này, **Deep Learning (Mini U-Net) chỉ đóng vai trò hỗ trợ tạo mặt nạ phân đoạn trang phục chính xác hơn**; toàn bộ phần căn chỉnh, biến dạng, hài hòa ánh sáng và ghép ảnh đều dựa trên 10 kỹ thuật Xử lý ảnh số cốt lõi:

1. **Lọc Gaussian (`cv2.GaussianBlur`)**: giảm nhiễu cảm biến tần số cao trước phân ngưỡng Otsu/HSV và tạo dải biên chuyển mượt (Gaussian Feathering) ở rìa áo & vùng che khuất.
2. **Histogram (`np.histogram` + CDF Matching)**: phân tích phân bố độ sáng kênh `L*` giữa áo và vùng thân người để căn chỉnh đường cong tương phản có kiểm soát mà không làm lệch màu nhuộm của vải.
3. **Thresholding (Ngưỡng xác suất & Otsu)**: chuyển bản đồ xác suất `[0, 1]` hoặc khoảng cách màu CIELAB sang mặt nạ nhị phân `{0, 255}` bằng phương pháp tối đa hóa phương sai liên lớp Otsu.
4. **Phân đoạn ảnh (Segmentation)**: kết hợp so sánh 4 phương pháp cổ điển (Alpha Channel, Otsu trên khoảng cách màu LAB, HSV border-distance, GrabCut) với Mini U-Net học sâu.
5. **Convolution (Tích chập không gian 2D)**: nền tảng của cả bộ lọc Gaussian, toán tử biên Sobel (`SobelEdgeLoss`), lọc Unsharp Masking bảo toàn chi tiết logo áo, và các tầng `Conv2d` trong Mini U-Net.
6. **Morphology (Hình thái học toán học)**: Opening (loại nhiễu đốm rời ngoài nền), Closing (lấp khe đứt gãy nhỏ trên biên áo), Erosion/Dilation, Connected Components (giữ thành phần liên thông chính), Flood-Fill Hole Filling (lấp lỗ hổng bên trong áo do họa tiết sáng màu trùng nền).
7. **Biến đổi hình học (Geometric Transformations)**: triển khai đầy đủ 4 mô hình tăng dần bậc tự do — **Affine** (6 DOF), **Perspective/Homography** (8 DOF), **Piecewise Affine** (tam giác hóa Delaunay), và **Thin Plate Spline (TPS)** giải hệ phương trình hàm cơ sở xuyên tâm $\phi(r) = r^2 \ln(r^2 + \epsilon)$ với ánh xạ ngược tránh lỗ hổng điểm ảnh.
8. **Nội suy (Interpolation)**: dùng `INTER_LINEAR` / `INTER_AREA` cho ảnh màu RGB và alpha mềm, nhưng **bắt buộc dùng Nearest-Neighbor (`INTER_NEAREST`)** khi resize hoặc warp mặt nạ nhị phân để tuyệt đối không sinh giá trị xám trung gian.
9. **Hiệu chỉnh màu sắc & ánh sáng (Color Correction)**: chuyển đổi sang không gian màu cảm nhận **CIELAB**, chỉ căn chỉnh độ sáng `L*` (mean/std bị chặn biên) cùng mức cân bằng trắng `a*/b*` rất nhỏ (`≤ 12%`) để tránh làm biến màu gốc của áo (ví dụ áo đỏ không bị ám xanh từ áo cũ).
10. **Phối trộn ảnh (Image Blending)**: **Opaque-Core Feathered Alpha Blending** khóa chặt lõi áo ở $\alpha = 1.0$ (không để áo cũ lộ mờ bên dưới), chỉ làm mềm dải biên ngoài + thêm bóng đổ tiếp xúc nhẹ (contact shadow); hỗ trợ thêm **Poisson Blending (`cv2.seamlessClone`)** dạng tùy chọn.

### Hạn chế cố hữu mà mô hình phân đoạn + biến đổi 2D không thể giải quyết

- **Không thể tái tạo vùng da / cánh tay bị che khuất (Inpainting)**: nếu người mặc áo dài tay và thử áo ngắn tay (như minh họa ở Hình thực nghiệm `exp4_warping_comparison.png`), hệ thống 2D không có mô hình sinh ảnh nên phần tay áo cũ nằm ngoài diện tích áo mới vẫn còn nhìn thấy thay vì tự vẽ lại da cánh tay.
- **Không tự sinh nếp nhăn vật lý 3D mới**: TPS uốn cong mượt theo hình học 2D nhưng không mô phỏng nếp gấp vải động lực học theo độ cong ngực/vai hay hướng ánh sáng 3D mới.
- **Tư thế phức tạp / xoay nghiêng mạnh**: khi người xoay ngang > 45°, khoanh tay chéo hoàn toàn trước ngực hoặc mặc áo khoác rộng che lấp hông, ánh xạ 12 điểm 2D sẽ bị suy giảm độ khớp (được giảm nhẹ nhờ chế độ **chỉnh sửa điểm thủ công** trên giao diện Gradio).

---

## 5. Dataset & Quy trình huấn luyện 3 giai đoạn

### Tập dữ liệu thực tế (`dataset/dataset_report.json`)

- **Nguồn dữ liệu**: tập con **600 ảnh thực** lấy qua API phân trang từ **VITON-HD** (`SaffalPoosh/VITON-HD-test`, cột `cloth` và `cloth_mask`), kèm **12 cặp ảnh người – áo thực** lưu tại `dataset/samples/` làm mẫu demo và đánh giá thử đồ (không tải toàn bộ dataset).
- **Kiểm tra & làm sạch tự động** (`python -m training.prepare_dataset`):
  - Độ phân giải đồng nhất `384 × 512`, tỉ lệ diện tích trang phục `23.64% – 74.62%` (trung bình `42.48%`).
  - Phát hiện và loại bỏ **1 ảnh trùng lặp** bằng **MD5 + perceptual dHash (64-bit)**.
  - Gom nhóm theo mã sản phẩm (`product_group`) trước khi chia cố định (`seed=42`) với tỉ lệ **70% / 15% / 15%**:
    - **Train**: `419` ảnh (`69.95%`)
    - **Validation**: `90` ảnh (`15.03%`)
    - **Test**: `90` ảnh (`15.03%`)
    - Xác minh bằng assertion: **0% rò rỉ dữ liệu giữa 3 tập**.
- **Augmentation (chỉ áp dụng trên tập Train)**: Horizontal Flip, Rotation (±12°), Scaling (0.85–1.12), Translation (±8%), Brightness, Contrast, Gaussian Noise, và **Thay đổi nền tổng hợp (Background Replacement, xác suất 55%)** giúp mô hình học ngữ nghĩa hình dáng áo thay vì chỉ học phân biệt nền trắng. Toàn bộ biến đổi hình học áp dụng đồng bộ cho ảnh và mask (`INTER_NEAREST`).

### Quy trình huấn luyện 3 giai đoạn (`training/train.py`)

1. **Trước huấn luyện**: cố định random seed (`42`), kiểm tra ảnh/mask, khởi tạo DataLoader tách biệt 3 tập, khởi tạo `MiniUNet`, hàm loss `0.5 × BCEWithLogitsLoss + 0.5 × SoftDiceLoss`, `Adam(lr=0.001)` và `ReduceLROnPlateau`.
2. **Trong mỗi epoch**: huấn luyện toàn bộ batch train → tính `Loss_train` → Backpropagation + Gradient Clipping → cập nhật trọng số; sau khi hết batch train mới chạy validation (`torch.no_grad()`, không cập nhật trọng số) để tính `Loss_val`, `IoU_val`, `Dice_val`, lưu checkpoint tốt nhất theo `Dice_val` và kiểm tra Early Stopping.
3. **Sau huấn luyện**: khôi phục checkpoint tốt nhất và đánh giá duy nhất trên tập `test` chưa từng đụng tới (`Test Loss`, `IoU`, `Dice`, `Precision`, `Recall`), vẽ đường cong huấn luyện và lưới ảnh trực quan.

---

## 6. Kết quả thực nghiệm đo kiểm thực tế

Mọi số liệu dưới đây đều được **đo thực tế** trên máy Windows CPU (**AMD Ryzen 5 5600H — 6 nhân / 12 luồng, RAM 7.36 GB, không có NVIDIA GPU**) và lưu nguyên bản tại [outputs/benchmarks/all_experiments.json](file:///e:/v2/outputs/benchmarks/all_experiments.json).

### Thí nghiệm 1 & 2: So sánh phân đoạn Otsu vs HSV vs GrabCut vs Mini U-Net (Trước & Sau Morphology, n = 90 ảnh Test)

#### A. Trên tập Test gốc VITON-HD (nền studio sáng — nhiều áo màu trắng/sáng dễ lẫn nền)

| Phương pháp | IoU (Raw) | Dice (Raw) | IoU (+Morphology) | Dice (+Morphology) | Precision (+Morph) | Recall (+Morph) | Thời gian TB (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Otsu (LAB distance) | 0.7228 | 0.7705 | 0.7320 | 0.7651 | 0.8551 | 0.7622 | 18.9 ms |
| HSV Border-Distance | 0.7690 | 0.8152 | 0.7635 | 0.8013 | 0.8726 | 0.8117 | **5.6 ms** |
| GrabCut (5 iters) | 0.8668 | 0.9278 | 0.8668 | 0.9278 | 0.8677 | 0.9991 | 752.5 ms |
| **Mini U-Net (ONNX FP32)** | **0.9562** | **0.9772** | **0.9575** | **0.9779** | **0.9702** | **0.9866** | **48.5 ms** |

#### B. Trên tập Test thay nền phức tạp tổng hợp (Cluttered / Colored Backgrounds, n = 90)

| Phương pháp | IoU (Raw) | Dice (Raw) | IoU (+Morphology) | Dice (+Morphology) | Thời gian TB (ms) |
|---|---:|---:|---:|---:|---:|
| Otsu (LAB distance) | 0.7591 | 0.8361 | 0.8058 | 0.8591 | 15.4 ms |
| HSV Border-Distance | 0.6858 | 0.7912 | 0.6784 | 0.7837 | **6.0 ms** |
| GrabCut (5 iters) | **0.9527** | **0.9735** | **0.9511** | **0.9726** | 631.2 ms |
| **Mini U-Net (ONNX FP32)** | 0.8743 | 0.9280 | **0.8944** *(+2.01%)* | **0.9401** *(+1.21%)* | **49.1 ms** |

> **Nhận xét khách quan**:
> - Trên tập VITON-HD gốc (nhiều áo trắng/kem trùng nền trắng), **Mini U-Net vượt trội hoàn toàn** so với Otsu (+22.5% IoU), HSV (+19.4% IoU) và GrabCut (+9.1% IoU) đồng thời **nhanh gấp 15.5× so với GrabCut** (`48.5 ms` vs `752.5 ms`).
> - Trên tập nền phức tạp tổng hợp có độ tương phản cao giữa biên ngoài và vật thể chính giữa khung, GrabCut đạt IoU rất cao (`0.9511`) nhờ giả định hình chữ nhật trung tâm khớp với bố cục VITON-HD nhưng rất chậm (`631.2 ms`); **Mini U-Net + Morphology** đạt `0.8944` IoU / `0.9401` Dice trong chỉ `49.1 ms` (**nhanh gấp 12.9×**), và **Morphology giúp tăng +2.01% IoU** cho Mini U-Net nhờ loại đốm nền rời và lấp lỗ hổng bên trong áo.

![Biểu đồ so sánh phân đoạn](outputs/figures/exp1_2_segmentation_benchmark.png)

### Thí nghiệm 3: So sánh kích thước đầu vào Mini U-Net (`128 × 128` vs `256 × 256`)

| Cấu hình | Cách huấn luyện | Số tham số | Kích thước `.pt` | Studio Dice (+Morph) | Cluttered Dice (+Morph) | PyTorch CPU (ms) |
|---|---|---:|---:|---:|---:|---:|
| `mini_unet_128` (`128×128`) | 25 epoch từ đầu (`lr=1e-3`) | 450,593 | 1.759 MB | 0.9776 | 0.8801 | **26.9 ms** |
| `mini_unet_256` (`256×256`) | Progressive fine-tune từ `128×128` (`lr=5e-4`) | 450,593 | 1.759 MB | **0.9779** | **0.9401** *(+6.0%)* | 77.4 ms *(ONNX: 47.4 ms)* |

> Độ phân giải `256×256` giữ nguyên số tham số (`450,593`), cải thiện mạnh khả năng tổng quát hóa trên nền phức tạp (**+6.0% Dice**, từ `0.8801` lên `0.9401`), và khi chạy qua ONNX Runtime chỉ tốn `47.4 ms`.

### Thí nghiệm 4, 5 & 6: So sánh biến đổi hình học, cân bằng ánh sáng, che khuất & Hiệu năng End-to-End CPU

- **Thời gian biến đổi hình học trung bình** (trên ảnh người `768px` max dim):
  - **Affine**: `10.25 ms` | **Perspective**: `16.24 ms` | **TPS (12 điểm ngữ nghĩa)**: **`35.02 ms`** | **Piecewise Affine (Delaunay)**: `83.06 ms`.
- **Hiệu năng toàn bộ Pipeline End-to-End trên Windows CPU** (Mini U-Net ONNX + MediaPipe Pose + Occlusion + TPS + LAB Color Correction + Alpha Blending):
  - **Tổng thời gian xử lý trung bình**: **`464.9 ms`** (`~2.15 FPS`, median `461.5 ms`)
  - **Bộ nhớ RAM tiêu thụ tiến trình (RSS)**: **`652.8 MB`** (< 0.7 GB, thấp hơn rất nhiều so với giới hạn mục tiêu 4–8 GB).
- **Trực quan hóa kết quả thực nghiệm**:
  - Biểu đồ huấn luyện: [mini_unet_128_training_curves.png](file:///e:/v2/outputs/figures/mini_unet_128_training_curves.png), [mini_unet_training_curves.png](file:///e:/v2/outputs/figures/mini_unet_training_curves.png)
  - Dự đoán tập Test: [mini_unet_test_predictions.png](file:///e:/v2/outputs/figures/mini_unet_test_predictions.png)
  - So sánh 4 phương pháp Warping: [exp4_warping_comparison.png](file:///e:/v2/outputs/figures/exp4_warping_comparison.png)
  - So sánh Hiệu chỉnh ánh sáng LAB + Histogram: [exp5_color_correction_ablation.png](file:///e:/v2/outputs/figures/exp5_color_correction_ablation.png)
  - So sánh Mặt nạ che khuất (Mặt / Tóc / Cổ / Tay): [exp6_occlusion_ablation.png](file:///e:/v2/outputs/figures/exp6_occlusion_ablation.png)

### Thí nghiệm 7: Tối ưu hóa mô hình — PyTorch CPU vs ONNX FP32 vs ONNX INT8

| Phiên bản mô hình | Kích thước file | Thời gian TB (ms) | Tốc độ (FPS) | Độ lệch logit max | Test IoU | Test Dice | Khuyến nghị triển khai |
|---|---:|---:|---:|---:|---:|---:|---|
| PyTorch CPU (`.pt`) | 1.759 MB | 78.73 ms | 12.7 FPS | 0 (chuẩn) | 0.9562 | 0.9772 | Chỉ dùng khi huấn luyện |
| **ONNX FP32 (`mini_unet.onnx`)** | **1.724 MB** | **47.36 ms** *(1.66×)* | **21.1 FPS** | `8.58e-6` | **0.9562** | **0.9772** | **Mặc định (nhanh nhất, không cần PyTorch)** |
| ONNX INT8 (`mini_unet_int8.onnx`) | **0.466 MB** *(3.7× nhỏ hơn)* | 89.27 ms | 11.2 FPS | — | 0.9575 | 0.9779 | Tùy chọn khi cực kỳ giới hạn dung lượng đĩa |

> **Phân tích Quantization**: Dù lượng tử hóa động INT8 giảm kích thước file tới **3.7×** (`1.72 MB → 0.47 MB`) mà không làm giảm chất lượng mask, nhưng trên CPU AMD Ryzen 5 5600H (không có tập lệnh AVX-512 VNNI), chi phí tính toán `ConvInteger` động làm tăng độ trễ (`89.27 ms` so với `47.36 ms` của FP32). Do đó hệ thống giữ **ONNX FP32** làm backend mặc định và loại bỏ hoàn toàn phụ thuộc PyTorch khỏi ứng dụng inference (`requirements.txt`).

---

### Thí nghiệm nâng cấp V3 (Đối chứng có kiểm soát A–D & Kiểm toán dữ liệu)

Toàn bộ kết quả đo kiểm mới được lưu riêng tại [`outputs/upgrade_v3/abcd_benchmark_report.json`](outputs/upgrade_v3/abcd_benchmark_report.json) và [`outputs/upgrade_v3/dataset_audit.json`](outputs/upgrade_v3/dataset_audit.json) (giữ nguyên toàn bộ checkpoint và số liệu lịch sử ban đầu).

- **Kiểm toán dữ liệu (`python -m training.audit_dataset`)**:
  - `0` ảnh trùng MD5 và `0` chồng lấn `product_group` trong 599 ảnh `splits.json` (`419 train / 90 val / 90 test`).
  - Phân biệt ứng viên dHash (`80` cặp ở Hamming ≤ 3, `206` cặp ở Hamming ≤ 4) với cặp gần trùng được xác nhận qua RGB MAE + SSIM (**chỉ 1 cặp** `viton_00325` / `viton_00426`, cùng nằm trong `train` → **0 rò rỉ chéo tập**).
  - Xác nhận **7/12** ảnh demo `viton_00000..00011` trùng MD5 với `train` (và `00008_00.jpg` khớp `viton_00597` trong `train`); các bài đo end-to-end mới chỉ dùng cặp demo hoàn toàn ngoài `train` (`00006_00.jpg` + `00013_00.jpg`).
- **Giới hạn dữ liệu nền thật**: kho chưa có tập ảnh áo chụp nền thật ngoài đời có mask ground-truth thủ công; do đó ngoài miền **Studio thật (VITON-HD, n=90)**, hai miền **Synthetic Near-Color BG (n=90)** và **Synthetic Cluttered BG (n=90)** được tạo bằng bộ sinh tổng hợp với seed đánh giá cố định tách biệt hoàn toàn với tập train và ghi nhãn rõ là dữ liệu tổng hợp.
- **Boundary IoU**: theo Cheng et al. (CVPR 2021) với độ rộng dải biên $d = \max(2, \text{round}(0.02\sqrt{H^2+W^2})) = 13\text{ px}$ trên ảnh gốc `384×512` (cả hai mask rỗng → `1.0`, một mask rỗng → `0.0`).

| Biến thể (Test n = 90 / miền) | Studio (IoU / BIoU) | Synth Near-Color (IoU / BIoU) | Synth Cluttered (IoU / BIoU) | Macro 3 miền (IoU / Dice / BIoU) |
|---|---:|---:|---:|---:|
| **A**: Baseline Mini U-Net (`mini_unet_best.pt`) | `0.9577 / 0.7506` | `0.7598 / 0.3686` | `0.8960 / 0.6707` | `0.8712 / 0.9235 / 0.5966` |
| **A + Guided Filter** *(đối chiếu bổ sung)* | `0.9595 / 0.7723` | `0.7667 / 0.3971` | `0.9047 / 0.7177` | `0.8770 / 0.9270 / 0.6290` |
| **B**: Fine-tune `bs=4`, Aug V3 nền gần màu (`BCE+Dice`) | `0.9457 / 0.7325` | `0.8803 / 0.5456` | `0.8019 / 0.4883` | `0.8760 / 0.9289 / 0.5888` |
| **C**: Cấu hình B + `SobelEdgeLoss` (`edge_weight=0.05`) | `0.9514 / 0.7496` | `0.8535 / 0.5079` | `0.7967 / 0.4775` | `0.8672 / 0.9236 / 0.5784` |
| **D (GF OFF)**: Mô hình thắng Validation (**B**), tắt Guided Filter | `0.9457 / 0.7325` | `0.8803 / 0.5456` | `0.8019 / 0.4883` | `0.8760 / 0.9289 / 0.5888` |
| **D (GF ON — Mặc định)**: **B + Color Guided Filter** (`r=8, eps=1e-3`) → `t=0.55` → Morph(`3,5`) | **`0.9531 / 0.7785`** | **`0.8951 / 0.6406`** | **`0.8192 / 0.5830`** | **`0.8891 / 0.9362 / 0.6674`** |

- **ONNX FP32 & Hiệu năng độc lập không có PyTorch (Windows 10/11, Ryzen 5 5600H 12 luồng, RAM 7.36 GB)**:
  - Xuất **Config B** → [`checkpoints/upgrade_v3/mini_unet_v3_selected.onnx`](checkpoints/upgrade_v3/mini_unet_v3_selected.onnx) và cập nhật làm mặc định [`checkpoints/mini_unet.onnx`](checkpoints/mini_unet.onnx) *(bản cũ được sao lưu tại `checkpoints/mini_unet_legacy_baseline.onnx`)*.
  - Sai lệch logit tối đa PyTorch vs ONNX FP32: **`7.87e-6`**, kích thước **`1.724 MB`** (`450,593` tham số).
  - Độ trễ phân đoạn (`warmup=5, runs=30`): PyTorch CPU median `58.40 ms` vs **ONNX FP32 median `36.98 ms`** (`27.0 FPS`).
  - RAM đỉnh riêng biệt: **Huấn luyện (`bs=4`)**: `623.6 MB` (B) / `610.4 MB` (C); **Inference độc lập không import PyTorch** (`warmup=2, runs=10`): median **`371.98 ms`** (`2.69 FPS`, Peak RAM **`334.3 MB`** khi bật Guided Filter; `362.38 ms` / `318.9 MB` khi tắt Guided Filter).

![So sánh A-D](outputs/upgrade_v3/figures/abcd_metrics_comparison.png)

---

### Thí nghiệm nâng cấp V3 End-to-End (Giai đoạn 0–6: Human Parsing, 22–26 Điểm, Kéo Thả SVG & Khôi Phục Áo Cũ)

Báo cáo đầy đủ và ảnh đối chứng trước/sau lưu tại:
- Baseline chẩn đoán lỗi cổ/vai (Giai đoạn 0): [`outputs/upgrade_v3_stage0_baseline/stage0_baseline_report.json`](outputs/upgrade_v3_stage0_baseline/stage0_baseline_report.json)
- Benchmark kiểm chứng A → B → C → D trên 7 ca thử đồ cuối (Giai đoạn 6): [`outputs/upgrade_v3_final/ablation_abcd_tryon_report.json`](outputs/upgrade_v3_final/ablation_abcd_tryon_report.json) và [`outputs/upgrade_v3_final/figures/`](outputs/upgrade_v3_final/figures/)

**Môi trường đo thực tế**: Windows 11, Intel64 CPU, RAM hệ thống `15.86 GB`, GPU `NVIDIA GeForce RTX 3060 (12288 MiB VRAM, driver 610.88)`, Python `3.11.18`, `onnxruntime 1.32.0` (`CPUExecutionProvider`, không nạp PyTorch), `mediapipe 0.10.21`, `gradio 6.33.1`, độ phân giải xử lý `576×768` (`max_dim=768`).

| Ca kiểm thử (A → B → C → D) | A: Baseline 12đ | B: +FASHN Parsing & Occlusion | C: +Schema 22–26đ & Preset | D: +Khôi phục áo cũ (OpenCV DIP) | Ghi nhận chính |
|---|---|---|---|---|---|
| **1a. Áo hồng → Áo đỏ (`match_old_garment`)** | 654 px hồng (Stage 0 gốc: 2,975 px) | 654 px (sửa đục lỗ cổ/tay) | 959 px (cổ/vai/tay khớp áo cũ) | **`58 px` hồng** (-98.1% vs Stage 0), 0 flips, MAE ngoài ROI `0.0000` | Loại sạch viền hồng ở cổ, vai, cửa tay (sọc trắng biến mất) |
| **1b. Áo hồng → Áo đỏ (`follow_product`)** | 654 px | 654 px | 2,366 px (giữ cổ rộng & gấu thả của sản phẩm) | **`96 px` hồng** (-95.9% vs C), 0 flips | Phục hồi da cổ sạch bên trong cổ rộng áo đỏ |
| **2. Dài tay → Ngắn tay (`00006 → 00017`)** | 20.82% áo cũ lộ | 20.82% | 16.59% | **16.59%** + tái tạo ước lượng da tay theo pose (`14,160 px`) | Tránh xóa mất cánh tay thành bàn tay lơ lửng |
| **3. Áo phông + Quần → Váy liền (`dress`)** | 34.27% (9,009 px hồng) | 34.16% (9,008 px) | 13.08% (5,023 px, `hem_y=716.9`) | **`68 px` hồng** (-98.6%), bàn tay giữ trên váy (`hands_leak=0.030`) | Không kéo gấu váy về gấu áo phông cũ |
| **4a. Tay đan trước eo (`00069 → 00017`)** | `hands_leak=0.317`, `hair_leak=0.185` | **`hands_leak=0.027`**, **`hair_leak=0.010`** | `hands_leak=0.032`, `hair_leak=0.000` | **`hands_leak=0.032`**, `out_mae=0.0000` | Bàn tay & cổ tay giữ nguyên phía trước áo |
| **4b. Tóc dài phủ ngực (`00057 → 00017`)** | `hair_leak=0.606` (mất 60% tóc) | **`hair_leak=0.018`** (giữ 98.2% tóc) | `hair_leak=0.015`, lộ giảm 18.4% → 9.6% | **`hair_leak=0.015`**, `out_mae=0.0000` | Tóc dài rủ tự nhiên trên bề mặt áo mới |
| **5. Áo có logo/chữ VANS (`00013 → 00055`)** | 10.36% (4,463 px hồng) | 10.36% (4,463 px) | 3.52% (1,407 px) | **`53 px` hồng** (-98.8%), 0 flips | Chữ VANS sắc nét, tay áo khớp sạch |

**Thời gian & RAM đo kiểm trên Windows CPU (không PyTorch, `576×768`)**:

| Chế độ đo | Warmup / Runs | Median (ms) | Mean ± Std (ms) | Peak RAM tiến trình |
|---|---:|---:|---:|---:|
| Pipeline CPU cơ bản (không Human Parser) | 2 / 6 | **494.16 ms** | `492.72 ± 14.27 ms` | `1,471.7 MB` |
| Pipeline V3 đầy đủ (+FASHN ONNX chưa cache) | 1 / 5 | **1,942.22 ms** | `1,947.68 ± 25.17 ms` | `2,495.8 MB` |
| Kéo/thả node TPS (dùng cache, không chạy lại Seg/Pose/Parser) | 2 / 8 | **513.74 ms** | `517.02 ± 19.58 ms` | `2,483.2 MB` |
| Kéo/thả node Contour Mesh (dùng cache) | 2 / 8 | **487.37 ms** | `499.94 ± 31.37 ms` | `2,483.3 MB` |

![Ablation A-D Pink to Red](outputs/upgrade_v3_final/figures/ablation_case1_pink_to_red_match.png)

---

## 7. Cấu trúc thư mục & Hướng dẫn chạy

```text
e:\v2\
├── main.py                              # Lệnh chạy duy nhất cho ứng dụng Gradio (không cần PyTorch)
├── config.py                            # Cấu hình tập trung (đường dẫn, kiến trúc, DIP defaults)
├── requirements.txt                     # Thư viện inference CPU (KHÔNG chứa PyTorch)
├── requirements-train.txt               # Thư viện huấn luyện, export ONNX, pytest
├── models/
│   └── mini_unet.py                     # Kiến trúc Mini U-Net (450,593 tham số) & bộ đếm tham số
├── training/
│   ├── prepare_dataset.py               # Tải subset VITON-HD, kiểm tra, loại trùng lặp, chia 70/15/15
│   ├── dataset.py                       # PyTorch Dataset + DataLoader (letterbox + nearest-neighbor mask)
│   ├── augmentation.py                  # Augmentation đồng bộ ảnh/mask + thay nền (chỉ tập train)
│   ├── losses.py                        # BCEWithLogitsLoss + SoftDiceLoss + tùy chọn SobelEdgeLoss
│   ├── train.py                         # Huấn luyện 3 giai đoạn + Early Stopping + vẽ biểu đồ
│   ├── validation.py                    # Validation không cập nhật trọng số
│   ├── evaluate.py                      # Đánh giá đối chiếu trên tập test
│   └── export_onnx.py                   # Xuất ONNX FP32/INT8 & benchmark PyTorch vs ONNX
├── processing/
│   ├── preprocessing.py                 # Đọc ảnh RGB/RGBA, resize, letterbox, lọc Gaussian
│   ├── segmentation.py                  # Mini U-Net ONNX/Torch + Otsu, HSV, GrabCut, Alpha
│   ├── morphology.py                    # Threshold, Erode, Dilate, Open, Close, CC, Hole-fill, Feathering
│   ├── pose_detection.py                # MediaPipe Pose pretrained (33 điểm + person mask)
│   ├── landmark_matching.py             # Phát hiện 12 điểm đặc trưng áo & khớp cơ thể + chỉnh tay
│   ├── geometric_transform.py           # Affine, Perspective, Piecewise Affine, TPS (đồng bộ RGB & mask)
│   ├── occlusion.py                     # Mặt nạ bảo vệ Mặt, Tóc/Cổ, Cánh tay/Bàn tay
│   ├── color_correction.py              # Hiệu chỉnh ánh sáng CIELAB + Controlled Histogram Matching
│   ├── blending.py                      # Opaque-Core Alpha Blending, Contact Shadow, Poisson Blending
│   └── pipeline.py                      # Ghép nối pipeline hai nhánh hoàn chỉnh
├── ui/
│   └── interface.py                     # Giao diện Gradio đầy đủ (so sánh, trung gian, chỉnh điểm thủ công)
├── evaluation/
│   ├── metrics.py                       # IoU, Dice, Precision, Recall, paired PSNR/SSIM, RAM/CPU profiler
│   └── experiments.py                   # Bộ 7 nhóm thực nghiệm tự động
├── notebooks/
│   └── train_mini_unet_colab_kaggle.ipynb  # Notebook huấn luyện trên Colab / Kaggle GPU
├── tests/                               # Bộ kiểm thử tự động pytest (13/13 passed)
├── checkpoints/                         # mini_unet_best.pt, mini_unet_128_best.pt, mini_unet.onnx, mini_unet_int8.onnx
├── dataset/                             # 599 ảnh thực VITON-HD + splits.json + samples/
└── outputs/                             # Biểu đồ thực nghiệm, bảng JSON benchmark & kết quả thử áo
```

### Cài đặt & Sử dụng (PowerShell trên Windows — CPU mặc định, tùy chọn ONNX / GPU)

Toàn bộ thư viện runtime được cài đặt cô lập trong `.venv` (Python 3.11, **không cần PyTorch** cho `python main.py`).

```powershell
# 1. Kích hoạt môi trường ảo cục bộ trong thư mục dự án (PowerShell)
.\.venv\Scripts\Activate.ps1

# 2. Chạy ứng dụng Web Gradio 6 (CPU cơ bản bằng Mini U-Net ONNX; tự nhận FASHN Human Parser ONNX nếu có)
python main.py
# Hoặc chỉ định cổng / không tự mở trình duyệt:
python main.py --host 127.0.0.1 --port 7860 --no-browser
```

### Quản lý ảnh mẫu thử đồ

- Thêm ảnh trực tiếp vào `dataset/samples/persons/` hoặc `dataset/samples/garments/`; thư mục con cũng được quét tự động. Hỗ trợ `.jpg`, `.jpeg`, `.png` và `.webp`; không giới hạn số ảnh mẫu.
- Ảnh trang phục được phân nhóm theo tên tệp/thư mục: `ao` (mặc định cho ảnh mẫu cũ), `quan`/`quan_dai`, `quan_ngan`/`shorts`, `vay`/`skirt`, `dam`/`dam_dai`, `dam_ngan`/`short_dress`. Ví dụ `quan_ngan_den.webp` được xếp vào quần ngắn.
- Chọn loại trang phục trong giao diện để lọc thư viện ảnh tương ứng, rồi bấm ảnh mẫu để đưa vào ô thử đồ. Có thể tải ảnh người hoặc trang phục bên ngoài dataset trực tiếp tại hai ô ảnh.
- Trước khi chạy, hệ thống kiểm tra vùng cơ thể theo loại đồ: áo cần thấy vai/hông; quần dài, chân váy (do có thể dài chấm đất) và đầm dài cần thấy đầu gối, cổ chân và bàn chân; các kiểu ngắn cần vùng vai/hông/đầu gối phù hợp. Ảnh bị cắt chân sẽ bị từ chối cho loại cần toàn bộ chân thay vì được giới thiệu là ảnh toàn thân.

```powershell
# 3. Chạy kiểm thử tự động (24 passed, 1 torch-only skipped trên môi trường CPU không PyTorch)
python -m pytest -v tests/test_processing.py tests/test_onnx_and_ui.py tests/test_upgrade_v3.py tests/test_upgrade_v3_pipeline.py

# 4. Tái lập chẩn đoán Baseline Giai đoạn 0 & Benchmark đối chứng A-D Giai đoạn 6
python -m evaluation.stage0_baseline
python -m evaluation.stage6_ablation

# 5. (Tùy chọn) Chuẩn bị dataset / Huấn luyện Mini U-Net / Xuất ONNX (cần cài thêm requirements-train.txt)
python -m training.prepare_dataset --num-samples 600 --seed 42
python -m training.train --image-size 256 --batch-size 4 --epochs 25 --lr 0.0005
python -m training.export_onnx
```

#### Cách chọn Backend & Cấu hình phần cứng

- **Luồng CPU cơ bản (RAM 7–14 GB, không cần GPU / không cần PyTorch)**: chọn `Human Parsing = Tắt (none)` hoặc giữ `Tự động (auto)` — nếu chưa có checkpoint `checkpoints/human_parsing/fashn/onnx/model_quantized.onnx`, ứng dụng tự lùi về đường CPU cơ bản (`~494 ms/ảnh`).
- **Luồng V3 chuẩn với FASHN Human Parser ONNX (mặc định khi có checkpoint `63.7 MB`)**: tự động tách 18 lớp người trên CPU (`~1.9 s` lần đầu, `~487–513 ms` khi kéo thả điểm nhờ cache), bật sẵn `OpenCV Context-Aware Restore` cho vùng áo cũ lộ.
- **Tùy chọn LaMa ONNX (`checkpoints/inpainting/lama_fp32.onnx`, Apache-2.0)**: chọn `Thuật toán khôi phục = LaMa ONNX` trong UI khi cần đối chứng vùng hở lớn (`~2.6–6.1 s` CPU).
- **Tùy chọn sinh ảnh GPU (CatVTON / FASHN VTON v1.5 — Bước E)**: cần môi trường PyTorch CUDA + Diffusers cài tách riêng trên máy có GPU NVIDIA (khuyến nghị VRAM ≥ 8–12 GB, batch 1); không nhập vào luồng mặc định `python main.py`.

#### Lưu ý bản quyền các mô hình tham khảo / tùy chọn
- **Mini U-Net & toàn bộ mã xử lý ảnh số / giao diện SVG**: mã nguồn tự triển khai trong kho dự án.
- **FitDiT (`BoyuanJiang/FitDiT`)**: chỉ tham khảo thiết kế phân tách chức năng (**CC BY-NC-SA 4.0**, phi thương mại).
- **FASHN Human Parser (`fashn-ai/fashn-human-parser` / ONNX)**: **NVIDIA SegFormer Source Code License** (nghiên cứu / phi thương mại).
- **LaMa ONNX (`Carve/LaMa-ONNX`) & MediaPipe Pose**: **Apache-2.0**.
