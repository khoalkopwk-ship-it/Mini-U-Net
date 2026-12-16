# Cơ Sở Lý Thuyết — Lightweight Virtual Try-On V3

Tài liệu lý thuyết tự đọc (self-contained) phục vụ báo cáo và bảo vệ đồ án môn **Xử lý ảnh số (Digital Image Processing — HCMUTE)**. Toàn bộ ký hiệu, công thức, cấu hình mặc định/tùy chọn và tham chiếu hàm đều được đối chiếu trực tiếp với mã nguồn thực tế trong kho lưu trữ.

---

## Mục lục

1. [Bài toán và kiến trúc tổng quát](#1-bài-toán-và-kiến-trúc-tổng-quát)
2. [Mini U-Net, MediaPipe Pose và ONNX Runtime](#2-mini-u-net-mediapipe-pose-và-onnx-runtime)
3. [Huấn luyện và hàm mất mát](#3-huấn-luyện-và-hàm-mất-mát)
4. [Phân đoạn và hậu xử lý bằng Xử lý ảnh số](#4-phân-đoạn-và-hậu-xử-lý-bằng-xử-lý-ảnh-số)
5. [Biến đổi hình học, ánh sáng và ghép ảnh](#5-biến-đổi-hình-học-ánh-sáng-và-ghép-ảnh)
6. [Đánh giá, ví dụ tính tay và giới hạn hệ thống](#6-đánh-giá-ví-dụ-tính-tay-và-giới-hạn-hệ-thống)
7. [Bảng tổng hợp trạng thái các phương pháp trong repo](#7-bảng-tổng-hợp-trạng-thái-các-phương-pháp-trong-repo)
8. [Phân đoạn người đa lớp và sửa lỗi che khuất (Nâng cấp V3)](#8-phân-đoạn-người-đa-lớp-và-sửa-lỗi-che-khuất-nâng-cấp-v3)
9. [Hệ tọa độ điểm đặc trưng, ánh xạ ngược, kéo thả đồng bộ và Contour Mesh Warp](#9-hệ-tọa-độ-điểm-đặc-trưng-ánh-xạ-ngược-kéo-thả-đồng-bộ-và-contour-mesh-warp)
10. [Phân rã 4 vùng và khôi phục trang phục cũ còn lộ](#10-phân-rã-4-vùng-và-khôi-phục-trang-phục-cũ-còn-lộ)
11. [Các chỉ số đầu ra thử đồ cuối, tham khảo FitDiT và giới hạn từng backend](#11-các-chỉ-số-đầu-ra-thử-đồ-cuối-tham-khảo-fitdit-và-giới-hạn-từng-backend)

---

## 1. Bài toán và kiến trúc tổng quát

### 1.1 Phát biểu bài toán Thử Áo Ảo 2D (2D Virtual Try-On)

- **Đầu vào (Inputs)**:
  1. Ảnh người $I_p \in \{0,\dots,255\}^{H_p \times W_p \times 3}$ (RGB).
  2. Ảnh trang phục $I_g \in \{0,\dots,255\}^{H_g \times W_g \times C}$ với $C \in \{3, 4\}$ (RGB hoặc RGBA / PNG bảng màu có kênh trong suốt $\alpha_g \in \{0,\dots,255\}^{H_g \times W_g}$).
- **Đầu ra (Outputs)**:
  - Ảnh thử áo $I_{\text{out}} \in \{0,\dots,255\}^{H_p \times W_p \times 3}$ trong đó trang phục mới đã được tách nền, biến dạng khớp theo hình học thân trên của người, hài hòa ánh sáng và ghép tự nhiên lên người mà vẫn bảo toàn khuôn mặt, tóc, cổ, cánh tay che trước và hậu cảnh.

### 1.2 Kiến trúc hai nhánh (Dual-Branch Pipeline)

Hệ thống được triển khai trong [`processing/pipeline.py`](../processing/pipeline.py) (`VirtualTryOnPipeline.run`) gồm hai nhánh độc lập hợp nhất ở bước căn chỉnh – biến dạng – ghép ảnh:

```mermaid
flowchart LR
    G["Ảnh trang phục (RGB/RGBA/Palette PNG)"] --> GP["Tiền xử lý & Kiểm tra Alpha<br/>(preprocessing.py)"]
    GP --> GS["Phân đoạn áo<br/>Auto-Alpha / Mini U-Net ONNX FP32<br/>hoặc Otsu / HSV / GrabCut"]
    GS --> GF["Color Guided Filter (mặc định)<br/>r=8, eps=1e-3 (guided_filter.py)"]
    GF --> GM["Threshold (0.55) + Morphology<br/>Open(3), Close(5), CC, Bounded Hole-Fill"]
    GM --> GL["12 Landmark Áo Ngữ Nghĩa<br/>(landmark_matching.py)"]

    P["Ảnh người (RGB)"] --> PP["Tiền xử lý Resize max 768px<br/>(preprocessing.py)"]
    PP --> PD["MediaPipe Pose<br/>(pose_detection.py)"]
    PD --> PL["Khớp vai, hông, khuỷu, cổ tay, mặt"]
    PL --> OC["Mặt nạ che khuất<br/>Mặt + Tóc/Cổ + Tay (occlusion.py)"]

    GL --> LM["Ghép cặp 12 điểm + Chỉnh tay"]
    PL --> LM
    LM --> WR["Biến dạng đồng bộ RGB, Mask, Alpha<br/>TPS (mặc định) / Piecewise / Persp / Affine"]
    WR --> CC["Hiệu chỉnh ánh sáng CIELAB L*<br/>+ CDF Histogram (color_correction.py)"]
    CC --> BL["Opaque-Core Alpha Blending<br/>+ Contact Shadow / tùy chọn Poisson"]
    OC --> BL
    BL --> OUT["Ảnh kết quả & So sánh Before/After"]
```

**Phân tách vai trò giữa Deep Learning và Xử lý ảnh số**:
- **Mini U-Net (Deep Learning nhẹ, 450,593 tham số)**: chỉ đảm nhiệm **tạo bản đồ xác suất phân đoạn áo** để giải quyết các trường hợp phân ngưỡng màu cổ điển dễ thất bại (áo sáng trên nền sáng, áo họa tiết hoặc nền gần màu áo).
- **MediaPipe Pose (Pretrained nhẹ)**: cung cấp tọa độ khung xương cơ thể và mặt nạ dáng người trên CPU.
- **Xử lý ảnh số (trọng tâm đồ án)**: đảm nhiệm toàn bộ chuỗi còn lại — xử lý kênh alpha và khử viền bán trong suốt, lọc biên bảo toàn cạnh (Guided Filter), hình thái học toán học (Morphology), trích xuất landmark từ contour, biến dạng hình học 2D (Affine / Homography / Delaunay / TPS), phát hiện da & mặt nạ che khuất, hài hòa ánh sáng CIELAB/Histogram và phối trộn ảnh.

### 1.3 Vai trò tham khảo của FitDiT và phạm vi giới hạn 2D

Kho mã nguồn `BoyuanJiang/FitDiT` là tài liệu tham khảo về **phân rã chức năng** (tách nhánh người – nhánh áo – bảo vệ đầu/mặt – sinh ảnh thử đồ). FitDiT gốc sử dụng hai mạng Diffusion Transformer cỡ hàng tỷ tham số (`SD3Transformer2DModel_Garm`, `SD3Transformer2DModel_Vton`), hai bộ mã hóa CLIP Vision lớn, SD3 VAE, DWPose ONNX và hai mạng SCHP Human Parsing, đòi hỏi GPU NVIDIA 16–24 GB VRAM.

Dự án **Lightweight Virtual Try-On V3** giữ nguyên tinh thần phân rã chức năng nhưng giới hạn chặt trong **Mini U-Net + Xử lý ảnh số 2D** để chạy trực tiếp trên **Windows CPU** (`RAM < 1 GB`, không cần PyTorch khi inference). Đổi lại, phạm vi 2D không có cơ chế sinh ảnh (inpainting/diffusion) để vẽ lại da bị che hay tạo nếp gấp 3D mới.

---

## 2. Mini U-Net, MediaPipe Pose và ONNX Runtime

### 2.1 Phân đoạn nhị phân, Tensor đầu vào, Logits và Ngưỡng hóa

Bài toán phân đoạn trang phục nhị phân gán cho mỗi điểm ảnh $(i, j)$ một nhãn $y_{i,j} \in \{0, 1\}$ (`0`: nền, `1`: áo).

1. **Tiền xử lý Letterbox** ([`processing/preprocessing.py`](../processing/preprocessing.py): `preprocess_for_unet`): ảnh RGB bất kỳ được co giãn giữ nguyên tỉ lệ khung hình và đệm viền theo màu trung vị của 4 cạnh ảnh về hình vuông $256 \times 256$, chuẩn hóa về $[0, 1]$ và chuyển thứ tự kênh sang tensor $X \in \mathbb{R}^{1 \times 3 \times 256 \times 256}$.
2. **Đầu ra Logits**: mạng Mini U-Net xuất ra tensor $Z \in \mathbb{R}^{1 \times 1 \times 256 \times 256}$ chứa **raw logits** $z_{i,j} \in (-\infty, +\infty)$ (không gắn lớp Sigmoid ở cuối `forward()` để tránh bão hòa gradient khi dùng `BCEWithLogitsLoss`).
3. **Xác suất & Ngưỡng hóa**: khi inference, áp dụng hàm Sigmoid:
   $$\hat{p}_{i,j} = \sigma(z_{i,j}) = \frac{1}{1 + e^{-z_{i,j}}} \in (0, 1)$$
   sau đó khôi phục về hệ tọa độ gốc $(H_g, W_g)$ bằng `unletterbox_prob_map` (cắt phần đệm và nội suy song tuyến), lọc tùy chọn bằng Guided Filter rồi phân ngưỡng với ngưỡng $\tau$ (mặc định $\tau = 0.55$, chọn trên tập validation):
   $$M_{i,j} = \begin{cases} 255 & \text{nếu } \hat{p}_{i,j} \ge \tau \\ 0 & \text{nếu } \hat{p}_{i,j} < \tau \end{cases}$$

### 2.2 Kiến trúc Mini U-Net và bảng kích thước Tensor thực tế

Định nghĩa tại [`models/mini_unet.py`](../models/mini_unet.py) (`MiniUNet`, `DoubleConv`, `UpBlock`):

- **Conv2d ($3 \times 3$, padding $1$)**: thực hiện tích chập 2D rời rạc (cross-correlation) với bộ lọc học được; kết hợp `BatchNorm2d` (chuẩn hóa phân bố kích hoạt theo batch) và `ReLU` ($\max(0, x)$). Mỗi khối `DoubleConv` gồm 2 lớp `Conv3×3 → BN → ReLU` nối tiếp.
- **Encoder (nhánh thu nhỏ)**: 3 tầng `16 → 32 → 64` kênh xen kẽ `MaxPool2d(2, stride=2)` giúp giảm một nửa kích thước không gian mỗi tầng, tăng trường cảm nhận (receptive field) để nắm bắt hình dáng tổng thể của áo.
- **Bottleneck**: `DoubleConv(64 → 128)` ở độ phân giải $32 \times 32$, trích xuất ngữ cảnh toàn cục (phân biệt cổ áo, thân áo, tay áo với nền gần màu).
- **Decoder (nhánh khôi phục) & Skip Connections**: mỗi tầng `UpBlock` phóng đại không gian $\times 2$ bằng nội suy song tuyến `Upsample(bilinear) + Conv1×1` (mặc định, tránh hiệu ứng bàn cờ checkerboard) hoặc `ConvTranspose2d(2, stride=2)` (tùy chọn), rồi nối kênh (`torch.cat`) với feature map cùng độ phân giải từ Encoder (**Skip Connection**) để khôi phục chính xác đường biên mảnh của áo.

**Bảng kích thước Tensor và số tham số xác minh trực tiếp từ `python -m models.mini_unet`** (`upsample_mode="bilinear"`, **tổng tham số = 450,593**; chế độ `"transpose"` = **482,737**):

| Tầng | Khối trong [`models/mini_unet.py`](../models/mini_unet.py) | Kích thước Tensor đầu ra |
|---|---|---|
| Input | Ảnh RGB letterbox chuẩn hóa `[0, 1]` | `(1, 3, 256, 256)` |
| Encoder 1 | `enc1`: `DoubleConv(3 → 16)` *(Skip 1)* | `(1, 16, 256, 256)` |
| MaxPool 1 | `pool1`: `MaxPool2d(2, 2)` | `(1, 16, 128, 128)` |
| Encoder 2 | `enc2`: `DoubleConv(16 → 32)` *(Skip 2)* | `(1, 32, 128, 128)` |
| MaxPool 2 | `pool2`: `MaxPool2d(2, 2)` | `(1, 32, 64, 64)` |
| Encoder 3 | `enc3`: `DoubleConv(32 → 64)` *(Skip 3)* | `(1, 64, 64, 64)` |
| MaxPool 3 | `pool3`: `MaxPool2d(2, 2)` | `(1, 64, 32, 32)` |
| Bottleneck | `bottleneck`: `DoubleConv(64 → 128)` | `(1, 128, 32, 32)` |
| Decoder 3 | `dec3`: `Up(128→64) + Cat(Skip 3) + DoubleConv(128→64)` | `(1, 64, 64, 64)` |
| Decoder 2 | `dec2`: `Up(64→32) + Cat(Skip 2) + DoubleConv(64→32)` | `(1, 32, 128, 128)` |
| Decoder 1 | `dec1`: `Up(32→16) + Cat(Skip 1) + DoubleConv(32→16)` | `(1, 16, 256, 256)` |
| Output Head | `head`: `Conv2d(16 → 1, kernel_size=1)` *(Raw Logits)* | `(1, 1, 256, 256)` |

### 2.3 MediaPipe Pose và xử lý Landmark cơ thể

Trong [`processing/pose_detection.py`](../processing/pose_detection.py) (`PoseDetector`), dự án sử dụng `mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=True)`:

- **Tọa độ Landmark & độ tin cậy (`visibility`)**: mỗi khớp $k$ trả về tọa độ chuẩn hóa $(x_k^{\text{norm}}, y_k^{\text{norm}}) \in [0, 1]^2$ (quy đổi sang pixel $(x_k^{\text{norm}} W_p, y_k^{\text{norm}} H_p)$) và điểm độ tin cậy $v_k \in [0, 1]$.
- **Khớp dự án sử dụng**: mũi, mắt, tai, miệng (tạo mask bảo vệ mặt/tóc/cổ); vai trái/phải, hông trái/phải (xác định trục thân người); khuỷu tay, cổ tay, ngón trỏ/út (xác định mặt nạ che khuất tay khi $v_k \ge 0.35$).
- **Chuẩn hóa trái–phải theo hệ tọa độ ảnh (`get_image_ordered_torso`)**: với người quay mặt về camera, vai *phải* giải phẫu nằm bên *trái* ảnh ($x$ nhỏ hơn). Hàm tự động sắp xếp `shoulder_left`, `shoulder_right`, `hip_left`, `hip_right` theo thứ tự $x$ tăng dần để áo không bao giờ bị lật ngang.
- **Dự phòng khi cắt khung ảnh hông hoặc không nhận ra người**: nếu `visibility` vùng hông `< 0.25` (ảnh chân dung bán thân), hông được ước lượng tỉ lệ theo độ rộng vai (`1.45 × shoulder_width`). Nếu MediaPipe không phát hiện người, `_fallback_pose` cung cấp tư thế chuẩn để tránh treo ứng dụng.

### 2.4 Vai trò của ONNX Runtime CPU khi triển khai

PyTorch là thư viện huấn luyện nặng (~120–2500 MB) và có chi phí điều phối tensor trên CPU cao hơn công cụ suy luận chuyên dụng. Sau khi huấn luyện xong, mô hình được xuất sang chuẩn **ONNX FP32** (opset 17, constant folding — [`training/export_onnx.py`](../training/export_onnx.py), [`evaluation/upgrade_v3_benchmark.py`](../evaluation/upgrade_v3_benchmark.py)):

- [`processing/segmentation.py`](../processing/segmentation.py) (`MiniUNetONNXSegmenter`) chạy trực tiếp trên `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` với `ORT_ENABLE_ALL` và 4 luồng CPU.
- **Lợi ích đo thực tế**: sai lệch logit tối đa so với PyTorch chỉ $7.87 \times 10^{-6}$, dung lượng file chỉ `1.72 MB`, giảm độ trễ trung vị phân đoạn trên Ryzen 5 5600H từ `58.40 ms` (PyTorch CPU) xuống còn **`36.98 ms`** (~1.58× nhanh hơn) và **loại bỏ hoàn toàn phụ thuộc PyTorch khỏi ứng dụng inference** (`requirements.txt`, đã kiểm chứng bằng test `test_onnx_inference_requires_no_pytorch_import`).

---

## 3. Huấn luyện và hàm mất mát

### 3.1 Quy trình huấn luyện 3 giai đoạn

Cài đặt tại [`training/train.py`](../training/train.py) (`train_mini_unet`) và [`training/validation.py`](../training/validation.py) (`run_validation`):

1. **Giai đoạn 1 — Trước huấn luyện**: cố định hạt giống ngẫu nhiên (`seed=42` cho Python, NumPy, PyTorch); nạp tập `train / val / test` từ [`dataset/splits.json`](../dataset/splits.json) (đã kiểm toán 0% rò rỉ dữ liệu); gắn `GarmentTrainAugmentor` **duy nhất trên tập `train`**; khởi tạo `MiniUNet`, hàm mất mát `CombinedSegmentationLoss`, bộ tối ưu `Adam` và `ReduceLROnPlateau`.
2. **Giai đoạn 2 — Trong mỗi epoch**:
   - *Huấn luyện (`model.train()`)*: duyệt toàn bộ batch `train` (kích thước `batch_size=4` khi fine-tune CPU để giữ Peak RAM `< 650 MB`), lan truyền xuôi tính `loss`, lan truyền ngược `loss.backward()`, cắt chuẩn gradient (`max_norm=1.0`) và cập nhật trọng số `optimizer.step()`.
   - *Kiểm định (`model.eval()` + `torch.no_grad()`)*: sau khi hết batch train, đánh giá trên 90 ảnh `val` (**tuyệt đối không cập nhật trọng số**), tính `val_loss`, `val_IoU`, `val_Dice`, `val_Boundary_IoU`. Lưu checkpoint tốt nhất theo tiêu chí validation (`combined = 0.5 * Dice + 0.5 * Boundary IoU` ở bước nâng cấp V3) và kích hoạt Early Stopping nếu không cải thiện.
3. **Giai đoạn 3 — Sau huấn luyện**: khôi phục checkpoint có điểm validation cao nhất, chốt mọi siêu tham số hậu xử lý (ngưỡng $\tau$, kernel Morphology, Guided Filter $r, \varepsilon$) trên `val`, rồi mới đánh giá trên tập `test` chưa từng sử dụng để chọn tham số.

### 3.2 Các công thức hàm mất mát (theo mã nguồn [`training/losses.py`](../training/losses.py))

Cho một mini-batch gồm $B$ ảnh, kích thước $H \times W$, với raw logits dự đoán $z_{b,i,j} \in \mathbb{R}$ và nhãn nhị phân ground-truth $y_{b,i,j} \in \{0, 1\}$.

#### a) Hàm Sigmoid (tính **một lần duy nhất** trong `CombinedSegmentationLoss.forward`)
$$\hat{p}_{b,i,j} = \sigma(z_{b,i,j}) = \frac{1}{1 + e^{-z_{b,i,j}}}$$
- **Đầu vào**: `logits` $(B, 1, H, W)$. **Đầu ra**: `probs` $(B, 1, H, W) \in (0, 1)$ dùng chung cho Soft Dice và Sobel Edge Loss.

#### b) Binary Cross-Entropy với Logits (`nn.BCEWithLogitsLoss`, reduction=`mean`)
$$\mathcal{L}_{\text{BCE}}(z, y) = \frac{1}{B \cdot H \cdot W} \sum_{b=1}^{B} \sum_{i=1}^{H} \sum_{j=1}^{W} \Big[ \max(z_{b,i,j}, 0) - z_{b,i,j} y_{b,i,j} + \ln\big(1 + e^{-|z_{b,i,j}|}\big) \Big]$$
- **Ý nghĩa**: phạt sai số phân loại từng điểm ảnh độc lập; dạng log-sum-exp từ raw logits đảm bảo ổn định số học.

#### c) Soft Dice Loss ([`training/losses.py`](../training/losses.py): `SoftDiceLoss.forward_from_probs`)
Tính hệ số Dice khả vi trên từng ảnh $b$ rồi lấy trung bình theo batch $B$, với hệ số làm trơn $s = 1.0$ (`smooth=1.0`):
$$\text{SoftDice}_b(\hat{p}_b, y_b) = \frac{2 \sum_{i,j} \hat{p}_{b,i,j} y_{b,i,j} + s}{\sum_{i,j} \hat{p}_{b,i,j} + \sum_{i,j} y_{b,i,j} + s}$$
$$\mathcal{L}_{\text{Dice}}(\hat{p}, y) = \frac{1}{B} \sum_{b=1}^{B} \big(1 - \text{SoftDice}_b(\hat{p}_b, y_b)\big)$$
- **Ý nghĩa**: tối ưu trực tiếp độ chồng lấn vùng, ổn định khi tỉ lệ diện tích áo/nền thay đổi lớn (từ 23.6% đến 74.6% khung hình).

#### d) Sobel Edge Loss ([`training/losses.py`](../training/losses.py): `SobelEdgeLoss.forward_from_probs`)
Tích chập bản đồ xác suất $\hat{p}$ và mặt nạ chuẩn $y$ với hai bộ lọc Sobel $3 \times 3$ cố định (`padding=1`):
$$K_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad K_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$
Độ lớn gradient biên tại mỗi pixel ($\varepsilon = 10^{-6}$ để đạo hàm hữu hạn tại điểm gradient bằng 0):
$$|\nabla u| = \sqrt{(u * K_x)^2 + (u * K_y)^2 + \varepsilon}$$
Mất mát biên $L_1$ lấy trung bình toàn bộ $B \cdot H \cdot W$ pixel (`F.l1_loss`):
$$\mathcal{L}_{\text{Sobel}}(\hat{p}, y) = \frac{1}{B \cdot H \cdot W} \sum_{b,i,j} \Big| |\nabla \hat{p}|_{b,i,j} - |\nabla y|_{b,i,j} \Big|$$
- **Ý nghĩa**: tập trung phạt sai lệch độ dốc biên (vùng cổ áo, nách, tay áo) nơi BCE/Dice vùng chỉ chiếm tỉ trọng nhỏ điểm ảnh.

#### e) Hàm mất mát tổng hợp ([`training/losses.py`](../training/losses.py): `CombinedSegmentationLoss.forward`)
$$\mathcal{L}_{\text{total}} = w_{\text{bce}} \mathcal{L}_{\text{BCE}}(z, y) + w_{\text{dice}} \mathcal{L}_{\text{Dice}}(\hat{p}, y) + w_{\text{edge}} \mathcal{L}_{\text{Sobel}}(\hat{p}, y)$$
- **Cấu hình mặc định (Config B, thắng trên validation 3 miền)**: $w_{\text{bce}} = 0.5,\; w_{\text{dice}} = 0.5,\; w_{\text{edge}} = 0.0$.
- **Cấu hình thử nghiệm (Config C)**: $w_{\text{bce}} = 0.5,\; w_{\text{dice}} = 0.5,\; w_{\text{edge}} = 0.05$ (cải thiện biên trên nền studio sạch nhưng giảm nhẹ độ tổng quát trên nền gần màu/phức tạp nên không đặt mặc định).

---

## 4. Phân đoạn và hậu xử lý bằng Xử lý ảnh số

### 4.1 Kênh Alpha PNG & Khử viền bán trong suốt ([`processing/preprocessing.py`](../processing/preprocessing.py))

- **Đọc ảnh giữ alpha (`load_image_with_alpha`)**: hỗ trợ RGBA, LA, PA và cả **PNG dùng bảng màu (`mode="P"`)** có trường `transparency` trong metadata ảnh (`_pil_has_transparency`).
- **Phân loại ngữ nghĩa alpha (`analyze_alpha_channel`)**:
  - `all_transparent` ($\max \alpha = 0$ hoặc tỉ lệ điểm hiển thị $< 0.2\%$): ném `InputValidationError` báo rõ ảnh không có vùng áo hiển thị.
  - `all_opaque` ($\min \alpha \ge 250$): kênh alpha không mang thông tin tách nền; ở chế độ `auto`, tự động đi qua Mini U-Net ONNX.
  - `informative`: ưu tiên dùng trực tiếp alpha; tách riêng **mask nhị phân** $M = \mathbb{1}[\alpha/255 \ge \tau] \cdot 255$ (dùng cho Morphology, landmark, metric) và **alpha mềm** $\alpha_{\text{soft}} = \alpha / 255 \in [0, 1]$ (dùng cho ghép ảnh mượt).
- **Khử viền màu (`decontaminate_alpha_fringe`)**: với các pixel bán trong suốt $0.01 < \alpha_{\text{soft}} < 0.85$ (thường lẫn màu nền trắng/đen matte), hàm giãn dần màu RGB từ vùng lõi đục ($\alpha_{\text{soft}} \ge 0.85$) ra ngoài 3 pixel trước khi warp để tránh tạo viền sáng/tối giả sau nội suy song tuyến.

### 4.2 Các phương pháp phân đoạn cổ điển (Baseline / Fallback — [`processing/segmentation.py`](../processing/segmentation.py))

1. **Lọc Gaussian (`apply_gaussian_denoise`)**: tích chập nhân $G_\sigma(u, v) = \frac{1}{2\pi\sigma^2}\exp\left(-\frac{u^2+v^2}{2\sigma^2}\right)$ kích thước $5 \times 5$ để khử nhiễu cảm biến trước Otsu và HSV.
2. **Otsu trên khoảng cách màu CIELAB (`segment_otsu`)**: ước lượng màu nền trung vị $\mathbf{m}_{\text{bg}} \in \mathbb{R}^3$ từ dải viền 10 px quanh 4 cạnh ảnh trong không gian LAB, tính khoảng cách $d(i, j) = \|\text{LAB}(i, j) - \mathbf{m}_{\text{bg}}\|_2$, chuẩn hóa về $[0, 255]$ rồi tìm ngưỡng tối ưu $t^*$ cực đại hóa phương sai liên lớp Otsu:
   $$t^* = \arg\max_{t} \;\omega_0(t)\omega_1(t)\big(\mu_0(t) - \mu_1(t)\big)^2$$
   trong đó $\omega_0, \omega_1$ và $\mu_0, \mu_1$ là xác suất và kỳ vọng của hai lớp điểm ảnh dưới/trên ngưỡng $t$ tính từ **histogram** ảnh $d$.
3. **Phân đoạn HSV theo khoảng cách viền (`segment_hsv`)**: tính khoảng cách có trọng số theo vòng tròn sắc độ Hue ($\Delta H = \min(|H - H_{\text{bg}}|, 180 - |H - H_{\text{bg}}|)/90$), Saturation và Value so với trung vị viền, tự giảm trọng số Hue khi nền ít bão hòa (trắng/xám) và chọn ngưỡng thích nghi theo độ lệch chuẩn viền.
4. **GrabCut (`segment_grabcut`)**: mô hình hóa phân bố màu nền/áo bằng cặp hỗn hợp Gaussian (GMM) và cực tiểu hóa năng lượng Gibbs (hạng tử dữ liệu + hạng tử trơn biên) bằng thuật toán Min-Cut/Max-Flow trong 5 vòng lặp, khởi tạo bằng khung chữ nhật cách biên 4% ở độ phân giải làm việc $\le 384$ px.

### 4.3 Guided Filter bảo toàn biên ([`processing/guided_filter.py`](../processing/guided_filter.py))

**Vị trí trong pipeline**: áp dụng **trước bước Threshold và Morphology** trực tiếp trên bản đồ xác suất liên tục $p \in [0, 1]^{H_g \times W_g}$ (đã unletterbox về cùng hệ tọa độ với ảnh áo gốc $I \in [0, 1]^{H_g \times W_g \times 3}$).

Theo He, Sun & Tang (IEEE TPAMI 2013), trong mỗi cửa sổ vuông $\omega_k$ bán kính $r$ (kích thước $(2r+1)\times(2r+1)$) tâm $k$, đầu ra $q$ được giả định là biến đổi tuyến tính cục bộ của ảnh hướng dẫn màu $\mathbf{I}_i = (R_i, G_i, B_i)^T$:
$$q_i = \mathbf{a}_k^T \mathbf{I}_i + b_k, \qquad \forall i \in \omega_k$$
Cực tiểu hóa hàm mục tiêu điều chuẩn $E(\mathbf{a}_k, b_k) = \sum_{i \in \omega_k} \big((\mathbf{a}_k^T \mathbf{I}_i + b_k - p_i)^2 + \varepsilon \|\mathbf{a}_k\|_2^2\big)$ cho nghiệm đóng giải tích:
$$\mathbf{a}_k = (\Sigma_k + \varepsilon \mathbf{U}_3)^{-1}\left(\frac{1}{|\omega|}\sum_{i \in \omega_k} \mathbf{I}_i p_i - \boldsymbol{\mu}_k \bar{p}_k\right), \qquad b_k = \bar{p}_k - \mathbf{a}_k^T \boldsymbol{\mu}_k$$
trong đó $\boldsymbol{\mu}_k \in \mathbb{R}^3$ và $\Sigma_k \in \mathbb{R}^{3 \times 3}$ là trung bình và ma trận hiệp phương sai của $\mathbf{I}$ trong $\omega_k$, $\bar{p}_k$ là trung bình của $p$ trong $\omega_k$, và $\mathbf{U}_3$ là ma trận đơn vị $3 \times 3$. Sau đó lấy trung bình các hệ số trên mọi cửa sổ chứa điểm $i$:
$$q_i = \bar{\mathbf{a}}_i^T \mathbf{I}_i + \bar{b}_i$$

- **Ý nghĩa tham số**:
  - **Ảnh hướng dẫn $\mathbf{I}$**: ảnh áo RGB gốc có biên vật lý sắc nét ở độ phân giải đầy đủ $H_g \times W_g$, giúp căn chỉnh lại biên xác suất bị làm mềm do downsampling $256 \times 256$ của Mini U-Net.
  - **Bán kính $r$**: phạm vi lân cận để căn biên ($r$ lớn bám biên xa hơn nhưng dễ hút cấu trúc nền nếu nền quá rối).
  - **Hệ số điều chuẩn $\varepsilon$**: quyết định mức phân biệt vùng phẳng và cạnh mạnh ($\Sigma_k \ll \varepsilon \mathbf{U} \Rightarrow \mathbf{a}_k \approx \mathbf{0}$ làm mượt; $\Sigma_k \gg \varepsilon \mathbf{U} \Rightarrow$ giữ cạnh sắc).
- **Cài đặt thực tế**: `guided_filter_color` tính nghịch đảo ma trận đối xứng $3 \times 3$ bằng công thức phần bù đại số vector hóa kết hợp `cv2.boxFilter` (độ phức tạp $O(N)$ độc lập $r$, tốn `~18 ms` trên ảnh $384\times 512$ CPU).
- **Cấu hình chốt trên validation**: `Color Guided Filter`, $r = 8$, $\varepsilon = 10^{-3}$ (tăng **+7.86% Boundary IoU** trung bình 3 miền trên test và đặt làm **mặc định**).
- **Lưu ý rủi ro**: nếu bên trong áo có họa tiết sọc/logo tương phản cực mạnh ngay sát mép hoặc nền có đường thẳng cắt ngang biên áo, $\varepsilon$ quá nhỏ có thể truyền cạnh họa tiết vào bản đồ xác suất (đó là lý do cần kiểm nghiệm chọn $\varepsilon = 10^{-3}$ thay vì $10^{-5}$ trên tập validation).

### 4.4 Hình thái học toán học (Morphology — [`processing/morphology.py`](../processing/morphology.py))

Thứ tự thực thi trong `refine_garment_mask` với phần tử cấu trúc hình elip $B$:
1. **Thresholding** ($\tau = 0.55$): $A = \{x \mid p(x) \ge \tau\}$.
2. **Erosion** ($A \ominus B$) và **Dilation** ($A \oplus B$): cơ sở cho hai phép toán lọc nhiễu biên.
3. **Opening** ($A \circ B = (A \ominus B) \oplus B$, mặc định kernel $3 \times 3$): loại đốm nền rời kích thước nhỏ ngoài áo.
4. **Closing** ($A \bullet B = (A \oplus B) \ominus B$, mặc định kernel $5 \times 5$): nối liền vết khuyết nhỏ dọc biên áo.
5. **Connected Components (`filter_connected_components`)**: gán nhãn 8-láng giềng (`cv2.connectedComponentsWithStats`), mặc định chỉ giữ thành phần liên thông lớn nhất (thân áo) để loại hẳn các mảnh nền bị nhận nhầm.
6. **Bounded Hole Filling (`fill_mask_holes`)**: dùng flood-fill từ biên ngoài ảnh để tìm các lỗ khép kín bên trong áo, **chỉ lấp các lỗ có diện tích $\le 5\%$ diện tích ảnh** (`max_hole_area_ratio=0.05`).
7. **Outer-band Gaussian Feathering (`feather_mask_boundary`)**: tạo alpha mềm $\alpha_{\text{soft}} = \max(G_\sigma * M_{\text{bin}} \cdot M_{\text{bin}},\; M_{\text{core}})$ trong đó $M_{\text{core}} = M_{\text{bin}} \ominus B_{\text{core}}$ luôn khóa cứng tại $1.0$ để áo cũ không bao giờ bị lộ mờ bên dưới.

**Ví dụ tình huống hậu xử lý gây tác dụng ngược**:
- *Mất chi tiết mảnh*: nếu tăng `open_kernel_size` lên $7 \times 7$ hoặc $9 \times 9$, các dây áo hai dây (spaghetti strap), viền cổ mảnh hoặc mép tay áo hẹp có thể bị bào mòn đứt gãy (thực nghiệm validation cho thấy `k3_5` tốt hơn rõ rệt so với `k5_7` ở Boundary IoU: `0.7319` vs `0.7183` trên studio).
- *Lấp nhầm khoảng hở hợp lệ*: nếu dùng hole-filling không giới hạn diện tích trên áo tay dài có tay đặt chống nạnh tạo vòng khép kín giữa tay áo và thân áo (hoặc áo khoét lưng/ngực lớn), vùng nền nằm trong vòng khép kín sẽ bị lấp nhầm thành áo — giới hạn `max_hole_area_ratio=0.05` khắc phục trực tiếp lỗi này.

---

## 5. Biến đổi hình học, ánh sáng và ghép ảnh

### 5.1 Khớp 12 điểm đặc trưng ngữ nghĩa ([`processing/landmark_matching.py`](../processing/landmark_matching.py))

Thay vì lưới điểm ngẫu nhiên, `detect_garment_landmarks` trích xuất **12 điểm có ý nghĩa cấu trúc thực** từ contour mặt nạ áo: `collar_left`, `collar_center`, `collar_right`, `shoulder_left`, `shoulder_right`, `armpit_left`, `armpit_right`, `waist_left`, `waist_right`, `hem_left`, `hem_center`, `hem_right`. Hàm `match_garment_to_body` chiếu 12 điểm này sang hệ trục trực chuẩn $(\mathbf{u}_x, \mathbf{u}_y)$ của thân người (suy từ vai và hông của MediaPipe Pose), bù độ cao bề mặt vai lên trên khớp deltoid, đồng thời hỗ trợ **chỉnh sửa thủ công** (`ManualAdjustments`: dịch chuyển, tỉ lệ, ghi đè từng điểm) kèm kiểm tra chống suy biến/vượt biên.

### 5.2 Bốn phương pháp biến đổi hình học đồng bộ ([`processing/geometric_transform.py`](../processing/geometric_transform.py))

Gọi $\mathbf{s}_k = (u_k, v_k)^T$ là điểm nguồn trên áo và $\mathbf{t}_k = (x_k, y_k)^T$ là điểm đích trên ảnh người ($k = 1,\dots,12$).

1. **Affine (6 bậc tự do — `warp_affine`, tùy chọn)**:
   $$\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix} \begin{bmatrix} u \\ v \end{bmatrix} + \begin{bmatrix} t_x \\ t_y \end{bmatrix}$$
   Ước lượng bằng `cv2.estimateAffine2D(..., method=cv2.LMEDS)` trên 12 điểm (dự phòng 3 điểm vai–gấu). Bảo toàn tính song song nên không uốn được eo/vai không đối xứng.

2. **Homography / Perspective (8 bậc tự do — `warp_perspective`, tùy chọn)**:
   $$\begin{bmatrix} w x \\ w y \\ w \end{bmatrix} = \mathbf{H} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \qquad \mathbf{H} \in \mathbb{R}^{3 \times 3},\; h_{33} = 1$$
   Ước lượng bằng `cv2.findHomography(..., cv2.RANSAC)` (kiểm tra định thức $|\det(\mathbf{H})| \ge 10^{-7}$, suy biến thì tự lùi về Affine). Xử lý được góc nghiêng phẳng nhưng vẫn là biến đổi toàn cục.

3. **Piecewise Affine trên tam giác hóa Delaunay (`warp_piecewise_affine`, tùy chọn)**:
   Bổ sung 4 điểm khung ngoài chiếu affine (để không cắt cụt tay áo), dựng lưới tam giác `scipy.spatial.Delaunay` trên tập điểm đích $\{\mathbf{t}_k\}$, rồi với mỗi tam giác $\Delta_m$ giải riêng ma trận Affine $2\times 3$ (`cv2.getAffineTransform`) ánh xạ cục bộ vào từng tam giác. Cho phép uốn cục bộ nhưng đạo hàm bậc 1 không liên tục tại cạnh tam giác.

4. **Thin Plate Spline — TPS (`warp_tps`, mặc định)**:
   Tìm ánh xạ trơn phi tuyến cực tiểu hóa năng lượng uốn bản mỏng. Code cài đặt theo **ánh xạ ngược** $f: (x, y) \mapsto (u, v)$ trên tọa độ đích đã chuẩn hóa $\tilde{\mathbf{t}}_k = (\mathbf{t}_k - \boldsymbol{\mu}) / s$:
   $$f(\tilde{\mathbf{t}}) = \mathbf{a}_0 + \mathbf{a}_x \tilde{x} + \mathbf{a}_y \tilde{y} + \sum_{k=1}^{N} \mathbf{w}_k \, U(\|\tilde{\mathbf{t}} - \tilde{\mathbf{t}}_k\|_2), \qquad U(r) = r^2 \ln(r^2 + 10^{-12})$$
   Giải hệ tuyến tính $(N+3) \times (N+3)$ với điều chuẩn $\lambda = 0.015$:
   $$\begin{bmatrix} \mathbf{K} + \lambda \mathbf{I}_N & \mathbf{P} \\ \mathbf{P}^T & \mathbf{0}_{3 \times 3} \end{bmatrix} \begin{bmatrix} \mathbf{W} \\ \mathbf{A} \end{bmatrix} = \begin{bmatrix} \mathbf{S} \\ \mathbf{0}_{3 \times 2} \end{bmatrix}$$
   trong đó $K_{ij} = U(\|\tilde{\mathbf{t}}_i - \tilde{\mathbf{t}}_j\|_2)$, hàng thứ $i$ của $\mathbf{P}$ là $[1, \tilde{x}_i, \tilde{y}_i]$, và $\mathbf{S} \in \mathbb{R}^{N \times 2}$ chứa tọa độ nguồn trên áo. Để tối ưu tốc độ CPU (~35 ms), trường tọa độ ngược $(u(x,y), v(x,y))$ được tính trên lưới thưa `stride=4` rồi phóng song tuyến trước khi đưa vào `cv2.remap`.

### 5.3 Ánh xạ ngược và quy tắc Nội suy đồng bộ

- **Tại sao dùng ánh xạ ngược (Inverse Mapping)**: nếu chiếu xuôi từng pixel nguồn sang đích, các vùng bị kéo giãn sẽ để lại lỗ đen (holes) và răng cưa. Với ánh xạ ngược, **mỗi pixel đích** $(x, y)$ truy ngược về tọa độ thực $(u, v)$ trên ảnh áo nguồn và nội suy giá trị.
- **Đồng bộ 3 kênh dữ liệu**: cả 4 hàm warp áp dụng **cùng một ma trận / trường ánh xạ $(u, v)$** cho:
  - Ảnh RGB áo: `cv2.INTER_LINEAR` (mượt màu, giữ chi tiết).
  - Alpha mềm: `cv2.INTER_LINEAR` (giữ chuyển biên mịn).
  - Mask nhị phân: **bắt buộc `cv2.INTER_NEAREST`** để tuyệt đối giữ tập giá trị rời rạc $\{0, 255\}$, không phát sinh pixel xám trung gian.

### 5.4 Hiệu chỉnh ánh sáng CIELAB & Histogram Matching ([`processing/color_correction.py`](../processing/color_correction.py))

1. **Cân bằng độ sáng kênh $L^*$ trong CIELAB (`correct_lighting_lab`)**: lấy vùng vành đai xung quanh thân áo trên ảnh người làm ánh sáng môi trường tham chiếu ($\mu_{\text{ref}}, \sigma_{\text{ref}}$), so với vùng áo ($\mu_{\text{src}}, \sigma_{\text{src}}$). Với cường độ $\beta \in [0, 1]$ (mặc định `0.45`):
   $$\Delta \mu = \text{clip}(\mu_{\text{ref}} - \mu_{\text{src}}, -38, 38), \qquad \gamma = \text{clip}\left(\frac{\sigma_{\text{ref}}}{\sigma_{\text{src}} + 10^{-5}}, 0.80, 1.25\right)$$
   $$L' = \text{clip}\Big((L - \mu_{\text{src}})\big(1 + \beta(\gamma - 1)\big) + \mu_{\text{src}} + \beta \Delta \mu,\; 0,\; 255\Big)$$
   Kênh sắc độ $a^*, b^*$ chỉ cộng phần bù cân bằng trắng cực nhỏ ($0.12\beta$, chặn trong $[-5, +5]$) để **không bao giờ làm biến màu gốc của áo**.
2. **Histogram Matching có kiểm soát theo CDF (`_luminance_cdf_match`, `match_histogram_controlled`)**: tính hàm phân bố tích lũy chuẩn hóa $F_{\text{src}}(k)$ và $F_{\text{ref}}(k)$ trên kênh $L^*$ ($k \in \{0,\dots,255\}$), dựng bảng tra $\text{LUT}(k) = F_{\text{ref}}^{-1}(F_{\text{src}}(k))$ bằng nội suy `np.interp`, chặn biên dịch chuyển tối đa $\pm 35$ mức sáng và pha theo hệ số $\beta_{\text{hist}}$. Chế độ mặc định `lab_hybrid` chạy `correct_lighting_lab` rồi nối tiếp `match_histogram_controlled` với hệ số $0.35\beta$.

### 5.5 Mặt nạ che khuất, Feathering, Alpha Blending & Poisson Blending

1. **Mặt nạ che khuất ([`processing/occlusion.py`](../processing/occlusion.py): `build_occlusion_masks`)**: hợp nhất 3 thành phần mềm $m_{\text{occ}} \in [0, 1]$ gồm:
   - *Mặt*: hình elip theo mũi và khoảng cách hai tai.
   - *Tóc & Cổ*: vòm tóc trên đường cổ áo giao với dáng người MediaPipe + hình thang cổ nối cằm xuống đường cong cổ áo giao với mặt nạ da YCrCb+HSV.
   - *Cánh tay & Bàn tay*: hình viên nang nối khuỷu–cổ tay–bàn tay; bảo vệ vùng da tay, và bảo vệ toàn bộ cổ tay/bàn tay khi tay vắt vào vùng bên trong thân áo.
2. **Alpha hiệu dụng & Opaque-Core Feathering ([`processing/blending.py`](../processing/blending.py): `_refine_effective_alpha`)**:
   $$\alpha_{\text{core}} = \text{erode}(M_{\text{warp}}, B_k), \qquad \alpha_{\text{base}} = \max\!\big((G_\sigma * \alpha_{\text{warp}}) \cdot M_{\text{warp}},\; \alpha_{\text{core}}\big)$$
   $$\alpha_{\text{eff}} = \text{clip}\big(\alpha_{\text{base}} \cdot (1 - m_{\text{occ}}),\; 0,\; 1\big)$$
3. **Bóng đổ tiếp xúc nhẹ & Alpha Blending (`alpha_blend`, mặc định)**: dịch $\alpha_{\text{eff}}$ xuống 3 px, làm mờ Gaussian để tạo bóng tối nhẹ $14\%$ ngay dưới viền áo lên nền người $C_p^{\text{sh}}$, tăng nét nhẹ họa tiết áo bằng Unsharp Masking ($0.22$) cho ra $C_g^{\text{sharp}}$, rồi ghép tuyến tính từng kênh màu:
   $$C_{\text{out}}(x, y) = \alpha_{\text{eff}}(x, y)\, C_g^{\text{sharp}}(x, y) + \big(1 - \alpha_{\text{eff}}(x, y)\big)\, C_p^{\text{sh}}(x, y)$$
4. **Poisson Blending (`poisson_blend`, tùy chọn)**: giải phương trình Poisson miền gradient $\Delta f = \text{div}\,\mathbf{v}$ trên vùng áo $\Omega$ với điều kiện biên Dirichlet $f|_{\partial \Omega} = I_p|_{\partial \Omega}$ qua `cv2.seamlessClone` (`NORMAL_CLONE` hoặc `MIXED_CLONE`). Code có sẵn lề an toàn 2 px chống lỗi biên và pha 55% Poisson + 45% Alpha để hạn chế hiện tượng lệch màu nhuộm của áo khi nền thân người quá tối hoặc rực màu.

---

## 6. Đánh giá, ví dụ tính tay và giới hạn hệ thống

### 6.1 Các chỉ số định lượng ([`evaluation/metrics.py`](../evaluation/metrics.py))

Với mặt nạ chuẩn $G \in \{0, 1\}^{H \times W}$ và mặt nạ dự đoán $P \in \{0, 1\}^{H \times W}$, đặt:
- $\text{TP} = |P \cap G|$, $\text{FP} = |P \setminus G|$, $\text{FN} = |G \setminus P|$.

$$\text{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}, \qquad \text{Dice} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}$$
$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

**Boundary IoU** (`compute_boundary_iou`, theo Cheng et al., CVPR 2021):
- Độ rộng dải biên: $d = \max\!\left(2,\; \text{round}\!\left(0.02\sqrt{H^2 + W^2}\right)\right)$. Trên ảnh VITON-HD gốc $384 \times 512$, đường chéo $\sqrt{384^2 + 512^2} = 640 \Rightarrow d = \text{round}(12.8) = \mathbf{13\text{ px}}$.
- Dải biên nội của ground-truth và dự đoán (có đệm 1 px giá trị 0 quanh ảnh trước khi erode bằng elip $(2d+1)\times(2d+1)$ để cạnh áo chạm mép ảnh vẫn được tính là biên):
  $$G_d = G \setminus \text{erode}(G, B_{2d+1}), \qquad P_d = P \setminus \text{erode}(P, B_{2d+1})$$
  $$\text{Boundary IoU} = \frac{|G_d \cap P_d|}{|G_d \cup P_d|}$$
- **Quy ước mask rỗng**: cả $G$ và $P$ rỗng $\Rightarrow 1.0$; chỉ một trong hai rỗng $\Rightarrow 0.0$; vùng áo mỏng hơn $d$ (bị erode về rỗng) $\Rightarrow$ lấy toàn bộ vùng áo đó làm dải biên.

**Vì sao IoU vùng và Boundary IoU phản ánh các loại lỗi khác nhau?**  
Trên một chiếc áo lớn chiếm 80.000 pixel, lỗi lệch biên 3–5 pixel ở cổ áo, nách hoặc viền tay chỉ làm sai khoảng 2.000 pixel ($\text{IoU}$ vẫn đạt $\approx 0.975$ trông rất cao), nhưng trong dải biên $G_d \cup P_d$ khoảng 15.000 pixel thì lỗi này làm **Boundary IoU tụt mạnh xuống ~0.75** — phản ánh trực tiếp cảm nhận thị giác khi ghép áo lên người (viền cổ lẹm hoặc còn viền nền). Thực nghiệm của repo chứng minh rõ điều này: khi bật Guided Filter (Config D), IoU vùng trên studio chỉ tăng `+0.74%` (`0.9457 → 0.9531`) nhưng **Boundary IoU tăng vọt `+4.60%` (`0.7325 → 0.7785`)** và trên nền gần màu tăng tới **`+9.50%` (`0.5456 → 0.6406`)**!

---

### 6.2 Ví dụ tính tay 1: Tính IoU, Dice, Precision, Recall trên mask $4 \times 4$

Xét mặt nạ chuẩn $G$ và mặt nạ dự đoán $P$ kích thước $4 \times 4$:

$$G = \begin{bmatrix} 0 & 1 & 1 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}, \qquad P = \begin{bmatrix} 0 & 1 & 1 & 1 \\ 0 & 1 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}$$

1. **Đếm từng loại điểm ảnh**:
   - Tổng pixel dương của $G$: $|G| = 6$; tổng pixel dương của $P$: $|P| = 6$.
   - $\text{TP}$ (cả hai bằng 1 tại $(0,1),(0,2),(1,1),(1,2),(2,1)$): $\mathbf{5}$.
   - $\text{FP}$ ($P=1, G=0$ tại $(0,3)$): $\mathbf{1}$.
   - $\text{FN}$ ($P=0, G=1$ tại $(2,2)$): $\mathbf{1}$.
2. **Tính các chỉ số**:
   - $\text{Precision} = \frac{5}{5 + 1} = \frac{5}{6} \approx \mathbf{0.8333}$
   - $\text{Recall} = \frac{5}{5 + 1} = \frac{5}{6} \approx \mathbf{0.8333}$
   - $\text{IoU} = \frac{5}{5 + 1 + 1} = \frac{5}{7} \approx \mathbf{0.7143}$
   - $\text{Dice} = \frac{2 \times 5}{2 \times 5 + 1 + 1} = \frac{10}{12} \approx \mathbf{0.8333}$

---

### 6.3 Ví dụ tính tay 2: Tính 1 pixel Alpha Blending có mặt nạ che khuất

Giả sử tại một điểm ảnh gần vùng cổ tay $(x, y)$:
- Màu ảnh người gốc (sau bóng nhẹ): $C_p = (210,\; 170,\; 140)$ (màu da).
- Màu áo đã warp & cân bằng sáng: $C_g = (40,\; 90,\; 200)$ (màu xanh dương).
- Alpha áo sau feathering biên: $\alpha_{\text{base}} = 0.80$.
- Mặt nạ che khuất cánh tay tại biên cổ tay: $m_{\text{occ}} = 0.25$.

1. **Tính alpha hiệu dụng**:
   $$\alpha_{\text{eff}} = \alpha_{\text{base}} \cdot (1 - m_{\text{occ}}) = 0.80 \times (1 - 0.25) = \mathbf{0.60}$$
2. **Tính giá trị từng kênh màu đầu ra** ($C_{\text{out}} = 0.60\,C_g + 0.40\,C_p$):
   - Kênh $R$: $0.60 \times 40 + 0.40 \times 210 = 24 + 84 = \mathbf{108}$
   - Kênh $G$: $0.60 \times 90 + 0.40 \times 170 = 54 + 68 = \mathbf{122}$
   - Kênh $B$: $0.60 \times 200 + 0.40 \times 140 = 120 + 56 = \mathbf{176}$
3. **Kết quả pixel**: $C_{\text{out}}(x, y) = (108,\; 122,\; 176)$.  
   *(Nếu điểm ảnh nằm trong lõi áo không bị che, $\alpha_{\text{base}}=1.0, m_{\text{occ}}=0.0 \Rightarrow \alpha_{\text{eff}}=1.0 \Rightarrow C_{\text{out}} = C_g = (40, 90, 200)$, hoàn toàn không để áo cũ lộ mờ bên dưới.)*

---

### 6.4 Giới hạn cố hữu của phương pháp 2D

1. **Tư thế xoay nghiêng mạnh (yaw $> 45^\circ$)**: áo 2D phẳng không có thông tin mặt bên/lưng 3D nên biến dạng TPS sẽ nén ngang không tự nhiên và mất độ sâu vai.
2. **Tay khoanh hoặc che ngang ngực phức tạp**: mặt nạ che khuất dựa trên khớp MediaPipe + màu da YCrCb hoạt động tốt với da trần hoặc tay vắt rõ khớp, nhưng có thể bỏ sót khi cánh tay mặc áo dài tay tối màu che chéo hoàn toàn thân áo.
3. **Sai lệch landmark tự động**: áo form quá rộng (oversized), áo lệch vai hoặc ảnh người cắt sát cổ có thể làm 12 điểm tự động lệch vài pixel — hệ thống bù đắp bằng tính năng **chỉnh điểm thủ công** trên giao diện Gradio ([`ui/interface.py`](../ui/interface.py)).
4. **Áo mới không phủ hết áo cũ**: ví dụ thử áo ngắn tay/cổ rộng lên người đang mặc áo dài tay/cổ cao; do không có mô hình sinh ảnh inpainting, phần tay áo hoặc cổ áo cũ nằm ngoài phạm vi mask áo mới vẫn còn nhìn thấy thay vì được tái tạo thành da tay/cổ.

---

## 7. Bảng tổng hợp trạng thái các phương pháp trong repo

| Nhóm chức năng | Phương pháp | Trạng thái | File / Hàm triển khai |
|---|---|---|---|
| **Phân đoạn áo** | Auto (`PNG Alpha` → `Mini U-Net ONNX FP32`, Config B) | **Mặc định** | [`processing/segmentation.py`](../processing/segmentation.py): `GarmentSegmenter.segment` |
| **Phân đoạn áo** | Mini U-Net ONNX INT8, PyTorch CPU | **Tùy chọn** | [`processing/segmentation.py`](../processing/segmentation.py): `MiniUNetONNXSegmenter`, `MiniUNetTorchSegmenter` |
| **Phân đoạn áo** | Otsu (LAB), HSV border-distance, GrabCut, Alpha | **Tùy chọn / Dự phòng** | [`processing/segmentation.py`](../processing/segmentation.py): `segment_otsu`, `segment_hsv`, `segment_grabcut`, `segment_alpha_channel` |
| **Hàm mất mát train** | `0.5 BCEWithLogits + 0.5 SoftDice` (Config B) | **Mặc định** | [`training/losses.py`](../training/losses.py): `CombinedSegmentationLoss` |
| **Hàm mất mát train** | `+ 0.05 SobelEdgeLoss` (Config C) | **Thử nghiệm / Tùy chọn** | [`training/losses.py`](../training/losses.py): `SobelEdgeLoss` |
| **Hậu xử lý xác suất** | Color Guided Filter ($r=8, \varepsilon=10^{-3}$, trước Threshold) | **Mặc định** *(chốt qua thực nghiệm D)* | [`processing/guided_filter.py`](../processing/guided_filter.py): `guided_filter_color` |
| **Hậu xử lý xác suất** | Grayscale Guided Filter ($r=6, \varepsilon=10^{-3}$) | **Tùy chọn** | [`processing/guided_filter.py`](../processing/guided_filter.py): `guided_filter_gray` |
| **Hình thái học** | Threshold `0.55` → Open `3` → Close `5` → Largest CC → Bounded Hole-Fill `5%` → Feather `1.8` | **Mặc định** | [`processing/morphology.py`](../processing/morphology.py): `refine_garment_mask` |
| **Biến dạng hình học** | Thin Plate Spline (TPS, 22–26 điểm theo loại đồ, inverse remap + kiểm tra Jacobian) | **Mặc định** | [`processing/geometric_transform.py`](../processing/geometric_transform.py): `warp_tps` |
| **Biến dạng hình học** | Contour Mesh (topology cố định theo biên áo, kiểm soát cục bộ) | **Tùy chọn** | [`processing/geometric_transform.py`](../processing/geometric_transform.py): `warp_mesh`, `validate_warp_mesh` |
| **Biến dạng hình học** | Piecewise Affine (Delaunay), Perspective, Affine | **Tùy chọn** | [`processing/geometric_transform.py`](../processing/geometric_transform.py): `warp_piecewise_affine`, `warp_perspective`, `warp_affine` |
| **Phân đoạn người** | FASHN Human Parser ONNX (`model_quantized.onnx`, 18 lớp, LRU cache) + dự phòng CPU | **Tự động (tùy chọn)** | [`processing/human_parsing.py`](../processing/human_parsing.py): `HumanParser.parse` |
| **Che khuất** | Semantic Occlusion (Mặt/Tóc/Cổ trần/Bàn tay/Tay vắt trước ngực — loại trừ áo cũ) | **Mặc định** | [`processing/occlusion.py`](../processing/occlusion.py): `build_occlusion_masks` |
| **Khôi phục áo cũ lộ** | Context-Aware OpenCV Telea + Collar-Skin + Pose-Guided Arm DIP | **Mặc định** | [`processing/restore.py`](../processing/restore.py): `OldGarmentRestorer.restore` |
| **Khôi phục áo cũ lộ** | LaMa FP32 ONNX (`lama_fp32.onnx`, 512×512 context crop) | **Tùy chọn** | [`processing/restore.py`](../processing/restore.py): `OldGarmentRestorer._run_lama_onnx` |
| **Chỉnh điểm tương tác** | Dual-SVG Drag-and-Drop Gradio 6 + đồng bộ 2 chiều $T_{\text{global}}$ / $\Delta_{\text{local}}$ | **Mặc định (UI)** | [`ui/interactive_canvas.py`](../ui/interactive_canvas.py), [`ui/landmark_state.py`](../ui/landmark_state.py) |
| **Hiệu chỉnh ánh sáng** | `lab_hybrid` (CIELAB $L^*$ + Controlled CDF Histogram lấy chuẩn vòng biên ngoài) | **Mặc định** | [`processing/color_correction.py`](../processing/color_correction.py): `correct_garment_color` |
| **Hiệu chỉnh ánh sáng** | `lab`, `histogram`, `none` | **Tùy chọn** | [`processing/color_correction.py`](../processing/color_correction.py) |
| **Phối trộn ảnh** | Opaque-Core Feathered Alpha Blending + Contact Shadow + khóa cứng ngoài ROI | **Mặc định** | [`processing/blending.py`](../processing/blending.py): `alpha_blend` |
| **Phối trộn ảnh** | Poisson Blending (`poisson_normal`, `poisson_mixed`) | **Tùy chọn** | [`processing/blending.py`](../processing/blending.py): `poisson_blend` |

---

## 8. Phân đoạn người đa lớp và sửa lỗi che khuất (Nâng cấp V3)

### 8.1 Phân đoạn người đa lớp (Multi-class Human Parsing)

Triển khai thống nhất tại [`processing/human_parsing.py`](../processing/human_parsing.py) (`HumanParser`, `_FashnOnnxRunner`, `_SchpOnnxRunner`).

Cho ảnh người đầu vào $I_p \in \{0,\dots,255\}^{H_p \times W_p \times 3}$ (RGB), backend FASHN Human Parser ONNX (SegFormer-B4, $K = 18$ lớp chuẩn thời trang: `background`, `face`, `hair`, `top`, `dress`, `skirt`, `pants`, `belt`, `bag`, `hat`, `scarf`, `glasses`, `arms`, `hands`, `legs`, `feet`, `torso`, `jewelry`) thực hiện:

1. **Chuẩn hóa đầu vào** về $(H_{\text{in}}, W_{\text{in}}) = (576, 384)$ bằng nội suy LANCZOS:
   $$\tilde{X}_{c, u, v} = \frac{I_p^{\text{resize}}(u, v, c)/255 - \mu_c}{\sigma_c}, \qquad \boldsymbol{\mu} = (0.485, 0.456, 0.406),\; \boldsymbol{\sigma} = (0.229, 0.224, 0.225)$$
2. **Nội suy logits và gán nhãn rời rạc**: mạng xuất tensor logits $Z \in \mathbb{R}^{K \times 144 \times 96}$. Mỗi kênh $Z_k$ được phóng song tuyến lên $(576, 384)$ thành $\hat{Z}_k$, sau đó lấy nhãn:
   $$L_{\text{net}}(u, v) = \arg\max_{k \in \{0,\dots,K-1\}} \hat{Z}_k(u, v) \in \{0, \dots, 17\}$$
3. **Chiếu về hệ tọa độ gốc bằng Nearest-Neighbor**:
   $$L_p(y, x) = \text{Resize}_{\text{NN}}\big(L_{\text{net}}, (W_p, H_p)\big)$$
   *Ý nghĩa ký hiệu*: $L_p(y, x)$ là mã lớp nguyên tại pixel $(y, x)$; phép `cv2.INTER_NEAREST` đảm bảo tuyệt đối không sinh nhãn trung gian sai ngữ nghĩa giữa các lớp liền kề.
4. **Mặt nạ lớp nhị phân & vùng trang phục cũ cần thay** (`HumanParsingResult.get_old_garment_mask`):
   $$M_k(y, x) = \mathbb{1}[L_p(y, x) = k] \cdot 255$$
   - Với `short_sleeve` / `long_sleeve`: $M_{\text{old}} = M_{\text{top}} \cup M_{\text{dress}}$.
   - Với `dress`: $M_{\text{old}} = M_{\text{top}} \cup M_{\text{dress}} \cup \big((M_{\text{pants}} \cup M_{\text{skirt}} \cup M_{\text{belt}}) \cap R_{y < y_{\text{hem}}}\big)$ (phần quần sau váy bị váy che trực tiếp; không xóa nhầm ống quần bên dưới gấu váy ngắn).
5. **Bộ nhớ đệm theo nội dung ảnh (`HumanParser._result_cache`)**: lưu cache LRU theo khóa `(SHA1(I_p), shape, backend)` để khi kéo thả điểm ở giao diện UI không chạy lại parser.

### 8.2 Sửa lỗi che khuất vùng cổ, tóc và tay

Triển khai tại [`processing/occlusion.py`](../processing/occlusion.py) (`build_occlusion_masks`, `_build_from_human_parsing`, `_build_heuristic_fallback`).

- **Nguyên nhân lỗi ở baseline (Stage 0)**: ở phiên bản cũ, vòm tóc và hình thang cổ lấy giao với toàn bộ silhouette người (`person_fg`), dẫn đến bảo vệ nhầm 414 px cổ áo hồng cũ ngay bên trong mặt nạ áo mới (và 191 px tay áo), đục khuyết `effective_alpha`.
- **Công thức mặt nạ bảo vệ V3**:
  $$M_{\text{face}} = \big(M_{\text{face\_cls}} \cup M_{\text{glasses}} \cup M_{\text{hat}} \cup M_{\text{jewelry}}\big) \setminus M_{\text{old}}$$
  $$M_{\text{hair\_neck}} = \big(M_{\text{hair}} \cup (M_{\text{torso\_skin}} \cap R_{\text{neck\_band}})\big) \setminus M_{\text{old}}$$
  $$M_{\text{arm\_hand}} = \big(M_{\text{hands}} \cup (M_{\text{arms}} \cap R_{\text{torso\_interior}}) \cup M_{\text{lower\_forearm\_if\_short}}\big) \setminus M_{\text{old}}$$
  $$m_{\text{occ}} = G_{\sigma} * \mathbb{1}\big[M_{\text{face}} \cup M_{\text{hair\_neck}} \cup M_{\text{arm\_hand}}\big], \qquad \sigma \le 1.5\text{ px}$$
  *Ý nghĩa*: thành phần $\setminus M_{\text{old}}$ đảm bảo pixel áo cũ **không bao giờ** bị đưa vào lớp bảo vệ; tóc dài rủ qua ngực ($M_{\text{hair}}$) và tay khoanh/đan trước thân ($M_{\text{hands}} \cup (M_{\text{arms}} \cap R_{\text{torso\_interior}})$) được giữ sắc nét trên áo mới; cánh tay xuôi dọc thân khi mặc áo dài tay được phép để tay áo mới che tự nhiên trong khi bàn tay vẫn giữ nguyên.

---

## 9. Hệ tọa độ điểm đặc trưng, ánh xạ ngược, kéo thả đồng bộ và Contour Mesh Warp

### 9.1 Bộ điểm ngữ nghĩa theo loại trang phục và hai Preset minh bạch

Triển khai tại [`processing/landmark_matching.py`](../processing/landmark_matching.py) (`SCHEMAS`, `detect_garment_landmarks_v2`, `match_garment_to_body`):

- **Schema điểm có ID ổn định, vùng cơ thể, cặp trái/phải và tương thích ngược 12 điểm cũ**:
  - `short_sleeve` (**22 điểm**): 5 điểm đường cổ (`collar_left_peak`, `collar_left`, `collar_center`, `collar_right`, `collar_right_peak`), 2 đầu vai, 4 góc cửa tay (`cuff_outer_*`, `cuff_inner_*`), 2 nách thực, 4 sườn thân (`side_upper_*`, `waist_*`) và 5 điểm gấu (`hem_left`, `hem_mid_left`, `hem_center`, `hem_mid_right`, `hem_right`).
  - `long_sleeve` (**26 điểm**): bổ sung 4 điểm khuỷu tay (`elbow_outer_*`, `elbow_inner_*`) và ánh xạ cửa tay xuống cổ tay theo trục `shoulder → elbow → wrist`.
  - `dress` (**26 điểm**): bổ sung 4 điểm hông và giữa thân váy (`hip_*`, `skirt_mid_*`); khi gấu váy dự kiến vượt đáy ảnh ($y_{\text{hem}} > H_p - 4$), cờ `hem_clipped = True` phát cảnh báo rõ phần bị cắt thay vì kéo gấu váy về gấu áo phông cũ.
- **Quy ước trái/phải thống nhất theo hệ tọa độ ảnh**: `*_left` luôn ứng với $x$ nhỏ hơn bên trái ảnh, `*_right` ứng với $x$ lớn hơn bên phải ảnh (`PoseResult.get_image_ordered_torso`), tránh lật ngang trên ảnh lật hoặc xoay nhẹ.
- **Hai Preset rõ ràng**:
  1. `match_old_garment` (*Khớp dáng áo cũ*): trích contour trực tiếp từ $M_{\text{old}}$ của human parsing và ổn định hóa bằng pose (`_compute_match_old_garment_body_points`).
  2. `follow_product` (*Theo phom sản phẩm*): giữ tỉ lệ dài/rộng, chiều dài tay và độ xòe gấu của sản phẩm trên hệ trục trực chuẩn cơ thể $(\mathbf{u}_x, \mathbf{u}_y)$ từ MediaPipe Pose (`_compute_follow_product_body_points`).

### 9.2 Hệ tọa độ chuẩn hóa, chuyển đổi Letterbox và tách $T_{\text{global}}$ / $\Delta_{\text{local}}$

Triển khai tại [`ui/landmark_state.py`](../ui/landmark_state.py) (`compute_letterbox_rect`, `client_to_image_norm`, `LandmarkEditorState`) và [`processing/landmark_matching.py`](../processing/landmark_matching.py) (`apply_global_transform_point`, `invert_global_transform_point`).

1. **Chuyển đổi tọa độ khung hiển thị có Letterbox, Zoom $z$ và Pan $(p_x, p_y)$**:
   Cho ảnh kích thước $(W, H)$ nằm trong khung chứa $(C_w, C_h)$:
   $$s_{\text{base}} = \min\!\left(\frac{C_w}{W},\; \frac{C_h}{H}\right), \qquad r_w = W s_{\text{base}} z,\quad r_h = H s_{\text{base}} z$$
   $$r_x = \frac{C_w - r_w}{2} + p_x, \qquad r_y = \frac{C_h - r_h}{2} + p_y$$
   Tọa độ chuẩn hóa $(u, v) \in [0, 1]^2$ và tọa độ pixel gốc $(x, y)$ từ con trỏ $(x_c, y_c)$:
   $$u = \frac{x_c - r_x}{r_w}, \qquad v = \frac{y_c - r_y}{r_h}, \qquad (x, y) = (u W,\; v H)$$
   Các điểm nằm trong vùng đệm letterbox ($u \notin [0,1]$ hoặc $v \notin [0,1]$) bị loại khi chọn hoặc kẹp biên khi kéo. Trên trình duyệt ([`ui/interactive_canvas.py`](../ui/interactive_canvas.py)), SVG dùng ma trận biến đổi gốc `svg.getScreenCTM().inverse()` cho phép quy đổi chính xác qua cả resize, cuộn trang và thu phóng trình duyệt.

2. **Mô hình trạng thái tách biến đổi toàn lưới khỏi chỉnh từng điểm**:
   Gọi $\mathbf{p}_k^{\text{auto}} = (x_k^0, y_k^0)$ là điểm tự động, $\Delta_k^{\text{local}} = (\delta_{x,k}, \delta_{y,k})$ là độ dời cục bộ của điểm $k$, $\mathbf{c} = (c_x, c_y)$ là tâm lưới, và các tham số toàn cục $\theta = (d_x, d_y, s_x, s_y, h_{\text{sh}}, h_{\text{hem}})$ với phần bù vùng $b_k(\theta) \in \{h_{\text{sh}}, h_{\text{hem}}, 0.55 h_{\text{hem}}, 0\}$:
   $$\mathbf{p}_k^{\text{display}} = T_{\text{global}}\big(\mathbf{p}_k^{\text{auto}} + \Delta_k^{\text{local}}\big) = \begin{bmatrix} c_x + s_x\,(x_k^0 + \delta_{x,k} - c_x) + d_x \\ c_y + s_y\,(y_k^0 + \delta_{y,k} - c_y) + d_y + b_k(\theta) \end{bmatrix}$$
   Khi người dùng kéo điểm $k$ tới vị trí hiển thị mới $\mathbf{p}_k^{\text{new}} = (x_k', y_k')$, độ dời cục bộ được cập nhật qua **ánh xạ ngược giải tích** $T_{\text{global}}^{-1}$ mà **không làm thay đổi bất kỳ slider toàn cục nào**:
   $$\Delta_k^{\text{local}} = T_{\text{global}}^{-1}(\mathbf{p}_k^{\text{new}}) - \mathbf{p}_k^{\text{auto}} = \begin{bmatrix} c_x + \dfrac{x_k' - d_x - c_x}{s_x} - x_k^0 \\[8pt] c_y + \dfrac{y_k' - d_y - b_k(\theta) - c_y}{s_y} - y_k^0 \end{bmatrix}$$
   Ngược lại, khi chỉnh $d_x$ thêm $+20\text{ px}$, mọi điểm (kể cả điểm vai đã kéo tay trước đó) đồng loạt dịch thêm đúng $+20\text{ px}$.

### 9.3 Contour-Constrained Mesh Warp và kiểm định hợp lệ lưới

Triển khai tại [`processing/geometric_transform.py`](../processing/geometric_transform.py) (`build_anatomical_mesh`, `warp_mesh`, `validate_warp_mesh`, `warp_tps`):

- **Lưới tam giác topology cố định theo contour (`build_anatomical_mesh`, `warp_mesh`)**: dựng tập tam giác cố định $\mathcal{T} = \{(i, j, k)\}$ có cạnh trùng khớp đường viền cổ, vai, cửa tay, nách, sườn, eo/hông và gấu áo, bổ sung các đỉnh trục giữa nội suy tuyến tính. Với mỗi tam giác $\Delta_m \in \mathcal{T}$, tính ma trận affine ngược $\mathbf{M}_m^{-1}: \mathbf{t} \mapsto \mathbf{s}$ ghi vào bản đồ tọa độ duy nhất $(\text{map}_x, \text{map}_y)$ rồi gọi một lượt `cv2.remap` đồng bộ (`INTER_LINEAR` cho RGB/alpha, `INTER_NEAREST` cho mask nhị phân). Nhờ đó, chỉnh cửa tay trái chỉ tác động tới 2 tam giác tay trái (`0 px` sang nửa phải), chỉnh gấu không làm lệch cổ (`0 px` trên nách).
- **Kiểm tra suy biến và lật lưới (`validate_warp_mesh`)**:
  - Diện tích có dấu của tam giác nguồn và đích:
    $$A_{\text{signed}}(\mathbf{p}_0, \mathbf{p}_1, \mathbf{p}_2) = (x_1 - x_0)(y_2 - y_0) - (y_1 - y_0)(x_2 - x_0)$$
    Tam giác bị **đảo hướng (flip)** khi $A_{\text{signed}}^{\text{src}} \cdot A_{\text{signed}}^{\text{dst}} < 0$; **suy biến** khi $|A_{\text{signed}}^{\text{dst}}| < 2.0$.
  - Kiểm tra **tự cắt cạnh biên** bằng phép thử giao hai đoạn thẳng định hướng (`_segments_intersect`), **điểm trùng** ($\|\mathbf{t}_i - \mathbf{t}_j\|_2 < 2\text{ px}$), và **tỉ lệ kéo giãn cục bộ chuẩn hóa** $\max \frac{\|\mathbf{t}_u - \mathbf{t}_v\|_2}{\|\mathbf{s}_u - \mathbf{s}_v\|_2 \cdot s_{\text{global}}} \le 6.5$.
  - Trên **TPS (`warp_tps`)**, kiểm tra thêm định thức Jacobian trên lưới đánh giá:
    $$\det J(x, y) = \frac{\partial u}{\partial x}\frac{\partial v}{\partial y} - \frac{\partial u}{\partial y}\frac{\partial v}{\partial x} \le 0$$
    để đo tỉ lệ gập trường biến dạng (`tps_fold_ratio`). Khi lưới không hợp lệ, UI giữ preview hợp lệ gần nhất và tô đỏ đúng các điểm gây lỗi (`bad_point_names`).

---

## 10. Phân rã 4 vùng và khôi phục trang phục cũ còn lộ

Triển khai tại [`processing/restore.py`](../processing/restore.py) (`compute_restore_regions`, `OldGarmentRestorer`) và [`processing/pipeline.py`](../processing/pipeline.py).

1. **Bốn vùng tường minh và tách biệt lỗi che khuất**:
   - $M_{\text{old\_to\_replace}}$: vùng trang phục cũ cần thay (theo `garment_type` từ human parsing).
   - $M_{\text{new\_coverage}} = \mathbb{1}[M_{\text{warp}} > 127 \;\land\; \alpha_{\text{no\_occ}} \ge 0.85]$: vùng phủ tin cậy của áo mới.
   - $M_{\text{protect}}$: vùng danh tính & tiền cảnh cần bảo vệ (`face`, `hair`, `hands`, `crossing_arms`, phụ kiện).
   - **Vùng phục hồi**:
     $$M_{\text{restore}} = \text{Dilate}_3\!\big(M_{\text{old\_to\_replace}} \;\land\; \neg M_{\text{new\_coverage}} \;\land\; \neg M_{\text{protect}}\big) \;\land\; M_{\text{ROI}}$$
     trong đó $M_{\text{ROI}} = \text{Dilate}_5(M_{\text{old\_to\_replace}}) \;\land\; \neg M_{\text{protect}}$ giới hạn chặt phạm vi sửa.
   - **Đo riêng lỗi lộ qua che khuất** (tránh dùng inpainting che lỗi thứ tự ghép lớp):
     $$M_{\text{occlusion\_leaked}} = M_{\text{old\_to\_replace}} \;\land\; M_{\text{new\_coverage}} \;\land\; \mathbb{1}[m_{\text{occ}} > 0.2]$$

2. **Loại trừ nguồn màu áo cũ & hai cơ chế phục hồi**:
   - Khi chạy inpainting trên vùng crop chứa ngữ cảnh xung quanh $M_{\text{restore}}$, mặt nạ lỗ hổng loại bỏ toàn bộ $\text{Dilate}(M_{\text{old\_to\_replace}}) \setminus M_{\text{protect\_crisp}}$ (`_build_inpaint_hole_mask`) để thuật toán không lấy mẫu màu áo cũ (hồng/đen) tô ngược vào khe cổ hay mép tay áo.
   - **OpenCV Context-Aware Telea + Collar-Skin + Pose-Guided Arm DIP (mặc định, ~170–240 ms CPU)**: phục hồi nhanh khe hở cổ/vai/sườn, cân chỉnh sắc độ da cổ từ $M_{\text{torso\_skin}}$ (`_refine_collar_skin_in_restore`), và với ca áo dài tay → áo ngắn tay nơi da cánh tay vốn bị che kín, ước lượng hình trụ da tay dọc đoạn `shoulder → elbow → wrist` theo phân bố màu da CIELAB thực của người (`_synthesize_arm_skin_in_restore`, ghi rõ là vùng da ước lượng).
   - **LaMa FP32 ONNX (tùy chọn, Apache-2.0)**: chạy trên crop ngữ cảnh $512 \times 512$ rồi ghép chặt trong $M_{\text{restore}}$.
   - **Thứ tự ghép và bảo toàn tuyệt đối ngoài ROI**: ghép áo đã warp & hài hòa sáng lên ảnh nền đã phục hồi $I_p^{\text{restored}}$ bằng $\alpha_{\text{eff}} = \alpha_{\text{base}}(1 - m_{\text{occ}})$, sau đó khóa cứng toàn bộ pixel ngoài $M_{\text{edit\_ROI}}$ về đúng $I_p$ gốc ($\text{MAE}_{\text{outside\_ROI}} = 0.0000$).

---

## 11. Các chỉ số đầu ra thử đồ cuối, tham khảo FitDiT và giới hạn từng backend

### 11.1 Các chỉ số định lượng đầu ra cuối ([`evaluation/stage6_ablation.py`](../evaluation/stage6_ablation.py))

1. **Tỉ lệ trang phục cũ còn lộ**:
   $$R_{\text{exposed}} = \frac{|M_{\text{old\_to\_replace}} \cap \{\alpha_{\text{eff}} < 0.5\}|}{|M_{\text{old\_to\_replace}}|}$$
2. **Sai lệch vị trí cổ / vai / gấu** theo tập điểm tham chiếu $\mathbf{r}_k$ từ contour áo cũ:
   $$E_{\text{lm}}(G) = \frac{1}{|G|} \sum_{k \in G} \|\mathbf{t}_k - \mathbf{r}_k\|_2$$
3. **Độ lệch màu vải trong lõi áo** ($\Delta E_{76}$ trong không gian CIELAB giữa áo sau warp gốc và ảnh kết quả) và **SSIM vùng họa tiết/logo** trong lõi $\alpha_{\text{eff}} \ge 0.95$.
4. **Mức rò rỉ trên vùng bảo vệ** ($\bar{\alpha}_{\text{face}}, \bar{\alpha}_{\text{hair}}, \bar{\alpha}_{\text{hands}}$, lý tưởng $= 0$) và **sai lệch ngoài ROI**:
   $$\text{MAE}_{\text{outside}} = \frac{1}{|\Omega_{\text{out}}|} \sum_{(y,x) \in \Omega_{\text{out}}} \frac{1}{3}\|I_{\text{out}}(y,x) - I_p(y,x)\|_1$$

### 11.2 Tách bạch phần tham khảo FitDiT, phần tự triển khai và giới hạn từng backend

| Thành phần | Nguồn / Giấy phép | Vai trò trong repo | Giới hạn đã xác minh |
|---|---|---|---|
| **FitDiT** (`BoyuanJiang/FitDiT`) | Tham khảo thiết kế (**CC BY-NC-SA 4.0**, phi thương mại) | Tham khảo phân nhánh áo trên / thân dưới / váy liền (`src/utils_mask.py`) và kiến trúc tách human parsing khỏi warp | **Không nhập** mã nguồn, CLIP hay SD3 MMDiT vào app mặc định; Frequency Distance Loss chỉ phù hợp mô hình sinh ảnh, không gắn vào Mini U-Net |
| **Mini U-Net B + Guided Filter + Morphology + Landmarks + TPS/Mesh + OpenCV DIP** | Tự triển khai trong repo | Pipeline chính chạy thuần **Windows CPU** (`~494 ms` không parser, `0` PyTorch) | Giới hạn hình học 2D không tự sinh nếp nhăn 3D mới; da tay bị che hoàn toàn ở ca dài tay → ngắn tay chỉ là ước lượng hình học |
| **MediaPipe Pose** (`0.10.21`) | Apache-2.0 | Khung xương 33 điểm + độ sâu $z$ (`~38 ms` CPU, 12/12 mẫu đạt) | Suy giảm khi tư thế xoay nghiêng quá mạnh ($>45^\circ$) hoặc bị cắt khung dưới gối |
| **FASHN Human Parser ONNX** (`fashn-ai/fashn-human-parser` → `faisal-shohag/fashn-human-parser-onnx`) | **NVIDIA SegFormer Source Code License** (nghiên cứu / phi thương mại) | Tùy chọn tự nhận (`63.7 MB`, 18 lớp, `~1.0 s` lần đầu, `0 ms` khi cache) | Tốn thêm `~1.0 s` lần chạy đầu tiên mỗi ảnh người và `~1 GB` RAM đỉnh khi nạp ONNX |
| **LaMa FP32 ONNX** (`Carve/LaMa-ONNX`) | **Apache-2.0** | Tùy chọn khôi phục vùng hở lớn (`198.4 MB`, `~2.6–6.1 s` CPU) | Chậm hơn OpenCV DIP `13–35×` trên CPU và có thể xóa mất cánh tay nếu không kết hợp ước lượng da tay theo pose |
| **CatVTON / FASHN VTON v1.5 (Bước E sinh ảnh)** | CatVTON: **CC BY-NC-SA 4.0**; FASHN VTON v1.5: **Apache-2.0** | Đối chứng sinh ảnh tùy chọn ngoài luồng mặc định | Đòi hỏi môi trường PyTorch CUDA + Diffusers riêng và tải checkpoint nhiều GB (~4–8 GB); không bám chính xác từng node kéo tay |
