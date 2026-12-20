import cv2
import numpy as np


def refine_garment_coverage(
    warped_rgb,
    warped_mask,
    warped_alpha,
    old_mask,
    protect_mask=None,
    max_gap=8
):
    """Close only small old-clothing seams adjacent to opaque new fabric.

    The original person image remains the restoration/compositing base, so
    this function only extends the warped garment by nearest valid garment
    color. Invalid inputs fail closed and are returned unchanged.
    """
    if (
        warped_rgb.ndim != 3
        or warped_rgb.shape[2] != 3
        or warped_mask.ndim != 2
        or warped_alpha.ndim != 2
        or old_mask.ndim != 2
        or warped_rgb.shape[:2] != warped_mask.shape
        or warped_mask.shape != warped_alpha.shape
        or warped_mask.shape != old_mask.shape
    ):
        return warped_rgb, warped_mask, warped_alpha, 0
    if protect_mask is not None and protect_mask.shape != warped_mask.shape:
        return warped_rgb, warped_mask, warped_alpha, 0
    if not np.isfinite(warped_alpha).all() or max_gap <= 0:
        return warped_rgb, warped_mask, warped_alpha, 0

    # Vùng áo mới có alpha đủ lớn
    core = (
        (warped_mask > 127)
        & (warped_alpha >= 0.85)
    )

    if not np.any(core):
        return (
            warped_rgb, warped_mask, warped_alpha, 0
        )

    # Khoảng cách tới pixel áo gần nhất
    inverse = (~core).astype(np.uint8)

    distance, labels = cv2.distanceTransformWithLabels(
        inverse,
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL
    )

    # Chỉ xử lý dải áo cũ bị lộ sát mép
    fill = (
        (old_mask > 127)
        & (~core)
        & (distance <= max_gap)
    )

    # Không ghi đè vùng cần bảo vệ
    if protect_mask is not None:
        fill &= ~(protect_mask > 0.25)

    # Bảng màu của các pixel áo hợp lệ
    colors = np.zeros((int(labels.max()) + 1, 3), dtype=np.float32)
    # DIST_LABEL_PIXEL assigns one label per zero pixel. Use float arithmetic
    # while copying, then clip back to the source image's dtype range.
    colors[labels[core]] = warped_rgb[core].astype(np.float32)

    rgb = warped_rgb.copy()
    mask = warped_mask.copy()
    alpha = warped_alpha.copy()

    # Mở rộng kết cấu áo vào khe hở nhỏ
    sampled = colors[labels[fill]]
    if np.issubdtype(rgb.dtype, np.integer):
        sampled = np.clip(sampled, 0, np.iinfo(rgb.dtype).max).astype(rgb.dtype)
    else:
        sampled = sampled.astype(rgb.dtype)
    rgb[fill] = sampled
    mask[fill] = 255
    alpha[fill] = 1.0

    return rgb, mask, alpha, int(fill.sum())
