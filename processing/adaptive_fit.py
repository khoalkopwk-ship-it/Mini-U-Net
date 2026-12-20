from dataclasses import replace

import cv2
import numpy as np


def refine_auto_fit(garment_dict, base, bbox, pose, parsing):
    from processing.landmark_matching import (
        MatchedLandmarks,
        get_landmark_order,
        get_contour_order,
        _compute_match_old_garment_body_points,
    )
    from processing.geometric_transform import validate_warp_mesh

    if not pose.detected or parsing is None or not parsing.available:
        return base, "Adaptive Fit: khong du thong tin."

    old = parsing.get_mask("top")
    h, w = old.shape

    if np.count_nonzero(old) < 200:
        return base, "Adaptive Fit: khong tim thay ao cu."

    # Kiem tra truong hop ao cu dai tay
    for side in ("left", "right"):
        e = side + "_elbow"
        r = side + "_wrist"

        if min(pose.visibility.get(e, 0),
               pose.visibility.get(r, 0)) < 0.5:
            continue

        p0 = np.array(pose.landmarks[e])
        p1 = np.array(pose.landmarks[r])

        samples = np.linspace(0.35, 0.90, 8)

        p = np.rint(
            p0 + samples[:, None] * (p1 - p0)
        ).astype(int)

        p[:, 0] = np.clip(p[:, 0], 0, w - 1)
        p[:, 1] = np.clip(p[:, 1], 0, h - 1)

        if np.mean(old[p[:, 1], p[:, 0]] > 127) >= 0.75:
            return base, "Adaptive Fit: ao cu co the dai tay."

    # 1. Xac dinh phuong cua vai
    torso = pose.get_image_ordered_torso()

    left = np.array(torso["shoulder_left"])
    right = np.array(torso["shoulder_right"])

    d = right - left

    if np.linalg.norm(d) < 12:
        return base, "Adaptive Fit: vai khong ro."

    angle = float(
        np.degrees(np.arctan2(d[1], d[0]))
    )

    if abs(angle) > 35:
        return base, "Adaptive Fit: tu the nghieng qua lon."

    # 2. Xoay mask theo phuong vai
    center = tuple(map(float, (left + right) / 2))

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    corners = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ])

    q = corners @ M[:, :2].T + M[:, 2]

    low = np.floor(q.min(axis=0))
    high = np.ceil(q.max(axis=0))

    M[:, 2] -= low

    rw, rh = (high - low + 1).astype(int)

    def transform(p, A):
        return tuple(
            A[:, :2] @ np.asarray(p) + A[:, 2]
        )

    def rotate_mask(mask):
        return cv2.warpAffine(
            mask, M, (int(rw), int(rh)),
            flags=cv2.INTER_NEAREST
        )

    rotated_pose = replace(
        pose,
        landmarks={
            k: transform(v, M)
            for k, v in pose.landmarks.items()
        },
        image_shape=(int(rh), int(rw)),
        person_mask=None
    )

    rotated_parsing = replace(
        parsing,
        label_map=rotate_mask(parsing.label_map),
        class_masks={
            k: rotate_mask(v)
            for k, v in parsing.class_masks.items()
            if k in ("top", "dress")
        },
        orig_shape=(int(rh), int(rw))
    )

    # 3. Tim lai cac diem tren mask da xoay
    aligned, _, _ = _compute_match_old_garment_body_points(
        garment_dict,
        rotated_pose,
        rotated_parsing,
        "short_sleeve"
    )

    inv = cv2.invertAffineTransform(M)

    rotated = {
        k: transform(v, inv)
        for k, v in aligned.items()
    }

    order = get_landmark_order("short_sleeve")
    perimeter = get_contour_order("short_sleeve")

    src = np.asarray(
        [garment_dict[n] for n in order],
        np.float32
    )

    old_bool = old > 127

    # 4. Danh gia do khop va bien dang luoi
    def assess(points):
        dst = np.asarray(
            [points[k] for k in order],
            np.float32
        )

        if not np.all(np.isfinite(dst)):
            return -np.inf, 0.0

        model = MatchedLandmarks(
            names=order,
            garment_points=src,
            body_points=dst,
            garment_dict=garment_dict,
            body_dict=points,
            garment_bbox=bbox,
            garment_type="short_sleeve",
            fit_preset="match_old_garment"
        )

        v = validate_warp_mesh(model)

        if not v.is_valid:
            return -np.inf, 0.0

        area = np.zeros((h, w), np.uint8)

        poly = np.rint(
            [points[k] for k in perimeter]
        ).astype(np.int32)

        cv2.fillPoly(area, [poly], 1)

        pred = area > 0

        intersection = np.count_nonzero(pred & old_bool)
        union = np.count_nonzero(pred | old_bool)

        iou = intersection / max(1, union)

        penalty = 0.01 * max(0, v.max_stretch - 1)

        return iou - penalty, iou

    # 5. Trich xuat duong bien ao cu
    contours, _ = cv2.findContours(
        old.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return base, "Adaptive Fit: khong co bien ao."

    edge = max(
        contours, key=cv2.contourArea
    ).reshape(-1, 2).astype(np.float32)

    max_move = np.clip(
        np.linalg.norm(d) * 0.10, 4, 16
    )

    # 6. Tu dong keo cac diem ve bien gan nhat
    def snap(points, strength):
        out = {}

        for k, v in points.items():
            p = np.asarray(v)

            ds = np.sum((edge - p) ** 2, axis=1)

            j = np.argmin(ds)

            if ds[j] <= max_move ** 2:
                out[k] = tuple(
                    p + strength * (edge[j] - p)
                )
            else:
                out[k] = v

        return out

    # 7. Tao nhieu phuong an can chinh
    mixed = {
        k: tuple(
            0.5 * np.asarray(base[k])
            + 0.5 * np.asarray(rotated[k])
        )
        for k in order
    }

    candidates = [base, rotated, mixed]

    candidates += [
        snap(p, s)
        for p in candidates[:]
        for s in (0.4, 0.7)
    ]

    # 8. Lua chon phuong an tot nhat
    best = base
    best_score, base_iou = assess(base)
    best_iou = base_iou

    for p in candidates[1:]:
        score, iou = assess(p)

        if score > best_score:
            best = p
            best_score = score
            best_iou = iou

    if not np.isfinite(best_score):
        return base, "Adaptive Fit: khong tim duoc luoi hop le."

    return best, (
        f"Adaptive Fit: IoU polygon "
        f"{base_iou:.3f} -> {best_iou:.3f}"
    )