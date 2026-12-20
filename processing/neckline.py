"""Conservative front-neck opening refinement for opaque product photos.

This is intentionally a confidence-gated heuristic. It only removes a
connected, color-distinct interior region near the top-center of a garment;
ambiguous collars retain the original segmentation mask.
"""

from __future__ import annotations

import cv2
import numpy as np

from processing.landmark_matching import detect_garment_landmarks_v2


def refine_front_neckline(rgb: np.ndarray, mask: np.ndarray, alpha: np.ndarray):
    """Remove a confidently detected inner neck opening from mask and alpha.

    Color distance is measured in CIELAB against a robust sample from the
    upper chest. Unlike a brightness-only rule, this supports dark garments
    and openings that are brighter or more chromatic than the fabric.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.ndim != 2 or alpha.ndim != 2:
        return mask, alpha, 0
    if rgb.shape[:2] != mask.shape or alpha.shape[:2] != mask.shape:
        return mask, alpha, 0

    points, bbox = detect_garment_landmarks_v2(mask, "short_sleeve")
    x0, y0, bw, bh = bbox
    h, w = mask.shape
    if bw < 32 or bh < 32:
        return mask, alpha, 0

    left, right = points["collar_left_peak"], points["collar_right_peak"]
    x1 = max(0, int(round(left[0])))
    x2 = min(w, int(round(right[0])) + 1)
    y1 = max(0, int(y0))
    y2 = min(h, int(round(y0 + bh * 0.18)))
    if x2 - x1 < 15 or y2 - y1 < 8:
        return mask, alpha, 0

    # Compare against a chest patch that is well inside the garment.
    cx1, cx2 = int(x0 + bw * 0.35), int(x0 + bw * 0.65)
    cy1, cy2 = int(y0 + bh * 0.22), int(y0 + bh * 0.40)
    chest_rgb = rgb[max(0, cy1):min(h, cy2), max(0, cx1):min(w, cx2)]
    if chest_rgb.size < 150:
        return mask, alpha, 0

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    chest_lab = lab[max(0, cy1):min(h, cy2), max(0, cx1):min(w, cx2)]
    reference = np.median(chest_lab.reshape(-1, 3), axis=0)
    roi_lab = lab[y1:y2, x1:x2]
    distance = np.linalg.norm(roi_lab - reference, axis=2)

    # Candidate pixels must differ materially from the fabric and belong to
    # the garment's interior. Connected components discard isolated print.
    roi_mask = mask[y1:y2, x1:x2] > 127
    candidate = ((distance >= 22.0) & roi_mask).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate, connectivity=8
    )
    if n <= 1:
        return mask, alpha, 0

    roi_w, roi_h = x2 - x1, y2 - y1
    min_area = max(12, int(roi_w * roi_h * 0.004))
    choices = []
    for label in range(1, n):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > mask.size * 0.02:
            continue
        component = labels == label
        cols = np.flatnonzero(component.any(axis=0))
        if cols.size < roi_w * 0.28:
            continue
        # A plausible inner opening approaches the neckline top and forms a
        # broad concave boundary; small patches lower in the chest are prints.
        rows = np.flatnonzero(component.any(axis=1))
        if rows.size == 0 or rows[0] > max(2, int(roi_h * 0.18)):
            continue
        choices.append((area, component, cols))
    if not choices:
        return mask, alpha, 0

    _, opening, cols = max(choices, key=lambda item: item[0])
    valid = opening.sum(axis=0) >= max(2, int(roi_h * 0.06))
    if valid.sum() < roi_w * 0.28:
        return mask, alpha, 0

    boundary = np.where(opening, np.arange(roi_h)[:, None], -1).max(axis=0)
    columns = np.arange(roi_w)
    curve = np.interp(columns, columns[valid], boundary[valid])
    curve = np.convolve(np.pad(curve, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")

    new_mask, new_alpha = mask.copy(), alpha.copy()
    for col in range(int(cols[0]), int(cols[-1]) + 1):
        # Keep the cut local to the detected opening and retain a 1 px edge
        # margin to avoid shaving collar trim due to interpolation noise.
        end_y = int(np.clip(round(curve[col]) + 1, 0, roi_h))
        new_mask[y1:y1 + end_y, x1 + col] = 0
        new_alpha[y1:y1 + end_y, x1 + col] = 0.0

    removed = int(np.count_nonzero((mask > 127) & (new_mask <= 127)))
    # Fail closed if an unusual crop would remove a significant fraction.
    if removed == 0 or removed > np.count_nonzero(mask) * 0.02:
        return mask, alpha, 0
    return new_mask, new_alpha, removed
