"""Body-region checks for selecting a person image for virtual try-on."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from processing.pose_detection import PoseResult

_UPPER_BODY = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
_LOWER_BODY = ("left_hip", "right_hip", "left_knee", "right_knee")
_REQUIRED_LANDMARKS: Dict[str, Tuple[str, ...]] = {
    "sleeveless": _UPPER_BODY,
    "short_sleeve": _UPPER_BODY,
    "long_sleeve": (*_UPPER_BODY, "left_elbow", "right_elbow", "left_wrist", "right_wrist"),
    "dress": _UPPER_BODY,
    "short_dress": (*_UPPER_BODY, "left_knee", "right_knee"),
    "long_dress": (
        *_UPPER_BODY,
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
        "left_foot",
        "right_foot",
    ),
    "pants": (*_LOWER_BODY, "left_ankle", "right_ankle", "left_foot", "right_foot"),
    "shorts": _LOWER_BODY,
    # Skirt samples include floor-length styles, so the complete leg and feet
    # must be visible when the selected category does not encode skirt length.
    "skirt": (*_LOWER_BODY, "left_ankle", "right_ankle", "left_foot", "right_foot"),
}


def validate_person_coverage(pose: PoseResult, garment_type: str) -> Optional[str]:
    """Return a user-facing reason when the person photo lacks required body regions."""
    if not pose.detected:
        return "Không nhận diện được dáng người trong ảnh; hãy tải ảnh người rõ toàn vùng cần thử."

    height, width = pose.image_shape
    missing = []
    for name in _REQUIRED_LANDMARKS.get(garment_type, _UPPER_BODY):
        point = pose.landmarks.get(name)
        confidence = pose.visibility.get(name, 0.0)
        if (
            point is None
            or confidence < 0.25
            or not (0.0 <= point[0] < width and 0.0 <= point[1] < height)
            or (
                point is not None
                and ("ankle" in name or "foot" in name)
                and (point[1] >= height * 0.985 or point[0] <= width * 0.01 or point[0] >= width * 0.99)
            )
        ):
            missing.append(name)

    if not missing:
        return None

    region = (
        "bàn chân/cổ chân"
        if any("foot" in name or "ankle" in name for name in missing)
        else "đầu gối/hông"
        if any("knee" in name or "hip" in name for name in missing)
        else "vai/tay"
    )
    return (
        f"Ảnh người không thấy đủ vùng {region} cho loại trang phục đã chọn "
        f"(thiếu: {', '.join(missing)}). Hãy dùng ảnh không bị cắt vùng cơ thể này."
    )
