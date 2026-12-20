"""Lightweight human pose estimation using pretrained MediaPipe Pose.

Replaces FitDiT's heavy dual-ONNX DWPose (YOLOX-L + DW-LL-UCOCO-384) with
MediaPipe Pose BlazePose running directly on Windows CPU.

Extracts key upper-body landmarks:
- Shoulders (left/right)
- Elbows (left/right)
- Wrists (left/right)
- Hips (left/right)
- Face / Head reference points (nose, ears, mouth) for occlusion protection
- Optional MediaPipe person segmentation mask
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class PoseResult:
    """Detected human pose landmarks in pixel coordinates (x, y) plus confidences."""

    landmarks: Dict[str, Tuple[float, float]]
    visibility: Dict[str, float]
    image_shape: Tuple[int, int]  # (H, W)
    person_mask: Optional[np.ndarray] = None  # float32 [0, 1] from MediaPipe if enabled
    detected: bool = True
    elapsed_ms: float = 0.0
    note: str = ""
    depths: Dict[str, float] = field(default_factory=dict)  # Relative z (smaller = closer to camera)
    backend: str = "mediapipe"

    def get(self, name: str) -> Optional[Tuple[float, float]]:
        return self.landmarks.get(name)

    def get_image_ordered_torso(self) -> Dict[str, Tuple[float, float]]:
        """Return torso joints ordered by image-X (left side of image vs right side).

        When a person faces the camera, anatomical RIGHT shoulder is on the
        LEFT side of the image (smaller x). Ordering by image-X ensures garment
        warping never accidentally flips left-to-right regardless of pose.
        """
        ls = self.landmarks["left_shoulder"]
        rs = self.landmarks["right_shoulder"]
        lh = self.landmarks["left_hip"]
        rh = self.landmarks["right_hip"]
        le = self.landmarks["left_elbow"]
        re = self.landmarks["right_elbow"]
        lw = self.landmarks["left_wrist"]
        rw = self.landmarks["right_wrist"]
        lk = self.landmarks.get("left_knee")
        rk = self.landmarks.get("right_knee")
        la = self.landmarks.get("left_ankle")
        ra = self.landmarks.get("right_ankle")

        if rs[0] <= ls[0]:
            img_left_shoulder, img_right_shoulder = rs, ls
            img_left_hip, img_right_hip = rh, lh
            img_left_elbow, img_right_elbow = re, le
            img_left_wrist, img_right_wrist = rw, lw
            img_left_knee, img_right_knee = rk, lk
            img_left_ankle, img_right_ankle = ra, la
        else:
            img_left_shoulder, img_right_shoulder = ls, rs
            img_left_hip, img_right_hip = lh, rh
            img_left_elbow, img_right_elbow = le, re
            img_left_wrist, img_right_wrist = lw, rw
            img_left_knee, img_right_knee = lk, rk
            img_left_ankle, img_right_ankle = la, ra

        out = {
            "shoulder_left": img_left_shoulder,
            "shoulder_right": img_right_shoulder,
            "hip_left": img_left_hip,
            "hip_right": img_right_hip,
            "elbow_left": img_left_elbow,
            "elbow_right": img_right_elbow,
            "wrist_left": img_left_wrist,
            "wrist_right": img_right_wrist,
        }
        if img_left_knee is not None and img_right_knee is not None:
            out["knee_left"] = img_left_knee
            out["knee_right"] = img_right_knee
        if img_left_ankle is not None and img_right_ankle is not None:
            out["ankle_left"] = img_left_ankle
            out["ankle_right"] = img_right_ankle
        return out


# MediaPipe BlazePose 33-landmark indices
_MP_INDICES: Dict[str, int] = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_foot": 31,
    "right_foot": 32,
}


class PoseDetector:
    """Pretrained MediaPipe Pose wrapper with graceful geometric fallback."""

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.4,
        enable_segmentation: bool = True,
    ) -> None:
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.enable_segmentation = enable_segmentation
        self._pose = None

    def _ensure_initialized(self) -> None:
        if self._pose is not None:
            return
        import mediapipe as mp

        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=self.model_complexity,
            enable_segmentation=self.enable_segmentation,
            min_detection_confidence=self.min_detection_confidence,
        )

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None

    @staticmethod
    def _fallback_pose(h: int, w: int, elapsed_ms: float, reason: str) -> PoseResult:
        """Canonical portrait proportion fallback if MediaPipe detects no person."""
        landmarks = {
            "nose": (w * 0.50, h * 0.16),
            "left_eye": (w * 0.53, h * 0.14),
            "right_eye": (w * 0.47, h * 0.14),
            "left_ear": (w * 0.58, h * 0.16),
            "right_ear": (w * 0.42, h * 0.16),
            "mouth_left": (w * 0.53, h * 0.20),
            "mouth_right": (w * 0.47, h * 0.20),
            "right_shoulder": (w * 0.30, h * 0.28),
            "left_shoulder": (w * 0.70, h * 0.28),
            "right_elbow": (w * 0.24, h * 0.48),
            "left_elbow": (w * 0.76, h * 0.48),
            "right_wrist": (w * 0.26, h * 0.65),
            "left_wrist": (w * 0.74, h * 0.65),
            "right_pinky": (w * 0.25, h * 0.69),
            "left_pinky": (w * 0.75, h * 0.69),
            "right_index": (w * 0.27, h * 0.69),
            "left_index": (w * 0.73, h * 0.69),
            "right_hip": (w * 0.36, h * 0.68),
            "left_hip": (w * 0.64, h * 0.68),
            "right_knee": (w * 0.37, h * 0.88),
            "left_knee": (w * 0.63, h * 0.88),
            "right_ankle": (w * 0.38, h * 0.98),
            "left_ankle": (w * 0.62, h * 0.98),
        }
        vis = {k: 0.0 for k in landmarks}
        return PoseResult(
            landmarks=landmarks,
            visibility=vis,
            image_shape=(h, w),
            person_mask=None,
            detected=False,
            elapsed_ms=elapsed_ms,
            note=f"Fallback canonical pose used ({reason}).",
        )

    def detect(self, person_rgb: np.ndarray) -> PoseResult:
        """Run MediaPipe Pose on an RGB uint8 image."""
        t0 = time.perf_counter()
        h, w = person_rgb.shape[:2]
        try:
            self._ensure_initialized()
            results = self._pose.process(person_rgb)
        except Exception as exc:
            return self._fallback_pose(h, w, (time.perf_counter() - t0) * 1000.0, str(exc))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if results.pose_landmarks is None:
            return self._fallback_pose(h, w, elapsed_ms, "No pose landmarks detected")

        lm_list = results.pose_landmarks.landmark
        landmarks: Dict[str, Tuple[float, float]] = {}
        visibility: Dict[str, float] = {}
        depths: Dict[str, float] = {}
        for name, idx in _MP_INDICES.items():
            lm = lm_list[idx]
            x = float(np.clip(lm.x * w, 0.0, w - 1.0))
            y = float(np.clip(lm.y * h, 0.0, h - 1.0))
            landmarks[name] = (x, y)
            visibility[name] = float(lm.visibility)
            depths[name] = float(lm.z)

        # Estimate hips if upper-body portrait crops out hips (low visibility)
        ls = np.array(landmarks["left_shoulder"])
        rs = np.array(landmarks["right_shoulder"])
        shoulder_width = float(np.linalg.norm(ls - rs))
        if (
            visibility["left_hip"] < 0.25
            or visibility["right_hip"] < 0.25
            or abs(landmarks["left_hip"][1] - ls[1]) < shoulder_width * 0.6
        ):
            est_torso_h = max(shoulder_width * 1.45, h * 0.35)
            mid_s = 0.5 * (ls + rs)
            hip_y = min(h - 1.0, mid_s[1] + est_torso_h)
            hip_half_w = shoulder_width * 0.42
            landmarks["right_hip"] = (
                float(np.clip(mid_s[0] - hip_half_w, 0.0, w - 1.0)),
                float(hip_y),
            )
            landmarks["left_hip"] = (
                float(np.clip(mid_s[0] + hip_half_w, 0.0, w - 1.0)),
                float(hip_y),
            )

        person_mask = None
        if results.segmentation_mask is not None:
            person_mask = np.clip(
                results.segmentation_mask.astype(np.float32), 0.0, 1.0
            )

        return PoseResult(
            landmarks=landmarks,
            visibility=visibility,
            image_shape=(h, w),
            person_mask=person_mask,
            detected=True,
            elapsed_ms=elapsed_ms,
            note="MediaPipe Pose detected successfully.",
            depths=depths,
            backend="mediapipe",
        )


def draw_pose_landmarks(
    image_rgb: np.ndarray,
    pose: PoseResult,
) -> np.ndarray:
    """Draw skeleton connections and labeled upper-body joints on a copy of the image."""
    vis = image_rgb.copy()
    skeleton = [
        ("right_shoulder", "left_shoulder"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_hip"),
        ("left_shoulder", "left_hip"),
        ("right_hip", "left_hip"),
    ]
    for a, b in skeleton:
        if a in pose.landmarks and b in pose.landmarks:
            pa = (int(round(pose.landmarks[a][0])), int(round(pose.landmarks[a][1])))
            pb = (int(round(pose.landmarks[b][0])), int(round(pose.landmarks[b][1])))
            cv2.line(vis, pa, pb, (0, 220, 120), 2, cv2.LINE_AA)

    for name in (
        "nose",
        "right_shoulder",
        "left_shoulder",
        "right_elbow",
        "left_elbow",
        "right_wrist",
        "left_wrist",
        "right_hip",
        "left_hip",
    ):
        if name in pose.landmarks:
            pt = (int(round(pose.landmarks[name][0])), int(round(pose.landmarks[name][1])))
            color = (255, 80, 80) if "shoulder" in name or "hip" in name else (255, 200, 0)
            cv2.circle(vis, pt, 5, color, -1, cv2.LINE_AA)
            cv2.circle(vis, pt, 6, (255, 255, 255), 1, cv2.LINE_AA)

    return vis
