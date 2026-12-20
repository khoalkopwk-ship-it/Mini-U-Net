"""Unified Human Parsing adapter for Lightweight Virtual Try-On V3.

Provides a clean, backend-agnostic semantic human parsing interface with:
- Primary optional backend: FASHN Human Parser (SegFormer-B4, 18 fashion classes)
  running via ONNX Runtime (zero PyTorch required at inference time).
  Checkpoint provenance: `faisal-shohag/fashn-human-parser-onnx` exported from
  `fashn-ai/fashn-human-parser` (NVIDIA SegFormer Source Code License — research /
  non-commercial; verified RGB input 384x576 LANCZOS, ImageNet mean/std, 18 labels).
- Extensible optional backends: SCHP ATR (18 classes) / SCHP LIP (20 classes)
  ONNX checkpoints if provided locally in `checkpoints/human_parsing/`.
- Graceful CPU fallback (`none`) when optional checkpoints are absent so
  `python main.py` always runs out of the box.
- Content-hash LRU caching per `(person_image, backend)` so interactive UI
  landmark dragging never re-runs human parsing.
- Strict nearest-neighbor (`cv2.INTER_NEAREST`) projection of discrete label
  maps back to the original person image coordinates.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config import CHECKPOINT_DIR

HUMAN_PARSING_DIR: Path = CHECKPOINT_DIR / "human_parsing"

# Verified FASHN Human Parser 18-class label table (from config.json)
FASHN_ID2LABEL: Dict[int, str] = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "skirt",
    6: "pants",
    7: "belt",
    8: "bag",
    9: "hat",
    10: "scarf",
    11: "glasses",
    12: "arms",
    13: "hands",
    14: "legs",
    15: "feet",
    16: "torso",
    17: "jewelry",
}

CANONICAL_CLASSES: Tuple[str, ...] = tuple(FASHN_ID2LABEL[i] for i in range(18))

# Standard SCHP ATR (18-class) -> Canonical class mapping (for optional comparison)
SCHP_ATR_TO_CANONICAL: Dict[int, str] = {
    0: "background",
    1: "hat",
    2: "hair",
    3: "glasses",
    4: "top",
    5: "skirt",
    6: "pants",
    7: "dress",
    8: "belt",
    9: "feet",
    10: "feet",
    11: "face",
    12: "legs",
    13: "legs",
    14: "arms",
    15: "arms",
    16: "bag",
    17: "scarf",
}

# Standard SCHP LIP (20-class) -> Canonical class mapping (for optional comparison)
SCHP_LIP_TO_CANONICAL: Dict[int, str] = {
    0: "background",
    1: "hat",
    2: "hair",
    3: "hands",  # glove
    4: "glasses",
    5: "top",    # upper-clothes
    6: "dress",
    7: "top",    # coat
    8: "feet",   # socks
    9: "pants",
    10: "dress", # jumpsuits
    11: "scarf",
    12: "skirt",
    13: "face",
    14: "arms",  # left-arm
    15: "arms",  # right-arm
    16: "legs",  # left-leg
    17: "legs",  # right-leg
    18: "feet",  # left-shoe
    19: "feet",  # right-shoe
}

# Deterministic visualization palette (RGB) for 18 canonical classes
CANONICAL_PALETTE: np.ndarray = np.array(
    [
        [20, 20, 25],     # 0 background
        [255, 190, 150],  # 1 face
        [120, 60, 200],   # 2 hair
        [230, 60, 80],    # 3 top
        [255, 120, 40],   # 4 dress
        [240, 200, 40],   # 5 skirt
        [50, 130, 230],   # 6 pants
        [150, 110, 60],   # 7 belt
        [190, 80, 180],   # 8 bag
        [200, 170, 50],   # 9 hat
        [90, 200, 170],   # 10 scarf
        [70, 220, 240],   # 11 glasses
        [60, 200, 100],   # 12 arms
        [30, 240, 200],   # 13 hands
        [120, 180, 80],   # 14 legs
        [100, 100, 140],  # 15 feet
        [245, 210, 175],  # 16 torso (bare neck/chest/midriff skin)
        [255, 240, 110],  # 17 jewelry
    ],
    dtype=np.uint8,
)


@dataclass
class HumanParsingResult:
    """Unified output returned by any human parsing backend."""

    label_map: np.ndarray  # uint8 (H, W) in canonical IDs 0..17, original image coords
    class_masks: Dict[str, np.ndarray]  # name -> uint8 {0, 255} (H, W)
    orig_shape: Tuple[int, int]  # (H, W)
    backend_used: str  # fashn_onnx | schp_atr_onnx | schp_lip_onnx | none
    available: bool
    elapsed_ms: float = 0.0
    from_cache: bool = False
    error: Optional[str] = None
    note: str = ""
    checkpoint_path: Optional[str] = None

    def get_mask(self, *names: str) -> np.ndarray:
        """Return union uint8 {0, 255} mask of one or more canonical classes."""
        h, w = self.orig_shape
        out = np.zeros((h, w), dtype=np.uint8)
        for n in names:
            m = self.class_masks.get(n)
            if m is not None:
                out = cv2.bitwise_or(out, m)
        return out

    def get_old_garment_mask(self, garment_type: str = "short_sleeve") -> np.ndarray:
        """Return old clothing region to replace for a given target garment type.

        - `short_sleeve` / `long_sleeve`: `top` (+ `dress` upper if wearing a dress,
          optional `scarf` excluded unless overlapping top).
        - `dress`: `top` | `dress` | `skirt` | `pants` | `belt` (full body garment
          replacement — pants/skirt behind the new dress are covered or restored).
        """
        gt = garment_type.lower().strip()
        if gt in ("dress", "short_dress", "long_dress"):
            return self.get_mask("top", "dress", "skirt", "pants", "belt")
        if gt in ("pants", "shorts", "skirt"):
            return self.get_mask("pants", "skirt", "belt")
        # For upper-body tops, replace top (and dress if person is wearing one)
        return self.get_mask("top", "dress")


def _build_class_masks_from_canonical(label_map: np.ndarray) -> Dict[str, np.ndarray]:
    masks: Dict[str, np.ndarray] = {}
    for idx, name in FASHN_ID2LABEL.items():
        masks[name] = ((label_map == idx).astype(np.uint8)) * 255
    return masks


def _empty_parsing_result(
    orig_shape: Tuple[int, int],
    backend_used: str = "none",
    error: Optional[str] = None,
    note: str = "",
) -> HumanParsingResult:
    h, w = orig_shape
    label_map = np.zeros((h, w), dtype=np.uint8)
    masks = {name: np.zeros((h, w), dtype=np.uint8) for name in CANONICAL_CLASSES}
    masks["background"][:, :] = 255
    return HumanParsingResult(
        label_map=label_map,
        class_masks=masks,
        orig_shape=orig_shape,
        backend_used=backend_used,
        available=False,
        elapsed_ms=0.0,
        error=error,
        note=note,
    )


def visualize_human_parsing(
    person_rgb: np.ndarray,
    parsing: HumanParsingResult,
    alpha: float = 0.55,
) -> np.ndarray:
    """Overlay color-coded human parsing classes on the person image."""
    if not parsing.available:
        vis = person_rgb.copy()
        cv2.putText(
            vis,
            f"Human Parsing: {parsing.backend_used} (unavailable)",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 80, 80),
            2,
            cv2.LINE_AA,
        )
        return vis

    color_map = CANONICAL_PALETTE[np.clip(parsing.label_map, 0, len(CANONICAL_PALETTE) - 1)]
    fg = (parsing.label_map > 0)[:, :, None].astype(np.float32) * float(alpha)
    blended = person_rgb.astype(np.float32) * (1.0 - fg) + color_map.astype(np.float32) * fg
    vis = np.clip(blended, 0, 255).astype(np.uint8)
    cv2.putText(
        vis,
        f"Parsing: {parsing.backend_used}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Parsing: {parsing.backend_used}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def _find_fashn_onnx_checkpoint(base_dir: Path = HUMAN_PARSING_DIR) -> Optional[Path]:
    """Locate local FASHN Human Parser ONNX checkpoint (prefers quantized/fp16/fp32)."""
    candidates = [
        base_dir / "fashn" / "onnx" / "model_quantized.onnx",
        base_dir / "fashn" / "onnx" / "model_fp16.onnx",
        base_dir / "fashn" / "onnx" / "model.onnx",
        base_dir / "fashn_human_parser.onnx",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _find_schp_onnx_checkpoint(variant: str, base_dir: Path = HUMAN_PARSING_DIR) -> Optional[Path]:
    """Locate optional SCHP ATR or LIP ONNX checkpoint if user placed it locally."""
    v = variant.lower().strip()
    candidates = [
        base_dir / f"parsing_{v}.onnx",
        base_dir / "schp" / f"parsing_{v}.onnx",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


class _FashnOnnxRunner:
    """Verified ONNX Runtime runner for FASHN Human Parser (SegFormer-B4, 18 classes).

    Verified specs against `faisal-shohag/fashn-human-parser-onnx` preprocessor_config.json:
    - Color order: RGB
    - Resize: width=384, height=576, PIL LANCZOS (resample=1)
    - Rescale: 1/255.0
    - Normalize: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    - Input tensor: `pixel_values`, shape (1, 3, 576, 384), float32 NCHW
    - Output tensor: `logits`, shape (1, 18, 144, 96), float32
    - Postprocessing: bilinear upsample logits to (576, 384) -> argmax ->
      strict nearest-neighbor resize back to original person (H, W).
    """

    INPUT_W = 384
    INPUT_H = 576
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        onnx_path: Path,
        intra_op_threads: int = 4,
        use_gpu: bool = False,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = intra_op_threads

        avail = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if use_gpu and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.provider_used = self.session.get_providers()[0]

    def run(self, person_rgb: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        orig_h, orig_w = person_rgb.shape[:2]

        pil_img = Image.fromarray(person_rgb, mode="RGB")
        resized = pil_img.resize((self.INPUT_W, self.INPUT_H), Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.MEAN) / self.STD
        tensor = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])

        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]  # (18, 144, 96)
        num_classes = logits.shape[0]

        # Bilinearly upsample logits to network input resolution (384x576) before argmax
        up_logits = np.empty((num_classes, self.INPUT_H, self.INPUT_W), dtype=np.float32)
        for c in range(num_classes):
            up_logits[c] = cv2.resize(
                logits[c].astype(np.float32),
                (self.INPUT_W, self.INPUT_H),
                interpolation=cv2.INTER_LINEAR,
            )
        label_net = np.argmax(up_logits, axis=0).astype(np.uint8)

        # Strictly nearest-neighbor projection back to original person image coordinates
        label_orig = cv2.resize(
            label_net,
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return label_orig, elapsed_ms


class _SchpOnnxRunner:
    """Optional SCHP ATR/LIP ONNX runner (FitDiT reference preprocessing: 512x512 BGR/RGB)."""

    MEAN = np.array([0.406, 0.456, 0.485], dtype=np.float32)  # BGR order per FitDiT parsing_api
    STD = np.array([0.225, 0.224, 0.229], dtype=np.float32)

    def __init__(self, onnx_path: Path, variant: str = "atr", intra_op_threads: int = 4) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.variant = variant.lower().strip()
        self.mapping = SCHP_ATR_TO_CANONICAL if self.variant == "atr" else SCHP_LIP_TO_CANONICAL
        self.input_size = 512 if self.variant == "atr" else 473

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = intra_op_threads
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def run(self, person_rgb: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        orig_h, orig_w = person_rgb.shape[:2]
        bgr = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - self.MEAN) / self.STD
        tensor = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])

        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        raw_labels = np.argmax(logits, axis=0).astype(np.uint8)

        # Map SCHP labels to canonical FASHN 0..17 IDs via LUT
        name_to_id = {v: k for k, v in FASHN_ID2LABEL.items()}
        lut = np.zeros(256, dtype=np.uint8)
        for src_id, canon_name in self.mapping.items():
            lut[src_id] = name_to_id.get(canon_name, 0)
        canon_net = lut[raw_labels]
        label_orig = cv2.resize(
            canon_net, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        ).astype(np.uint8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return label_orig, elapsed_ms


class HumanParser:
    """Backend-agnostic human parser with session reuse & content-hash LRU caching."""

    def __init__(
        self,
        checkpoint_dir: Path = HUMAN_PARSING_DIR,
        max_cache_items: int = 16,
        use_gpu: bool = False,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_cache_items = max(1, int(max_cache_items))
        self.use_gpu = use_gpu
        self._runners: Dict[str, object] = {}
        self._result_cache: "OrderedDict[str, HumanParsingResult]" = OrderedDict()

    @staticmethod
    def _image_key(person_rgb: np.ndarray, backend: str) -> str:
        h = hashlib.sha1(person_rgb.tobytes()).hexdigest()[:16]
        return f"{backend}::{person_rgb.shape[0]}x{person_rgb.shape[1]}::{h}"

    def available_backends(self) -> Dict[str, Optional[str]]:
        """Report which optional human parsing checkpoints are currently present."""
        fashn = _find_fashn_onnx_checkpoint(self.checkpoint_dir)
        atr = _find_schp_onnx_checkpoint("atr", self.checkpoint_dir)
        lip = _find_schp_onnx_checkpoint("lip", self.checkpoint_dir)
        return {
            "fashn_onnx": str(fashn) if fashn else None,
            "schp_atr_onnx": str(atr) if atr else None,
            "schp_lip_onnx": str(lip) if lip else None,
        }

    def _resolve_backend(self, requested: str) -> Tuple[str, Optional[Path]]:
        req = (requested or "auto").lower().strip()
        if req == "none" or req == "off":
            return "none", None
        if req == "fashn_onnx":
            return "fashn_onnx", _find_fashn_onnx_checkpoint(self.checkpoint_dir)
        if req == "schp_atr_onnx":
            return "schp_atr_onnx", _find_schp_onnx_checkpoint("atr", self.checkpoint_dir)
        if req == "schp_lip_onnx":
            return "schp_lip_onnx", _find_schp_onnx_checkpoint("lip", self.checkpoint_dir)
        if req == "auto":
            for bname, finder in (
                ("fashn_onnx", lambda: _find_fashn_onnx_checkpoint(self.checkpoint_dir)),
                ("schp_atr_onnx", lambda: _find_schp_onnx_checkpoint("atr", self.checkpoint_dir)),
                ("schp_lip_onnx", lambda: _find_schp_onnx_checkpoint("lip", self.checkpoint_dir)),
            ):
                p = finder()
                if p is not None:
                    return bname, p
            return "none", None
        return "none", None

    def _get_runner(self, backend: str, ckpt_path: Path):
        key = f"{backend}::{ckpt_path}"
        if key not in self._runners:
            if backend == "fashn_onnx":
                self._runners[key] = _FashnOnnxRunner(ckpt_path, use_gpu=self.use_gpu)
            elif backend == "schp_atr_onnx":
                self._runners[key] = _SchpOnnxRunner(ckpt_path, variant="atr")
            elif backend == "schp_lip_onnx":
                self._runners[key] = _SchpOnnxRunner(ckpt_path, variant="lip")
            else:
                raise ValueError(f"Unsupported human parsing backend: {backend}")
        return self._runners[key]

    def clear_cache(self) -> None:
        self._result_cache.clear()

    def parse(
        self,
        person_rgb: np.ndarray,
        backend: str = "auto",
    ) -> HumanParsingResult:
        """Segment person image into canonical semantic classes with caching & safe fallback."""
        orig_shape = (int(person_rgb.shape[0]), int(person_rgb.shape[1]))
        resolved, ckpt_path = self._resolve_backend(backend)

        if resolved == "none" or ckpt_path is None:
            note = (
                "Human parsing tắt (chế độ CPU cơ bản)."
                if (backend or "").lower().strip() in ("none", "off")
                else f"Không tìm thấy checkpoint human parsing ({backend}); chạy đường CPU cơ bản không có parser."
            )
            return _empty_parsing_result(orig_shape, backend_used="none", note=note)

        cache_key = self._image_key(person_rgb, f"{resolved}::{ckpt_path.name}")
        if cache_key in self._result_cache:
            cached = self._result_cache[cache_key]
            self._result_cache.move_to_end(cache_key)
            return HumanParsingResult(
                label_map=cached.label_map,
                class_masks=cached.class_masks,
                orig_shape=cached.orig_shape,
                backend_used=cached.backend_used,
                available=cached.available,
                elapsed_ms=0.0,
                from_cache=True,
                error=cached.error,
                note=f"{cached.note} (cached)",
                checkpoint_path=cached.checkpoint_path,
            )

        try:
            runner = self._get_runner(resolved, ckpt_path)
            label_map, elapsed_ms = runner.run(person_rgb)
            class_masks = _build_class_masks_from_canonical(label_map)
            provider = getattr(runner, "provider_used", "CPUExecutionProvider")
            res = HumanParsingResult(
                label_map=label_map,
                class_masks=class_masks,
                orig_shape=orig_shape,
                backend_used=resolved,
                available=True,
                elapsed_ms=elapsed_ms,
                from_cache=False,
                error=None,
                note=f"{resolved} ({ckpt_path.name}, {provider}).",
                checkpoint_path=str(ckpt_path),
            )
            self._result_cache[cache_key] = res
            while len(self._result_cache) > self.max_cache_items:
                self._result_cache.popitem(last=False)
            return res
        except Exception as exc:
            return _empty_parsing_result(
                orig_shape,
                backend_used="none",
                error=f"{type(exc).__name__}: {exc}",
                note=f"Lỗi nạp/chạy human parser {resolved} ({exc}); lùi về đường CPU cơ bản.",
            )
