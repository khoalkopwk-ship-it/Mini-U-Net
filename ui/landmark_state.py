"""Pure, unit-testable state machine & coordinate math for interactive landmark editing.

Separates global transform `T_global` from local per-node offsets `delta_local`:
    p_display = T_global(p_auto + delta_local)

Key guarantees:
- Dragging a single node updates ONLY `delta_local` via exact `T_global^{-1}`;
  global sliders (`dx`, `dy`, `scale_x`, `scale_y`, `shoulder_lift`, `hem_extend`)
  never drift when individual nodes are dragged.
- Moving a global slider moves every node (including locally edited nodes) by
  the exact same transform.
- Exact letterbox/zoom/pan coordinate conversion excludes padding pixels from
  image coordinates and round-trips normalized [0, 1] <-> pixel coordinates.
- Undo/Redo stack per drag operation, reset selected node, reset all, and
  monotonic sequence ID guard against stale async preview overwrites.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from processing.landmark_matching import (
    ManualAdjustments,
    MatchedLandmarks,
    apply_global_transform_point,
    compute_local_delta_from_display,
    get_contour_order,
    get_schema,
)


# =============================================================================
# Letterbox / Viewport <-> Normalized Image Coordinate Mapping
# =============================================================================
def compute_letterbox_rect(
    container_w: float,
    container_h: float,
    image_w: float,
    image_h: float,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Compute rendered image rect (rx, ry, rw, rh) inside a letterboxed container.

    Matches CSS `object-fit: contain` / SVG `preserveAspectRatio="xMidYMid meet"`
    with optional zoom centered on the container and pan offset in client pixels.
    """
    cw = max(1.0, float(container_w))
    ch = max(1.0, float(container_h))
    iw = max(1.0, float(image_w))
    ih = max(1.0, float(image_h))
    z = max(0.2, float(zoom))

    base_scale = min(cw / iw, ch / ih)
    rw = iw * base_scale * z
    rh = ih * base_scale * z
    rx = (cw - rw) * 0.5 + float(pan_x)
    ry = (ch - rh) * 0.5 + float(pan_y)
    return (rx, ry, rw, rh)


def client_to_image_norm(
    client_x: float,
    client_y: float,
    container_w: float,
    container_h: float,
    image_w: float,
    image_h: float,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    reject_padding: bool = False,
) -> Optional[Tuple[float, float]]:
    """Convert container-local pointer coords to normalized image coords (u, v) in [0, 1].

    Letterbox padding is NEVER counted as image pixels:
    - When `reject_padding=True`, clicks inside padding return `None`.
    - When `reject_padding=False` (default during drag), coordinates clamp cleanly
      to [0.0, 1.0] along the image boundary.
    """
    rx, ry, rw, rh = compute_letterbox_rect(
        container_w, container_h, image_w, image_h, zoom=zoom, pan_x=pan_x, pan_y=pan_y
    )
    u = (float(client_x) - rx) / max(1e-6, rw)
    v = (float(client_y) - ry) / max(1e-6, rh)
    if reject_padding and (u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0):
        return None
    return (float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0)))


def image_norm_to_client(
    u: float,
    v: float,
    container_w: float,
    container_h: float,
    image_w: float,
    image_h: float,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> Tuple[float, float]:
    """Inverse of `client_to_image_norm`: map normalized (u, v) to container client px."""
    rx, ry, rw, rh = compute_letterbox_rect(
        container_w, container_h, image_w, image_h, zoom=zoom, pan_x=pan_x, pan_y=pan_y
    )
    return (rx + float(u) * rw, ry + float(v) * rh)


def norm_to_pixel(u: float, v: float, image_w: float, image_h: float) -> Tuple[float, float]:
    return (float(u) * float(image_w), float(v) * float(image_h))


def pixel_to_norm(x: float, y: float, image_w: float, image_h: float) -> Tuple[float, float]:
    return (float(x) / max(1.0, float(image_w)), float(y) / max(1.0, float(image_h)))


# =============================================================================
# Editor State Machine (Global Transform + Local Deltas + Undo/Redo + Seq Guard)
# =============================================================================
@dataclass
class GlobalTransformParams:
    dx: float = 0.0
    dy: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    shoulder_lift: float = 0.0
    hem_extend: float = 0.0


@dataclass
class LandmarkEditorState:
    """Single source of truth for interactive garment/body landmark editing."""

    person_sig: str = ""
    garment_sig: str = ""
    person_hw: Tuple[int, int] = (512, 384)
    garment_hw: Tuple[int, int] = (512, 384)
    garment_type: str = "short_sleeve"
    fit_preset: str = "follow_product"
    body_auto: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    garment_auto: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    transform_center: Tuple[float, float] = (192.0, 256.0)
    global_params: GlobalTransformParams = field(default_factory=GlobalTransformParams)
    body_deltas: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    garment_deltas: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    selected_side: str = "body"  # "body" | "garment"
    selected_point: str = "shoulder_left"
    last_seq: int = 0
    undo_stack: List[dict] = field(default_factory=list)
    redo_stack: List[dict] = field(default_factory=list)
    bad_points: List[str] = field(default_factory=list)
    warning: str = ""
    max_history: int = 40

    def _snapshot(self) -> dict:
        return {
            "global_params": copy.deepcopy(self.global_params),
            "body_deltas": dict(self.body_deltas),
            "garment_deltas": dict(self.garment_deltas),
            "selected_side": self.selected_side,
            "selected_point": self.selected_point,
        }

    def _restore(self, snap: dict) -> None:
        self.global_params = copy.deepcopy(snap["global_params"])
        self.body_deltas = dict(snap["body_deltas"])
        self.garment_deltas = dict(snap["garment_deltas"])
        self.selected_side = snap["selected_side"]
        self.selected_point = snap["selected_point"]

    def push_undo(self) -> None:
        self.undo_stack.append(self._snapshot())
        if len(self.undo_stack) > self.max_history:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def sync_from_matched(
        self,
        matched: MatchedLandmarks,
        person_sig: str,
        garment_sig: str,
        person_hw: Tuple[int, int],
        garment_hw: Tuple[int, int],
    ) -> None:
        """Synchronize auto coordinates while explicitly preserving ONLY compatible edits."""
        person_changed = bool(self.person_sig) and (person_sig != self.person_sig)
        garment_changed = bool(self.garment_sig) and (garment_sig != self.garment_sig)
        type_changed = matched.garment_type != self.garment_type
        preset_changed = matched.fit_preset != self.fit_preset

        valid_ids = set(matched.names)
        if person_changed or preset_changed:
            # Target image or preset changed -> body deltas from previous image are incompatible
            self.body_deltas.clear()
            self.global_params = GlobalTransformParams()
            self.undo_stack.clear()
            self.redo_stack.clear()
        elif type_changed:
            # Keep only shared landmark IDs when switching garment type on same person
            self.body_deltas = {k: v for k, v in self.body_deltas.items() if k in valid_ids}

        if garment_changed:
            self.garment_deltas.clear()
            self.undo_stack.clear()
            self.redo_stack.clear()
        elif type_changed:
            self.garment_deltas = {k: v for k, v in self.garment_deltas.items() if k in valid_ids}

        self.person_sig = person_sig
        self.garment_sig = garment_sig
        self.person_hw = person_hw
        self.garment_hw = garment_hw
        self.garment_type = matched.garment_type
        self.fit_preset = matched.fit_preset
        self.body_auto = dict(matched.body_auto_dict or matched.body_dict)
        self.garment_auto = dict(matched.garment_auto_dict or matched.garment_dict)
        self.transform_center = matched.transform_center
        if self.selected_point not in valid_ids and matched.names:
            self.selected_point = "shoulder_left" if "shoulder_left" in valid_ids else matched.names[0]

    def to_adjustments(self) -> ManualAdjustments:
        gp = self.global_params
        return ManualAdjustments(
            dx=gp.dx,
            dy=gp.dy,
            scale_x=gp.scale_x,
            scale_y=gp.scale_y,
            shoulder_lift=gp.shoulder_lift,
            hem_extend=gp.hem_extend,
            point_deltas=dict(self.body_deltas) if self.body_deltas else None,
            garment_point_deltas=dict(self.garment_deltas) if self.garment_deltas else None,
        )

    def get_body_display_points(self) -> Dict[str, Tuple[float, float]]:
        adj = self.to_adjustments()
        out: Dict[str, Tuple[float, float]] = {}
        for name, (ax, ay) in self.body_auto.items():
            dlx, dly = self.body_deltas.get(name, (0.0, 0.0))
            out[name] = apply_global_transform_point(
                (ax + dlx, ay + dly), name, self.transform_center, adj
            )
        return out

    def get_garment_display_points(self) -> Dict[str, Tuple[float, float]]:
        out: Dict[str, Tuple[float, float]] = {}
        for name, (ax, ay) in self.garment_auto.items():
            dlx, dly = self.garment_deltas.get(name, (0.0, 0.0))
            out[name] = (ax + dlx, ay + dly)
        return out

    def get_selected_display_xy(self) -> Tuple[float, float]:
        pts = (
            self.get_body_display_points()
            if self.selected_side == "body"
            else self.get_garment_display_points()
        )
        return pts.get(self.selected_point, (0.0, 0.0))

    def accept_seq(self, seq: Optional[int]) -> bool:
        """Guard against stale out-of-order drag/preview events."""
        if seq is None:
            return True
        s = int(seq)
        if s < self.last_seq:
            return False
        self.last_seq = s
        return True

    def set_display_point(
        self,
        side: str,
        point_id: str,
        display_x: float,
        display_y: float,
        push_undo: bool = True,
        seq: Optional[int] = None,
    ) -> bool:
        """Move one node to `(display_x, display_y)` without mutating global sliders."""
        if not self.accept_seq(seq):
            return False
        side_norm = "garment" if side == "garment" else "body"
        if side_norm == "body":
            if point_id not in self.body_auto:
                return False
            if push_undo:
                self.push_undo()
            self.selected_side = "body"
            self.selected_point = point_id
            adj = self.to_adjustments()
            delta = compute_local_delta_from_display(
                (float(display_x), float(display_y)),
                self.body_auto[point_id],
                point_id,
                self.transform_center,
                adj,
            )
            self.body_deltas[point_id] = delta
            return True
        else:
            if point_id not in self.garment_auto:
                return False
            if push_undo:
                self.push_undo()
            self.selected_side = "garment"
            self.selected_point = point_id
            ax, ay = self.garment_auto[point_id]
            self.garment_deltas[point_id] = (float(display_x) - ax, float(display_y) - ay)
            return True

    def set_global_params(
        self,
        dx: float,
        dy: float,
        scale_x: float,
        scale_y: float,
        shoulder_lift: float,
        hem_extend: float,
        push_undo: bool = False,
    ) -> None:
        if push_undo:
            self.push_undo()
        self.global_params = GlobalTransformParams(
            dx=float(dx),
            dy=float(dy),
            scale_x=float(scale_x),
            scale_y=float(scale_y),
            shoulder_lift=float(shoulder_lift),
            hem_extend=float(hem_extend),
        )

    def select_node(self, side: str, point_id: str) -> Tuple[float, float]:
        self.selected_side = "garment" if side == "garment" else "body"
        valid = self.garment_auto if self.selected_side == "garment" else self.body_auto
        if point_id in valid:
            self.selected_point = point_id
        return self.get_selected_display_xy()

    def reset_selected(self) -> bool:
        self.push_undo()
        if self.selected_side == "garment":
            return self.garment_deltas.pop(self.selected_point, None) is not None
        return self.body_deltas.pop(self.selected_point, None) is not None

    def reset_all(self) -> None:
        self.push_undo()
        self.body_deltas.clear()
        self.garment_deltas.clear()
        self.global_params = GlobalTransformParams()

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.redo_stack.append(self._snapshot())
        snap = self.undo_stack.pop()
        self._restore(snap)
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append(self._snapshot())
        snap = self.redo_stack.pop()
        self._restore(snap)
        return True

    def build_canvas_payload(
        self,
        garment_data_uri: str,
        person_data_uri: str,
    ) -> dict:
        """Serialize normalized + pixel node data for the dual-SVG Gradio 6 widget."""
        gh, gw = self.garment_hw
        ph, pw = self.person_hw
        specs = get_schema(self.garment_type)
        contour = get_contour_order(self.garment_type)
        g_disp = self.get_garment_display_points()
        b_disp = self.get_body_display_points()
        bad_set = set(self.bad_points)

        def _pack(pts: Dict[str, Tuple[float, float]], w: int, h: int, side: str) -> List[dict]:
            out = []
            for idx, sp in enumerate(specs):
                if sp.id not in pts:
                    continue
                x, y = pts[sp.id]
                u, v = pixel_to_norm(x, y, w, h)
                out.append(
                    {
                        "id": sp.id,
                        "idx": idx + 1,
                        "region": sp.region,
                        "x": round(float(x), 2),
                        "y": round(float(y), 2),
                        "u": round(float(u), 6),
                        "v": round(float(v), 6),
                        "selected": (self.selected_side == side and self.selected_point == sp.id),
                        "bad": (side == "body" and sp.id in bad_set),
                    }
                )
            return out

        return {
            "garment_src": garment_data_uri,
            "person_src": person_data_uri,
            "garment_w": int(gw),
            "garment_h": int(gh),
            "person_w": int(pw),
            "person_h": int(ph),
            "garment_type": self.garment_type,
            "fit_preset": self.fit_preset,
            "contour": contour,
            "garment_nodes": _pack(g_disp, gw, gh, "garment"),
            "body_nodes": _pack(b_disp, pw, ph, "body"),
            "selected_side": self.selected_side,
            "selected_point": self.selected_point,
            "warning": self.warning,
            "seq": self.last_seq,
        }
