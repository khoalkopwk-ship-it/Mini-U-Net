"""Interactive dual-SVG landmark drag-and-drop widget for Gradio 6 (`gr.HTML`).

Uses Gradio 6's official `gr.HTML(html_template=..., css_template=..., js_on_load=...)`
and official `trigger("input", payload)` event bridge — zero internal Gradio DOM hacks.

Coordinate accuracy guarantee:
- Each image is rendered inside an `<svg viewBox="0 0 W H" preserveAspectRatio="xMidYMid meet">`.
- Pointer coordinates `(clientX, clientY)` are transformed to exact original-image
  coordinates `(x, y)` using the browser's native `svg.getScreenCTM().inverse()`.
  This mathematically eliminates letterbox padding errors, container resize drift,
  scroll offsets, CSS zoom, and browser DPI scaling in one step.
- Letterbox padding outside `[0, W] x [0, H]` is never treated as image pixels.
"""

from __future__ import annotations

import base64
import html
import json
from typing import Optional

import cv2
import gradio as gr
import numpy as np


def encode_rgb_to_data_uri(image_rgb: np.ndarray, quality: int = 85) -> str:
    """Encode an RGB uint8 numpy image to a compact JPEG data URI for inline SVG."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def serialize_canvas_value(payload: dict) -> str:
    """HTML-escape JSON payload so Gradio `gr.HTML` embeds it safely in a data node."""
    return html.escape(json.dumps(payload, ensure_ascii=False), quote=True)


_CANVAS_HTML_TEMPLATE = """
<div class="vton-editor-root">
  <div class="vton-payload-store" style="display:none">${value}</div>
  <div class="vton-toolbar">
    <span class="vton-status-badge">Kéo thả trực tiếp điểm trên ảnh Áo (trái) hoặc ảnh Người (phải)</span>
    <span class="vton-coord-readout">Điểm: —</span>
    <div class="vton-zoom-group">
      <button type="button" class="vton-zoom-btn" data-zoom="1">100%</button>
      <button type="button" class="vton-zoom-btn" data-zoom="1.5">150%</button>
      <button type="button" class="vton-zoom-btn" data-zoom="2">200%</button>
    </div>
  </div>
  <div class="vton-warning-banner" style="display:none"></div>
  <div class="vton-canvas-grid">
    <div class="vton-pane">
      <div class="vton-pane-title">Ảnh Trang Phục (Điểm nguồn — Source)</div>
      <div class="vton-svg-scroll">
        <svg class="vton-svg" data-side="garment" preserveAspectRatio="xMidYMid meet"></svg>
      </div>
    </div>
    <div class="vton-pane">
      <div class="vton-pane-title">Ảnh Người (Điểm đích — Target)</div>
      <div class="vton-svg-scroll">
        <svg class="vton-svg" data-side="body" preserveAspectRatio="xMidYMid meet"></svg>
      </div>
    </div>
  </div>
</div>
"""

_CANVAS_CSS_TEMPLATE = """
.vton-editor-root {
  border: 1px solid var(--border-color-primary, #374151);
  border-radius: 10px;
  padding: 10px;
  background: var(--background-fill-secondary, #111827);
  user-select: none;
  -webkit-user-select: none;
}
.vton-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
  font-size: 13px;
}
.vton-status-badge {
  font-weight: 600;
  color: var(--body-text-color, #e5e7eb);
}
.vton-coord-readout {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  background: rgba(59, 130, 246, 0.16);
  color: #93c5fd;
  padding: 3px 8px;
  border-radius: 6px;
}
.vton-zoom-group {
  display: flex;
  gap: 4px;
}
.vton-zoom-btn {
  padding: 3px 8px;
  font-size: 12px;
  border-radius: 6px;
  border: 1px solid #4b5563;
  background: #1f2937;
  color: #f3f4f6;
  cursor: pointer;
}
.vton-zoom-btn.active {
  background: #2563eb;
  border-color: #3b82f6;
}
.vton-warning-banner {
  background: rgba(220, 38, 38, 0.18);
  border: 1px solid #ef4444;
  color: #fecaca;
  padding: 6px 10px;
  border-radius: 6px;
  margin-bottom: 8px;
  font-size: 13px;
}
.vton-canvas-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 10px;
}
.vton-pane {
  display: flex;
  flex-direction: column;
  background: #0b101b;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid #273244;
}
.vton-pane-title {
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 600;
  color: #cbd5e1;
  background: #161f30;
  border-bottom: 1px solid #273244;
}
.vton-svg-scroll {
  width: 100%;
  height: 460px;
  overflow: auto;
  display: flex;
  align-items: center;
  justify-content: center;
  background: repeating-conic-gradient(#141a26 0% 25%, #192131 0% 50%) 50% / 16px 16px;
}
.vton-svg {
  width: 100%;
  height: 100%;
  display: block;
  touch-action: none;
}
.vton-node {
  cursor: grab;
}
.vton-node:active {
  cursor: grabbing;
}
.vton-node-label {
  pointer-events: none;
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-weight: 700;
  paint-order: stroke;
  stroke: #000000;
  stroke-width: 3px;
  fill: #ffffff;
}
"""

_CANVAS_JS_ON_LOAD = r"""
(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";
  const REGION_COLORS = {
    collar: "#facc15",
    shoulder: "#fb7185",
    sleeve_left: "#38bdf8",
    sleeve_right: "#38bdf8",
    armpit: "#e879f9",
    side_left: "#4ade80",
    side_right: "#4ade80",
    waist: "#22c55e",
    hip: "#fb923c",
    hem: "#f472b6",
  };

  let state = null;
  let zoom = 1.0;
  let dragCtx = null;
  let localSeq = 0;

  const storeEl = element.querySelector(".vton-payload-store");
  const readoutEl = element.querySelector(".vton-coord-readout");
  const warnEl = element.querySelector(".vton-warning-banner");
  const svgs = {
    garment: element.querySelector('svg[data-side="garment"]'),
    body: element.querySelector('svg[data-side="body"]'),
  };

  function clientToImageXY(svg, clientX, clientY, imgW, imgH) {
    const ctm = svg.getScreenCTM();
    if (!ctm) return { x: 0, y: 0, inBounds: false };
    const pt = svg.createSVGPoint();
    pt.x = clientX;
    pt.y = clientY;
    const imgPt = pt.matrixTransform(ctm.inverse());
    const inBounds = imgPt.x >= 0 && imgPt.x <= imgW && imgPt.y >= 0 && imgPt.y <= imgH;
    const x = Math.max(0, Math.min(imgW, imgPt.x));
    const y = Math.max(0, Math.min(imgH, imgPt.y));
    return { x, y, inBounds };
  }

  function updateReadout(side, node) {
    if (!readoutEl || !node) return;
    const label = side === "garment" ? "Áo" : "Người";
    readoutEl.textContent = `${label} · ${node.id} (#${node.idx}): X=${node.x.toFixed(1)}, Y=${node.y.toFixed(1)}`;
  }

  function renderPane(side) {
    const svg = svgs[side];
    if (!svg || !state) return;
    const src = side === "garment" ? state.garment_src : state.person_src;
    const imgW = side === "garment" ? state.garment_w : state.person_w;
    const imgH = side === "garment" ? state.garment_h : state.person_h;
    const nodes = side === "garment" ? state.garment_nodes : state.body_nodes;

    svg.setAttribute("viewBox", `0 0 ${imgW} ${imgH}`);
    svg.style.width = `${Math.round(zoom * 100)}%`;
    svg.style.height = `${Math.round(zoom * 100)}%`;

    while (svg.firstChild) svg.removeChild(svg.firstChild);
    if (!src) {
      const txt = document.createElementNS(SVG_NS, "text");
      txt.setAttribute("x", imgW / 2);
      txt.setAttribute("y", imgH / 2);
      txt.setAttribute("text-anchor", "middle");
      txt.setAttribute("fill", "#94a3b8");
      txt.setAttribute("font-size", "16");
      txt.textContent = "Nhấn 'Chạy Thử Áo Ảo' để nạp ảnh & điểm";
      svg.appendChild(txt);
      return;
    }

    const imgEl = document.createElementNS(SVG_NS, "image");
    imgEl.setAttribute("href", src);
    imgEl.setAttribute("x", "0");
    imgEl.setAttribute("y", "0");
    imgEl.setAttribute("width", String(imgW));
    imgEl.setAttribute("height", String(imgH));
    imgEl.setAttribute("preserveAspectRatio", "none");
    svg.appendChild(imgEl);

    const nodeMap = {};
    for (const n of nodes) nodeMap[n.id] = n;

    // Draw closed garment contour polygon
    const contourPts = (state.contour || [])
      .filter((id) => nodeMap[id])
      .map((id) => `${nodeMap[id].x},${nodeMap[id].y}`)
      .join(" ");
    if (contourPts) {
      const poly = document.createElementNS(SVG_NS, "polygon");
      poly.setAttribute("points", contourPts);
      poly.setAttribute("fill", "rgba(56, 189, 248, 0.08)");
      poly.setAttribute("stroke", "#38bdf8");
      poly.setAttribute("stroke-width", String(Math.max(1.5, imgW / 240)));
      poly.setAttribute("pointer-events", "none");
      svg.appendChild(poly);
    }

    const rBase = Math.max(4.5, imgW / 72);
    const fontSize = Math.max(10, imgW / 34);

    for (const n of nodes) {
      const g = document.createElementNS(SVG_NS, "g");
      g.setAttribute("class", "vton-node");
      g.setAttribute("data-id", n.id);
      g.setAttribute("data-side", side);

      const hit = document.createElementNS(SVG_NS, "circle");
      hit.setAttribute("cx", String(n.x));
      hit.setAttribute("cy", String(n.y));
      hit.setAttribute("r", String(rBase * 2.2));
      hit.setAttribute("fill", "transparent");
      g.appendChild(hit);

      const dot = document.createElementNS(SVG_NS, "circle");
      dot.setAttribute("cx", String(n.x));
      dot.setAttribute("cy", String(n.y));
      dot.setAttribute("r", String(n.selected ? rBase * 1.45 : n.bad ? rBase * 1.4 : rBase));
      const fill = n.bad ? "#ef4444" : n.selected ? "#ffffff" : (REGION_COLORS[n.region] || "#fb7185");
      dot.setAttribute("fill", fill);
      dot.setAttribute("stroke", n.selected ? "#2563eb" : n.bad ? "#fef08a" : "#0f172a");
      dot.setAttribute("stroke-width", String(n.selected ? 3 : 1.8));
      g.appendChild(dot);

      const lbl = document.createElementNS(SVG_NS, "text");
      lbl.setAttribute("class", "vton-node-label");
      lbl.setAttribute("x", String(n.x + rBase * 1.35));
      lbl.setAttribute("y", String(n.y - rBase * 0.6));
      lbl.setAttribute("font-size", String(fontSize));
      lbl.textContent = String(n.idx);
      g.appendChild(lbl);

      g.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        svg.setPointerCapture(ev.pointerId);
        // Mark selected locally right away
        for (const sKey of ["garment", "body"]) {
          const arr = sKey === "garment" ? state.garment_nodes : state.body_nodes;
          for (const item of arr) item.selected = (sKey === side && item.id === n.id);
        }
        state.selected_side = side;
        state.selected_point = n.id;
        dragCtx = { side, id: n.id, pointerId: ev.pointerId, moved: false };
        updateReadout(side, n);
        renderAll();
      });

      svg.appendChild(g);
    }
  }

  function renderAll() {
    if (!state) return;
    if (warnEl) {
      if (state.warning) {
        warnEl.style.display = "block";
        warnEl.textContent = "⚠ " + state.warning;
      } else {
        warnEl.style.display = "none";
      }
    }
    renderPane("garment");
    renderPane("body");
    const activeArr = state.selected_side === "garment" ? state.garment_nodes : state.body_nodes;
    const sel = (activeArr || []).find((n) => n.id === state.selected_point);
    if (sel) updateReadout(state.selected_side, sel);
  }

  for (const side of ["garment", "body"]) {
    const svg = svgs[side];
    if (!svg) continue;

    svg.addEventListener("pointermove", (ev) => {
      if (!dragCtx || dragCtx.side !== side || !state) return;
      ev.preventDefault();
      const imgW = side === "garment" ? state.garment_w : state.person_w;
      const imgH = side === "garment" ? state.garment_h : state.person_h;
      const pos = clientToImageXY(svg, ev.clientX, ev.clientY, imgW, imgH);
      const arr = side === "garment" ? state.garment_nodes : state.body_nodes;
      const node = arr.find((n) => n.id === dragCtx.id);
      if (!node) return;
      node.x = Math.round(pos.x * 10) / 10;
      node.y = Math.round(pos.y * 10) / 10;
      node.u = pos.x / Math.max(1, imgW);
      node.v = pos.y / Math.max(1, imgH);
      dragCtx.moved = true;
      updateReadout(side, node);
      renderPane(side);
    });

    const finishDrag = (ev) => {
      if (!dragCtx || dragCtx.side !== side || !state) return;
      try { svg.releasePointerCapture(dragCtx.pointerId); } catch (_) {}
      const arr = side === "garment" ? state.garment_nodes : state.body_nodes;
      const node = arr.find((n) => n.id === dragCtx.id);
      const wasMoved = dragCtx.moved;
      dragCtx = null;
      if (!node) return;
      localSeq += 1;
      trigger("input", {
        event: wasMoved ? "drag_end" : "select",
        side: side,
        point_id: node.id,
        x: node.x,
        y: node.y,
        u: node.u,
        v: node.v,
        seq: localSeq,
      });
    };

    svg.addEventListener("pointerup", finishDrag);
    svg.addEventListener("pointercancel", finishDrag);
  }

  element.querySelectorAll(".vton-zoom-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      zoom = parseFloat(btn.getAttribute("data-zoom") || "1") || 1.0;
      element.querySelectorAll(".vton-zoom-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderAll();
    });
  });

  function loadFromStore() {
    if (!storeEl) return;
    const raw = (storeEl.textContent || "").trim();
    if (!raw) return;
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        // Ignore stale server echo while user is actively dragging
        if (dragCtx) return;
        state = parsed;
        if (typeof state.seq === "number" && state.seq > localSeq) {
          localSeq = state.seq;
        }
        renderAll();
      }
    } catch (_) {}
  }

  const obs = new MutationObserver(loadFromStore);
  if (storeEl) {
    obs.observe(storeEl, { childList: true, characterData: true, subtree: true });
  }
  loadFromStore();
})();
"""


def create_interactive_landmark_canvas(initial_payload: Optional[dict] = None) -> gr.HTML:
    """Instantiate the official Gradio 6 interactive dual-SVG landmark widget."""
    payload = initial_payload or {
        "garment_src": "",
        "person_src": "",
        "garment_w": 384,
        "garment_h": 512,
        "person_w": 384,
        "person_h": 512,
        "garment_type": "short_sleeve",
        "fit_preset": "follow_product",
        "contour": [],
        "garment_nodes": [],
        "body_nodes": [],
        "selected_side": "body",
        "selected_point": "shoulder_left",
        "warning": "",
        "seq": 0,
    }
    return gr.HTML(
        value=serialize_canvas_value(payload),
        html_template=_CANVAS_HTML_TEMPLATE,
        css_template=_CANVAS_CSS_TEMPLATE,
        js_on_load=_CANVAS_JS_ON_LOAD,
        label="Chỉnh điểm kéo thả trực tiếp (SVG Canvas)",
    )
