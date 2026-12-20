# Mini-U-Net Virtual Try-On V5 — Stage A

This document describes the implemented Stage A safety path. It does not claim
that multi-category try-on is complete. The active scope remains upper-body
garments and the existing dress schema.

```text
Person + garment
  ├─ cached preprocessing, Mini U-Net ONNX / alpha segmentation
  ├─ MediaPipe pose + optional FASHN ONNX parsing
  ├─ semantic garment landmarks + manual adjustments
  ├─ geometry validation
  │    ├─ damp unsafe local fitting toward a similarity transform
  │    ├─ try the requested warp, then validated fallbacks
  │    └─ reject all candidates and retain the original person if none pass
  ├─ semantic occlusion + optional old-garment restoration
  └─ alpha compositing with pixels outside the edit ROI preserved
```

`processing/geometric_transform.py` validates source and target contours,
landmark duplicates, triangle orientation/area, local stretch and compression.
TPS also samples the inverse-map Jacobian. `processing/pipeline.py` runs
landmark regularization before occlusion and warping. The Gradio editor only
reuses a last-valid preview when the person, garment, and complete processing
configuration match; changing inputs or settings invalidates that preview.

Supported warp implementations remain affine, perspective, piecewise affine,
TPS, and the fixed-topology contour mesh. A fallback is accepted only when its
landmark geometry validates and its output is finite and non-empty.
