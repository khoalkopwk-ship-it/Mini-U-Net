# Current limitations

- V5 is at Stage A. It is not a completed multi-garment system.
- Garment categories remain `short_sleeve`, `long_sleeve`, and `dress`; there
  is no validated sleeveless/cap/three-quarter sleeve classifier, skirt, pants,
  shorts, or outfit compositing implementation.
- The current Mini U-Net is a binary garment segmenter. Generalization to
  dresses, skirts, pants, and shorts has not been measured here.
- Geometry validation catches several common mesh failures, but not fabric
  physics, all projective-map singularities, or every rasterized mask defect.
- A similarity-damped fit can fall back to the original person image when no
  valid warp remains. That is a safe failure, not a successful try-on.
- Occluded body parts and skin cannot be recovered exactly from a single
  photograph; existing restoration is an estimate.
- No image regression tests, V3/V4 comparison, or CPU time/RAM measurement was
  possible in the current interpreter because OpenCV and pytest are missing.
- Runtime remains CPU-oriented through ONNX Runtime, but platform compatibility
  and the requested laptop performance target still require measurement on the
  target Windows 11 machine.
