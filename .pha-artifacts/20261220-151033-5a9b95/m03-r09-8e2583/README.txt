M02.3 R09. Branch pha-agent-v1. R07/R08 empty. R06 pair manifest copied to r6.csv.
Runtime Python 3.11.18 with PYTHONPATH=.venv/Lib/site-packages. From repo root:
python -m pytest tests/test_target_geometry_bridge.py -q
python -m pytest tests/ -v
python <output>/audit.py then python <output>/summary.py (fresh directory containing scripts and r6.csv; audit skips existing JSON).
before/ = reproduced original implementation. strict/ = reject all margin points, regression on thin strap. margin/ = keep margin anchors without GT, two occlusion tests failed. Moving shoulder to nearest valid edge caused triangle inversion (margin/check2.txt). Root files are final.
27 pairs. Before -> final: target observed 225 -> 219, inferred 373 -> 379, GT 225 -> 217. Rounded-coordinate overlap with gt_excluded 8 -> 0 landmarks, 0 -> 0 pixels. Two margin shoulders supported by a visible nearby edge remain fit anchors only. See individual JSON. GT exclusion is checked against model masks, not independent human labels.
Mean unoccluded polygon IoU 0.91466 unchanged. Mean per-case contour error 0.500 -> 0.445 px due to eligibility change. regions.csv pools eligible points per region. No independent real semantic GT. V5 26 valid, focus_05 blocked for excessive stretch. No flips, degeneracies, duplicates or self intersections. 19 manual.
Seed 9 random overlays: 15,20,12. Focus 04 and 25 (00013), 06 (00035), 12 (00071).
