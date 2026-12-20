M02.3 R13. D integrated. R12 left vs D right. A-D each contain all 27 output PNG and JSON, pairs.csv delta is against R6 (legacy script), use metrics.txt for R12 comparison.
A: waist-supported hem rows + sleeve outer edge clipping + bilateral pose-relative armhole correction on inferred sleeveless side.
B: additionally separate merged sleeve via inner cuff and waist, search last supported cuff row, apply bilateral correction to long sleeves and cap upper seam length by shoulder width. Worse IoU and visible seam errors.
C: retain B source, A armhole, deep collar seam adjustment and projected obscured neckline. Rejected: full.txt 3 regression failures including focus05 auto-fit.
D: B source with A target. No gate or validation changes. final.txt aggregate. bridge.txt standalone.
Python 3.11.18 PYTHONPATH=.venv/Lib/site-packages;.
python -m pytest tests/test_target_geometry_bridge.py -q
python -m pytest tests/test_target_geometry.py tests/test_target_geometry_bridge.py -q
python collect.py then python bench.py D (also A B C), python D/summary.py, python metrics.py. Run scripts by artifact path from repo root. Temporary binary caches removed after metrics. Peak working set from each geometry replay process, excludes model inference. No training, CPU only replay. Runtime affected by concurrent pytest.
R12 references frozen 288x384 to 576x768. Armpit = sleeve/torso junction or lower armhole, upper side = approximate upper third towards hem. No independent annotator. Legacy scores include excluded marks only for comparability. Use unexcluded subset for evidence, never assign excluded references as GT. See semantic.csv. Key 14 left pit and side improvements excluded. Case 22 asymmetric hem and 18 merged cuff checked, unknown original sampling order of leader image 1.
