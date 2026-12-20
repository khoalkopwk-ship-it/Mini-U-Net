M02.3 R11. Run from repo root using Python 3.11.18 and PYTHONPATH=.venv/Lib/site-packages
python -m pytest tests/test_target_geometry_bridge.py -q > bridge.txt
python -m pytest tests/test_target_geometry.py -k "long_sleeve or sleeve_drift or partial_unclear" -q > final.txt
python -m pytest tests/test_target_geometry.py -q > full_final.txt
regression.txt and targeted.txt are intermediate failures before limiting distal extension. V5 unchanged.
audit.py (27, skips existing), long.py (refresh all long_sleeve after edits), summary.py, compare.py, groups.py
27 PNG overlays and matching JSON. 04 arm occlusion, 18 arm + unclear. 02/06 comparison R10 left R11 right green worker reference red model. Labels reused from R10, no independent annotator. 02 narrow right wrist uncertain. 06 hem labels indicate waistband only, excluded in groups.txt. No semantic manual labels for other regions. groups.txt columns run region status n mean max (px at 576x768). regions.csv distances to predicted boundary for GT eligible only. pairs.csv delta relative R6. Leakage measured against predicted exclusions only.
