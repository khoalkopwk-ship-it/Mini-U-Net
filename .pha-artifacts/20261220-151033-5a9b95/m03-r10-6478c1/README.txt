M02.3 R10, pha-agent-v1. Python 3.11.18 PYTHONPATH=.venv/Lib/site-packages
python -m pytest tests/test_target_geometry.py -q
python -m pytest tests/test_target_geometry_bridge.py -q
python <output>/audit.py then summary.py then compare.py. Audit skips existing JSON. R9 audit.py and r6.csv reused unchanged. Root R9 JSON vs R10 comparison prints differences only. No differences in selected fields.
pairs.csv pixel = observed_valid_mask intersect gt_excluded. lm = GT non-observed or inside gt_excluded at rounded xy. delta uses R6. Zero leaks refers only to predicted masks. 01 and 16 share viton_00003 and same right shoulder. See compare.txt.
Manual image readings by worker on 384x512 inputs before reading predictions, scaled x1.5 to 576x768. No independent human annotator. Manual.csv gt is model eligibility only. Green manual, red prediction. compare.txt group n mean max Euclidean px. Hem on 06 is visible waistband transition only, NOT physical hem GT. Exclude hem from semantic accuracy. Occluded underarms omitted. Wrist corners on narrow right sleeve 02 uncertain. No algorithm changes. Prior strict and margin alternatives regressed on strap or occlusions per R9.
