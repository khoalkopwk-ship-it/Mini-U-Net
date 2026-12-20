# V5 evaluation status

## Stage A status

The geometry safety path has been implemented in code, but it has **not passed
the image quality gate**. No V3/V4/V5 comparative metrics or latency/RAM
measurements are reported from this workspace session.

The baseline runner is `python -m evaluation.stage0_baseline`. The current
Python 3.11 interpreter lacks `opencv-python` (`cv2`), so that runner could not
start. `pytest` is also absent, so the repository test suite was not executed.
Only Python bytecode compilation and `git diff --check` completed successfully.

Before enabling later categories, run the existing regression suite and add
paired tests for: short-sleeve products with narrow/cap sleeves, self-crossing
landmarks, TPS fold-over, extreme local stretch/compression, changed UI inputs
after an invalid preview, and unchanged pixels outside the edit ROI. Record
actual output images and environment measurements under `outputs/v5_evaluation/`.
