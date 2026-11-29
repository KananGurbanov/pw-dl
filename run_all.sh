#!/usr/bin/env bash
# Full pipeline. Run from the project root:  bash run_all.sh
# Uses .venv/bin/python if present, otherwise `python`. Set SHAPES_ROOT to run on another data folder.
#
# Human review point: after step 1, look at results/dataset_check/ (summary.md, flagged_images.png,
# least_sharp_18.png, most_similar_pairs.png) and list confirmed exclusions in data/exclusions.csv
# (columns: filename,reason). Then run this script (it re-runs step 1, which is harmless).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-$( [ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo python )}
cd 02_Model_training

$PY step1_check_dataset.py                    # counts, blur, duplicates -> exclusion candidates
$PY step2_preprocess_preview.py               # before/after grid
$PY step3_split.py                            # session-based split + manifest + processed 32x32
$PY step4_train_classifier.py --run A         # Run A: real only (all seeds)
$PY step5_train_cvae.py                       # cVAE on real TRAIN split only
$PY step6_generate_synthetic.py               # sample + filter with Run A confidence
$PY step4_train_classifier.py --run B         # Run B: real + synthetic, identical settings
$PY step7_evaluate.py                         # the only step that touches the test set
$PY step8_make_report.py                      # 05_Report/report.md (+ .pdf)
cd ..
$PY make_submission.py "$@"                   # fill 01-05 folders (pass --dest DIR for a separate copy)
