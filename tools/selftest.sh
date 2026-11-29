#!/usr/bin/env bash
# End-to-end check of the pipeline AND the app on FAKE generated photos, in a temporary folder.
# It never reads or writes this project's data/, results/ or weights/.
#
#   bash tools/selftest.sh           real settings (5 seeds, full epochs): ~10-15 min on CPU
#   bash tools/selftest.sh --quick   tiny epochs, 2 seeds: ~1-2 min - only checks that everything runs
#
# Use it on a new machine / Colab before the real run. Its numbers mean nothing (fake shapes are trivially easy).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$( [ -x .venv/bin/python ] && echo "$PWD/.venv/bin/python" || echo python )}
export PYTHON=$PY

TMP=$(mktemp -d -t shapes_selftest_XXXX)
export SHAPES_ROOT=$TMP
if [ "${1:-}" = "--quick" ]; then export SHAPES_QUICK=1; echo "QUICK mode"; fi
echo "Self-test folder: $TMP"

$PY tools/make_fake_dataset.py "$TMP/data/raw"
printf 'filename,reason\ns1_star_99.jpg,planted exact duplicate (self-test)\n' > "$TMP/data/exclusions.csv"
bash run_all.sh --dest "$TMP/submission" > "$TMP/pipeline_log.txt" 2>&1 || { tail -30 "$TMP/pipeline_log.txt"; echo "SELFTEST FAILED (pipeline)"; exit 1; }
grep -A3 "^| Metric" "$TMP/pipeline_log.txt" || true

cd "$TMP/submission/04_Demo_app"
$PY - <<'EOF'
import numpy as np, cv2, gradio as gr
from pathlib import Path
import app
ex = sorted(Path("example_images").glob("*.jpg"))
assert len(ex) == 8, f"expected 2 example images per class, got {len(ex)}"
a, b, prev, txt = app.classify_upload(str(ex[0]))
assert set(a) == set(app.CLASSES) and prev.shape == (160, 160)
c = np.zeros((400, 400, 4), np.uint8)
cv2.circle(c, (200, 200), 120, (0, 0, 0, 255), 8)
app.classify_sketch({"composite": c})
for bad, call in [("empty canvas", lambda: app.classify_sketch({"composite": np.zeros((400, 400, 4), np.uint8)})),
                  ("no upload", lambda: app.classify_upload(None))]:
    try:
        call(); raise SystemExit(f"no error for {bad}")
    except gr.Error:
        pass
assert len(app.make_gallery("star", 8, False, 0)) == 8
print("app checks: OK")
EOF
for f in 01_Dataset/split_manifest.csv 02_Model_training/weights/baseline.pt 03_Results/evaluation/metrics.json \
         04_Demo_app/weights/augmented.pt 04_Demo_app/common.py 05_Report/report.md; do
  [ -e "$TMP/submission/$f" ] || { echo "SELFTEST FAILED: missing $f"; exit 1; }
done
echo "SELFTEST PASSED - outputs kept in $TMP (delete when done)"
