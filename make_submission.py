"""Organise everything into the 01-05 submission folders.

  python make_submission.py                 # fills the folders inside this project
  python make_submission.py --dest DIR      # builds a complete copy elsewhere (e.g. for Google Drive)

Respects SHAPES_ROOT (where data/, results/, weights/ live), like the training scripts.
"""
import argparse
import csv
import filecmp
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "02_Model_training"))
from common import CLASSES, load_rgb  # noqa: E402
from config import EXCLUSIONS, MANIFEST, PROCESSED, RAW, RESULTS, ROOT, SYNTHETIC, WEIGHTS  # noqa: E402

APP_WEIGHTS = ["baseline.pt", "augmented.pt", "cvae.pt", "runA_config.json", "runB_config.json", "cvae_config.json"]


def copytree(src, dst):
    if src.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=PROJECT)
    args = ap.parse_args()
    dest = args.dest.resolve()
    external = dest != PROJECT
    for need in [MANIFEST, WEIGHTS / "baseline.pt", WEIGHTS / "augmented.pt", WEIGHTS / "cvae.pt", RESULTS / "evaluation" / "metrics.json"]:
        if not need.exists():
            raise SystemExit(f"Missing {need}. Run the full pipeline (run_all.sh) first.")

    # ---------------- 01_Dataset
    d1 = dest / "01_Dataset"
    copytree(RAW, d1 / "raw")
    copytree(PROCESSED, d1 / "processed_32x32")
    shutil.copy(MANIFEST, d1 / "split_manifest.csv")
    if EXCLUSIONS.exists():
        shutil.copy(EXCLUSIONS, d1 / "exclusions.csv")
    for f in ["summary.md", "counts.csv", "per_image.csv", "exclusion_candidates.csv"]:
        src = RESULTS / "dataset_check" / f
        if src.exists():
            shutil.copy(src, d1 / f"dataset_check_{f}")
    rows = list(csv.DictReader(open(MANIFEST)))
    cnt = Counter((r["class"], r["split"]) for r in rows)
    splits = ["train", "val", "test", "excluded"]
    with open(d1 / "class_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "original_photos", *splits, "used"])
        for c in CLASSES:
            tot = sum(cnt[(c, s)] for s in splits)
            w.writerow([c, tot, *(cnt[(c, s)] for s in splits), tot - cnt[(c, "excluded")]])
        w.writerow(["total", len(rows), *(sum(cnt[(c, s)] for c in CLASSES) for s in splits),
                    len(rows) - sum(cnt[(c, "excluded")] for c in CLASSES)])
    notes = d1 / "CAPTURE_NOTES.md"
    if not notes.exists() and (PROJECT / "01_Dataset" / "CAPTURE_NOTES.md").exists():
        shutil.copy(PROJECT / "01_Dataset" / "CAPTURE_NOTES.md", notes)

    # ---------------- 02_Model_training
    d2 = dest / "02_Model_training"
    if external:
        d2.mkdir(parents=True, exist_ok=True)
        for f in (PROJECT / "02_Model_training").glob("*.py"):
            shutil.copy(f, d2 / f.name)
        for f in ["README.md", "requirements.txt"]:
            if (PROJECT / "02_Model_training" / f).exists():
                shutil.copy(PROJECT / "02_Model_training" / f, d2 / f)
        for f in ["run_all.sh", "make_submission.py"]:
            shutil.copy(PROJECT / f, dest / f)
    copytree(WEIGHTS, d2 / "weights")
    copytree(SYNTHETIC, d2 / "synthetic_images")

    # ---------------- 03_Results
    copytree(RESULTS, dest / "03_Results")

    # ---------------- 04_Demo_app
    d4 = dest / "04_Demo_app"
    (d4 / "weights").mkdir(parents=True, exist_ok=True)
    if external:
        for f in ["app.py", "README.md", "requirements.txt"]:
            if (PROJECT / "04_Demo_app" / f).exists():
                shutil.copy(PROJECT / "04_Demo_app" / f, d4 / f)
    shutil.copy(PROJECT / "02_Model_training" / "common.py", d4 / "common.py")   # identical preprocessing
    assert filecmp.cmp(PROJECT / "02_Model_training" / "common.py", d4 / "common.py", shallow=False)
    for f in APP_WEIGHTS:
        shutil.copy(WEIGHTS / f, d4 / "weights" / f)
    ex = d4 / "example_images"
    if ex.exists():
        shutil.rmtree(ex)
    ex.mkdir()
    test = [r for r in rows if r["split"] == "test"]
    for c in CLASSES:   # two REAL test photos per class (from different sessions when possible), downsized
        picked, sessions = [], set()
        for r in sorted((r for r in test if r["class"] == c), key=lambda r: r["filename"]):
            if r["session"] not in sessions or len(picked) < 1:
                picked.append(r)
                sessions.add(r["session"])
            if len(picked) == 2:
                break
        if len(picked) < 2:
            picked += [r for r in test if r["class"] == c and r not in picked][: 2 - len(picked)]
        for r in picked:
            from PIL import Image
            img = Image.fromarray(load_rgb(RAW / c / r["filename"]))
            img.thumbnail((1024, 1024))
            img.save(ex / (Path(r["filename"]).stem + ".jpg"), quality=90)

    # ---------------- 05_Report
    d5 = dest / "05_Report"
    d5.mkdir(parents=True, exist_ok=True)
    src5 = ROOT / "05_Report"
    if src5.resolve() != d5.resolve():
        for f in ["report.md", "report.pdf"]:
            if (src5 / f).exists():
                shutil.copy(src5 / f, d5 / f)
    print(f"Submission folders written to {dest}")
    for d in sorted(dest.glob("0[1-5]_*")):
        n = sum(1 for _ in d.rglob("*") if _.is_file())
        print(f"  {d.name}: {n} files")


if __name__ == "__main__":
    main()
