"""Step 3: session-based 70/15/15 split, manifest, and processed 32x32 images.

Grouping (never by random image):
  * "session"       - every photo of a session goes to one split (all classes together).
  * "session_class" - every photo of one class from one session goes to one split
                      (a sheet / capture batch is never divided, but sessions are shared across splits).
  * "auto" (default) uses "session" if some assignment lands within SPLIT['max_deviation'] of
    70/15/15 overall; otherwise "session_class". The choice is written to results/split/split_info.json.

Excluded images (data/exclusions.csv) are kept in the manifest with split = "excluded".
Writes data/split_manifest.csv (filename,class,session,split) and data/processed/<split>/<class>/*.png.
"""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, PreprocessError, load_rgb, preprocess
from config import EXCLUSIONS, FILENAME_RE, IMG_EXTS, MANIFEST, PROCESSED, RAW, RESULTS, SPLIT

SPLITS = ("train", "val", "test")


def best_assignment(group_sizes, target, need_all_splits=True):
    """Exhaustively assign groups {name: size} to train/val/test; minimise squared deviation from target."""
    names = sorted(group_sizes, key=lambda g: (len(g), g))
    total = sum(group_sizes.values())
    best = None
    for combo in product(range(3), repeat=len(names)):
        if need_all_splits and set(combo) != {0, 1, 2}:
            continue
        sizes = np.zeros(3)
        for g, s in zip(names, combo):
            sizes[s] += group_sizes[g]
        frac = sizes / total
        score = float(((frac - np.array(target)) ** 2).sum())
        if best is None or score < best[0]:
            best = (score, dict(zip(names, (SPLITS[s] for s in combo))), frac)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["auto", "session", "session_class"], default=SPLIT["group"])
    args = ap.parse_args()

    excluded = {}
    if EXCLUSIONS.exists():
        with open(EXCLUSIONS, newline="") as f:
            excluded = {r["filename"]: r.get("reason", "") for r in csv.DictReader(f)}

    items = []   # (filename, class, session)
    for c in CLASSES:
        for f in sorted((RAW / c).iterdir()):
            if f.suffix.lower() not in IMG_EXTS:
                continue
            m = FILENAME_RE.match(f.name)
            if not m or m.group(2).lower() != c:
                raise SystemExit(f"Bad filename {f} (expected s<session>_{c}_<NN>.jpg). Rename or remove it.")
            items.append((f.name, c, f"s{m.group(1)}"))
    unknown = set(excluded) - {i[0] for i in items}
    if unknown:
        print(f"Warning: exclusions.csv lists files that do not exist: {sorted(unknown)}")
    kept = [i for i in items if i[0] not in excluded]
    target = SPLIT["target"]

    # ---- choose grouping
    mode = args.group
    info = {}
    if mode in ("auto", "session"):
        sess_sizes = Counter(s for _, _, s in kept)
        res = best_assignment(sess_sizes, target) if len(sess_sizes) >= 3 else None
        ok = res is not None and np.abs(res[2] - np.array(target)).max() <= SPLIT["max_deviation"]
        if res is not None:
            # every class must appear in every split
            per_cls_ok = all(any(c2 == c and res[1][s] == sp for _, c2, s in kept)
                             for c in CLASSES for sp in SPLITS)
            ok = ok and per_cls_ok
        info["session_level_option"] = None if res is None else dict(
            assignment=res[1], fractions=[round(x, 3) for x in res[2]])
        if mode == "session" or ok:
            if res is None:
                raise SystemExit("Need at least 3 sessions for a session-level split.")
            mode, assign = "session", {(c, s): res[1][s] for c in CLASSES for s in sess_sizes}
        else:
            mode = "session_class"
    if mode == "session_class":
        assign = {}
        for c in CLASSES:
            sizes = Counter(s for _, c2, s in kept if c2 == c)
            if len(sizes) < 3:
                raise SystemExit(f"Class {c} has photos from only {len(sizes)} session(s); need >= 3 to split by session.")
            _, a, _ = best_assignment(sizes, target)
            assign.update({(c, s): sp for s, sp in a.items()})
        per_session = defaultdict(set)
        for (c, s), sp in assign.items():
            per_session[s].add(sp)
        if all(len(v) == 1 for v in per_session.values()):
            mode = "session"   # every class ended up with the same session -> split mapping
    info["mode"] = mode
    info["assignment"] = {f"{c}/{s}": sp for (c, s), sp in sorted(assign.items())}

    # ---- manifest
    rows = [dict(filename=n, **{"class": c}, session=s,
                 split="excluded" if n in excluded else assign[(c, s)]) for n, c, s in items]
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "class", "session", "split"])
        w.writeheader()
        w.writerows(rows)

    # ---- processed images
    if PROCESSED.exists():
        shutil.rmtree(PROCESSED)
    failed = []
    for r in rows:
        if r["split"] == "excluded":
            continue
        try:
            out = preprocess(load_rgb(RAW / r["class"] / r["filename"]))
        except PreprocessError as e:
            failed.append(f"{r['filename']}: {e}")
            continue
        d = PROCESSED / r["split"] / r["class"]
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / (Path(r["filename"]).stem + ".png")), out)
    if failed:
        raise SystemExit("Preprocessing failed for (add them to data/exclusions.csv or retake):\n  " + "\n  ".join(failed))

    # ---- summary
    out_dir = RESULTS / "split"
    out_dir.mkdir(parents=True, exist_ok=True)
    cnt = Counter((r["class"], r["split"]) for r in rows)
    n_kept = len(kept)
    lines = [f"# Split summary (mode: {mode})", "",
             f"Original images: {len(items)}, excluded: {len(items) - n_kept}, used: {n_kept}", "",
             "| class | train | val | test | excluded | total used |", "|---|---|---|---|---|---|"]
    with open(out_dir / "split_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", *SPLITS, "excluded", "total_used"])
        for c in CLASSES:
            used = sum(cnt[(c, s)] for s in SPLITS)
            w.writerow([c, *(cnt[(c, s)] for s in SPLITS), cnt[(c, "excluded")], used])
            lines.append(f"| {c} | " + " | ".join(str(cnt[(c, s)]) for s in SPLITS) + f" | {cnt[(c, 'excluded')]} | {used} |")
        tot = [sum(cnt[(c, s)] for c in CLASSES) for s in SPLITS]
        w.writerow(["total", *tot, len(items) - n_kept, n_kept])
    lines.append("| **total** | " + " | ".join(f"{t} ({t / n_kept:.0%})" for t in tot) + f" | {len(items) - n_kept} | {n_kept} |")
    lines += ["", "Session -> split assignment:", ""]
    by_split = defaultdict(list)
    for k, sp in info["assignment"].items():
        by_split[sp].append(k)
    lines += [f"- **{sp}**: {', '.join(sorted(by_split[sp]))}" for sp in SPLITS]
    info["counts"] = {c: {s: cnt[(c, s)] for s in (*SPLITS, "excluded")} for c in CLASSES}
    info["fractions"] = [round(t / n_kept, 3) for t in tot]
    (out_dir / "split_summary.md").write_text("\n".join(lines) + "\n")
    (out_dir / "split_info.json").write_text(json.dumps(info, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
