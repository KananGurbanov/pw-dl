"""Step 1: dataset check. Counts, naming, unreadable files, blur, near-duplicates, preprocessing problems.

Writes results/dataset_check/:
  per_image.csv, counts.csv, summary.md, exclusion_candidates.csv, and contact sheets of flagged images.
Nothing is excluded automatically: review the candidates and copy the confirmed ones into
data/exclusions.csv (columns: filename,reason), which step3_split.py reads.
"""
import csv
import hashlib
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np

from common import CLASSES, PreprocessError, load_rgb, preprocess
from config import FILENAME_RE, IMG_EXTS, MAX_ORIGINAL_IMAGES, RAW, RESULTS
from viz import image_grid, thumb

OUT = RESULTS / "dataset_check"
BLUR_REL = 0.35        # flag if sharpness < 35% of the median of its session
DUP_HASH = 0.10        # normalised hamming distance of the whole-photo gradient hash
DUP_CROP = 0.02        # mean |diff| of the 32x32 crops (0..1); different drawings are usually > 0.03


def dhash(gray, n=16):
    small = cv2.resize(gray, (n + 1, n), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        raise SystemExit(f"{RAW} does not exist. Put the photos in data/raw/<class>/sX_<class>_NN.jpg")

    rows, crops, hashes, thumbs, problems = [], {}, {}, {}, []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        if d.name not in CLASSES:
            problems.append(f"Unknown class folder `{d.name}` (expected one of {CLASSES}) - ignored.")
            continue
        for f in sorted(d.iterdir()):
            if f.name.startswith("."):
                continue
            r = dict(filename=f.name, class_folder=d.name, session="", name_ok=False, readable=False,
                     md5="", width="", height="", preprocess_error="", blur_score="", ink_fraction="",
                     n_components="", n_big_components="", touches_border="", bbox_aspect="")
            m = FILENAME_RE.match(f.name)
            if f.suffix.lower() not in IMG_EXTS:
                r["preprocess_error"] = f"unsupported extension {f.suffix}"
                rows.append(r)
                continue
            if m:
                r["session"] = f"s{m.group(1)}"
                r["name_ok"] = m.group(2).lower() == d.name
            r["md5"] = hashlib.md5(f.read_bytes()).hexdigest()
            try:
                rgb = load_rgb(f)
                r.update(readable=True, height=rgb.shape[0], width=rgb.shape[1])
            except Exception as e:  # corrupted / unsupported file
                r["preprocess_error"] = f"unreadable: {e}"
                rows.append(r)
                continue
            try:
                out, dbg = preprocess(rgb, return_debug=True)
                small = dbg["small"]
                gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
                x0, y0, x1, y1 = dbg["bbox"]
                pad = 10
                roi = gray[max(0, y0 - pad): y1 + pad, max(0, x0 - pad): x1 + pad]
                r.update(blur_score=round(float(cv2.Laplacian(roi, cv2.CV_64F).var()), 1),
                         ink_fraction=round(dbg["ink_fraction"], 4), n_components=dbg["n_components"],
                         n_big_components=dbg["n_big_components"], touches_border=dbg["touches_border"],
                         bbox_aspect=round(dbg["bbox_aspect"], 2))
                crops[f.name] = out.astype(np.float32) / 255
                hashes[f.name] = dhash(gray)
            except PreprocessError as e:
                r["preprocess_error"] = str(e)
            thumbs[f.name] = thumb(rgb)
            rows.append(r)

    if not rows:
        raise SystemExit(f"No images found under {RAW}")

    # ---- blur: relative to the median sharpness of the same session (lighting/camera differ per session)
    by_session = defaultdict(list)
    for r in rows:
        if r["blur_score"] != "":
            by_session[r["session"]].append(r["blur_score"])
    med = {s: float(np.median(v)) for s, v in by_session.items()}

    # ---- near-duplicates within a class: whole photo looks alike AND the drawing crop is almost identical
    dup_pairs = []
    by_class = defaultdict(list)
    for r in rows:
        if r["filename"] in crops:
            by_class[r["class_folder"]].append(r["filename"])
    md5_seen = {}
    for r in rows:
        if r["md5"]:
            if r["md5"] in md5_seen:
                dup_pairs.append((md5_seen[r["md5"]], r["filename"], 0.0, 0.0, "identical file"))
            md5_seen.setdefault(r["md5"], r["filename"])
    similar = []
    for c, names in by_class.items():
        for a, b in combinations(names, 2):
            hd = float((hashes[a] != hashes[b]).mean())
            mad = float(np.abs(crops[a] - crops[b]).mean())
            similar.append((a, b, hd, mad))
            if hd <= DUP_HASH and mad <= DUP_CROP:
                dup_pairs.append((a, b, hd, mad, "near-duplicate photo"))
    similar.sort(key=lambda t: t[3] + t[2])

    # ---- per-image flags -> exclusion candidates
    candidates = []
    for r in rows:
        reasons = []
        if not r["name_ok"]:
            reasons.append("filename does not match sX_<class>_NN pattern / class folder")
        if r["preprocess_error"]:
            reasons.append("preprocessing failed: " + r["preprocess_error"])
        if r["blur_score"] != "" and r["blur_score"] < BLUR_REL * med[r["session"]]:
            reasons.append(f"blurry (sharpness {r['blur_score']} vs session median {med[r['session']]:.0f})")
        if r["n_big_components"] != "" and r["n_big_components"] >= 3:
            reasons.append(f"{r['n_big_components']} large separate marks (more than one symbol / text?)")
        if r["touches_border"] is True:
            reasons.append("drawing touches the photo edge (cut off?)")
        if r["bbox_aspect"] != "" and r["bbox_aspect"] > 2.0:
            reasons.append(f"very elongated drawing (aspect {r['bbox_aspect']})")
        for a, b, hd, mad, why in dup_pairs:
            if r["filename"] == b:      # keep the first of each pair, flag the second
                reasons.append(f"{why} of {a} (hash {hd:.2f}, crop diff {mad:.3f})")
        r["flags"] = "; ".join(reasons)
        if reasons:
            candidates.append((r["filename"], r["class_folder"], r["flags"]))

    # ---- write tables
    fields = list(rows[0].keys())
    with open(OUT / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "exclusion_candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "class", "reason"])
        w.writerows(candidates)

    sessions = sorted({r["session"] for r in rows if r["session"]}, key=lambda s: int(s[1:]))
    cnt = Counter((r["class_folder"], r["session"]) for r in rows)
    with open(OUT / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class"] + sessions + ["total"])
        for c in CLASSES:
            w.writerow([c] + [cnt[(c, s)] for s in sessions] + [sum(cnt[(c, s)] for s in sessions)])
        w.writerow(["total"] + [sum(cnt[(c, s)] for c in CLASSES) for s in sessions] + [len(rows)])

    # ---- contact sheets for a human to look at
    def sheet(names, titles, path, title):
        names = [n for n in names if n in thumbs]
        if names:
            image_grid([thumbs[n] for n in names], titles, ncols=6, path=OUT / path, suptitle=title, cell=2.2)

    flagged = [c[0] for c in candidates]
    sheet(flagged[:60], [f"{n}\n{next(c[2] for c in candidates if c[0] == n)[:38]}" for n in flagged[:60]],
          "flagged_images.png", "Exclusion candidates (review by eye)")
    blur_sorted = sorted((r for r in rows if r["blur_score"] != ""), key=lambda r: r["blur_score"] / med[r["session"]])
    sheet([r["filename"] for r in blur_sorted[:18]],
          [f"{r['filename']}\nsharp={r['blur_score']}" for r in blur_sorted[:18]],
          "least_sharp_18.png", "18 least sharp photos (relative to session)")
    pair_imgs, pair_titles = [], []
    for a, b, hd, mad in similar[:15]:
        pair_imgs += [thumbs[a], thumbs[b], (crops[a] * 255).astype(np.uint8), (crops[b] * 255).astype(np.uint8)]
        pair_titles += [a, b, f"hash {hd:.2f}", f"crop diff {mad:.3f}"]
    if pair_imgs:
        image_grid(pair_imgs, pair_titles, ncols=4, path=OUT / "most_similar_pairs.png",
                   suptitle="15 most similar same-class pairs (photo, photo, crop, crop)", cell=2.0)

    # ---- summary
    total = len(rows)
    per_class = Counter(r["class_folder"] for r in rows)
    lines = ["# Dataset check", "",
             f"- Total original images: **{total}** (limit {MAX_ORIGINAL_IMAGES}: {'OK' if total <= MAX_ORIGINAL_IMAGES else 'OVER LIMIT'})",
             "- Per class: " + ", ".join(f"{c} {per_class[c]}" for c in CLASSES),
             f"- Sessions found: {', '.join(sessions)}",
             f"- Unreadable / failed preprocessing: {sum(1 for r in rows if r['preprocess_error'])}",
             f"- Bad filenames: {sum(1 for r in rows if not r['name_ok'])}",
             f"- Near-duplicate pairs (hash <= {DUP_HASH}, crop diff <= {DUP_CROP}): {len(dup_pairs)}",
             f"- Exclusion candidates: **{len(candidates)}** (see exclusion_candidates.csv and flagged_images.png)",
             "", "## Counts (class x session)", "",
             "| class | " + " | ".join(sessions) + " | total |",
             "|---" * (len(sessions) + 2) + "|"]
    for c in CLASSES:
        lines.append(f"| {c} | " + " | ".join(str(cnt[(c, s)]) for s in sessions) + f" | {per_class[c]} |")
    lines.append("| total | " + " | ".join(str(sum(cnt[(c, s)] for c in CLASSES)) for s in sessions) + f" | {total} |")
    if problems:
        lines += ["", "## Problems", ""] + [f"- {p}" for p in problems]
    lines += ["", "## Exclusion candidates", "", "| file | reason |", "|---|---|"]
    lines += [f"| {n} | {why} |" for n, _, why in candidates] or ["| - | none |"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
