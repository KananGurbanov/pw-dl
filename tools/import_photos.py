"""Copy phone photos into data/raw/<class>/ with the required names  s<session>_<class>_<NN>.jpg

Examples (run from the project root):
  .venv/bin/python tools/import_photos.py --session 1 --class circle ~/Downloads/session1_circles/
  .venv/bin/python tools/import_photos.py --session 3 --class star IMG_0412.HEIC IMG_0413.HEIC --dry-run

- Source files are never modified or deleted (copy only).
- JPEGs and PNGs are copied byte-for-byte (original kept, extension kept); HEIC/WEBP are converted to JPEG
  (quality 95) with the EXIF rotation applied.
- Numbering continues after the highest NN already in that class folder, in source filename order.
- Exact duplicates of photos already imported are skipped.
- Refuses to go over the 400-original-photo limit.
- Every import is logged in data/import_log.csv (new name <- original name), useful for the capture notes.
"""
import argparse
import csv
import datetime as dt
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_Model_training"))
from common import CLASSES, HEIC_SUPPORTED, load_rgb  # noqa: E402
from config import FILENAME_RE, MAX_ORIGINAL_IMAGES, RAW, ROOT  # noqa: E402

SRC_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
LOG = ROOT / "data" / "import_log.csv"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", type=int, required=True, help="capture session number (1, 2, ...)")
    ap.add_argument("--class", dest="cls", required=True, choices=CLASSES)
    ap.add_argument("sources", nargs="+", type=Path, help="image files and/or folders")
    ap.add_argument("--dry-run", action="store_true", help="only show what would happen")
    args = ap.parse_args()
    if args.session < 1:
        sys.exit("--session must be >= 1")

    files = []
    for s in args.sources:
        if s.is_dir():
            files += sorted(f for f in s.iterdir() if f.suffix.lower() in SRC_EXTS and not f.name.startswith("."))
        elif s.is_file() and s.suffix.lower() in SRC_EXTS:
            files.append(s)
        else:
            sys.exit(f"Not an image file or folder: {s}")
    if not files:
        sys.exit("No images found in the given sources.")
    if not HEIC_SUPPORTED and any(f.suffix.lower() in {".heic", ".heif"} for f in files):
        sys.exit("HEIC files found but pillow-heif is not installed: pip install pillow-heif")

    dest = RAW / args.cls
    existing = [f for c in CLASSES if (RAW / c).exists() for f in (RAW / c).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    known = {md5(f): f.name for f in existing}
    if LOG.exists():   # converted files (HEIC/WEBP) differ from their source, so also check source hashes
        for r in csv.DictReader(open(LOG)):
            if r.get("source_md5") and (RAW / r["class"] / r["new_name"]).exists():
                known.setdefault(r["source_md5"], r["new_name"])
    nums = [int(m.group(3)) for f in existing if (m := FILENAME_RE.match(f.name)) and m.group(2) == args.cls]
    nxt = max(nums, default=0) + 1

    plan, skipped = [], []
    for f in files:
        h = md5(f)
        if h in known:
            skipped.append(f"{f.name} (identical to {known[h]})")
            continue
        known[h] = f.name
        ext = ".png" if f.suffix.lower() == ".png" else ".jpg"
        plan.append((f, f"s{args.session}_{args.cls}_{nxt:02d}{ext}", h))
        nxt += 1

    total_after = len(existing) + len(plan)
    print(f"{len(plan)} to import into {dest}, {len(skipped)} skipped as duplicates. "
          f"Total originals after import: {total_after}/{MAX_ORIGINAL_IMAGES}")
    for s in skipped:
        print("  skip:", s)
    if total_after > MAX_ORIGINAL_IMAGES:
        sys.exit(f"ABORTED: this would exceed the {MAX_ORIGINAL_IMAGES}-photo limit. Import fewer photos.")
    for src, name, _ in plan[:5]:
        print(f"  {src.name} -> {name}")
    if len(plan) > 5:
        print(f"  ... ({len(plan) - 5} more)")
    if args.dry_run or not plan:
        return

    dest.mkdir(parents=True, exist_ok=True)
    new_log = not LOG.exists()
    with open(LOG, "a", newline="") as lf:
        w = csv.writer(lf)
        if new_log:
            w.writerow(["new_name", "class", "session", "original_name", "converted", "imported_at", "source_md5"])
        for src, name, h in plan:
            out = dest / name
            if out.exists():
                sys.exit(f"Refusing to overwrite {out}")
            converted = src.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            if converted:
                from PIL import Image
                Image.fromarray(load_rgb(src)).save(out, quality=95)
            else:
                shutil.copy2(src, out)
            w.writerow([name, args.cls, f"s{args.session}", src.name, converted, dt.datetime.now().isoformat(timespec="seconds"), h])
    print(f"Done. Log: {LOG}")


if __name__ == "__main__":
    main()
