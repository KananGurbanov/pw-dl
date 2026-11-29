# Capture plan (read before taking photos)

## How many photos

**Target: 90 photos per class = 360 total.** That leaves 40 spare under the 400-photo cap for retakes:
blurry or excluded photos still count as captured, so don't plan for exactly 400.

Shoot the sessions in **unequal sizes**. The split puts whole sessions into train/val/test, so the session sizes
decide the split ratio:

| per class | s1 | s2 | s3 | s4 | total |
|---|---|---|---|---|---|
| photos | 32 | 32 | 13 | 13 | 90 |
| goes to | train | train | val | test | |

With 4 classes that is 128 / 128 / 52 / 52, a **71 / 14 / 14** split where every test photo comes from a session the
model never saw (checked with the split script). If all four sessions were the same size (e.g. 25 each), the best
whole-session split would be 50/25/25, and the script would fall back to the weaker per-(session, class) split.
A few photos more or less per session is fine.

## Rules that protect the grade

- **One shape per photo.** No other drawings, text or marks in the frame (one shape per sheet / sticky note is easiest).
- **Every photo is a new drawing.** Never photograph the same drawing twice: that counts as a near-duplicate and leaks
  between splits.
- **All four classes in every session, with the same mix of papers and pens.** Don't put e.g. all stars on yellow
  notes or all circles in blue pen. The model would learn the paper/pen instead of the shape (a "shortcut").
- **Vary things *within* each session**: paper (white / yellow / green sticky notes), pen vs marker, stroke thickness,
  drawing size, small rotation, camera angle, distance, light. Sessions should also differ from each other (different
  day, room/lighting, phone, or who draws) so the test session is a fair "new conditions" check.
- Keep shapes recognisable: closed or nearly closed outlines, five-point stars, roughly square squares. Small
  wobbles, open corners and overlapping stroke ends are good realistic variation; ambiguous ones get excluded.

## Taking each photo

- Whole shape inside the frame with some margin; nothing cut off by the edge.
- Phone roughly above the paper (a slight tilt is fine). No flash glare, and no strong shadow of the phone or hand over the drawing.
- A bit of table around the paper is OK; the preprocessing ignores it.

## After each session

Copy the photos from the phone into a folder per class, then import them (renames to `sX_<class>_NN.jpg`, converts
HEIC, skips duplicates, enforces the 400 cap, logs original names in `data/import_log.csv`):

```bash
.venv/bin/python tools/import_photos.py --session 1 --class circle  path/to/s1_circles/
.venv/bin/python tools/import_photos.py --session 1 --class square  path/to/s1_squares/
# ... add --dry-run first to see what would happen
```

Then run the quality check and look at the contact sheets in `results/dataset_check/`:

```bash
cd 02_Model_training && ../.venv/bin/python step1_check_dataset.py
```

Fill in `CAPTURE_NOTES.md` (paper, pens, light, phone, who drew) while you still remember each session.
