# Capture and annotation notes

> **TODO (Kanan & Sakina):** fill in from memory - this cannot be derived from the files.

## Sessions

| session | date | who drew | paper (colour, type) | pens / markers | lighting | phone / camera | notes |
|---|---|---|---|---|---|---|---|
| s1 | | | | | | | |
| s2 | | | | | | | |
| s3 | | | | | | | |
| s4 | | | | | | | |

## Variation we deliberately included
- stroke thickness: 
- drawing size and position on the page: 
- rotation / camera angle: 
- shape irregularities (open corners, overlapping strokes, wobbly lines): 

## Labelling
- Each photo shows exactly one shape; the label is the folder name (`raw/<class>/`), the session is the filename prefix `sX_`.
- Exclusions and reasons: `exclusions.csv` (decided after reviewing `dataset_check_*` files).

## Files in this folder
- `raw/<class>/sX_<class>_NN.jpg` - original photos
- `processed_32x32/<split>/<class>/` - preprocessed model inputs
- `split_manifest.csv` - filename, class, session, split (`excluded` for removed images)
- `class_counts.csv` - per-class counts per split
- `dataset_check_*` - automatic quality check output
