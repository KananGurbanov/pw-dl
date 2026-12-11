# Capture and annotation notes

## Sessions

All drawings were made and photographed indoors in an office, under normal office lighting, with a phone camera.

| session | date | who drew | paper | pens / markers | how it was photographed | drawings |
|---|---|---|---|---|---|---|
| s1 | early December 2026 (received 6 Dec) | Kanan | white / cream office paper | pink and teal markers, red and blue/violet ballpoint pens, grey pencil | one photo per drawing, cropped around the shape | 150 |
| s2 | 11 December 2026 | Sakina | white A4 office paper, 12 sheets, all four shapes mixed on every sheet | pink and teal markers, red and dark-blue ballpoint pens, grey pencil | one photo per sheet (12 photos), every drawing cut out as its own image | 221 imported (+ 7 not imported) |
| s3 | 11 December 2026 | Sakina | white A4 office paper, 2 sheets, all four shapes mixed | black ballpoint pen | one photo per sheet (2 photos), every drawing cut out | 23 imported (+ 4 not imported) |

Total: **394 original drawings** (limit 400).

## Variation we deliberately included
- stroke thickness: thin pencil and ballpoint lines up to thick marker strokes, some lines traced twice.
- drawing size and position: small and large shapes in different places on the page.
- rotation / camera angle: shapes drawn in different orientations (triangles pointing up, down, left and right; some squares drawn as diamonds); phone held roughly above the paper with small tilts.
- shape irregularities: wobbly lines, corners that do not quite meet, overshooting strokes, ovals of different proportions, thin and wide triangles, outline stars and crossing-line stars.
- colour: different ink colours on every sheet, so no colour belongs to one class.

## Labelling and cleaning
- Each image shows exactly one shape; the label is the folder name (`raw/<class>/`), the session is the filename prefix `sX_`.
- `data/import_log.csv` maps each file to its original name; for s2/s3 the original name `<class>_b<batch>_<sheet>_<NN>` records the sheet, which the split uses (one sheet = one split).
- 11 cut-outs that clearly did not show their class were not imported (`data/not_imported.csv`, with reasons): kites, trapezoids and irregular four-sided "squares", two almost flat-line "circles", one square with a stray pen mark. Borderline drawings that a person would still name correctly were kept.
- Exclusions after import and reasons: `exclusions.csv` (2 triangles drawn as three separate strokes that do not meet), decided after reviewing the `dataset_check_*` files.

## Files in this folder
- `raw/<class>/sX_<class>_NN.png` - original images (one drawing each)
- `sheet_photos/s2/`, `sheet_photos/s3/` - the 12 + 2 untouched phone photos of the s2/s3 sheets the drawings were cut from
- `processed_32x32/<split>/<class>/` - preprocessed model inputs
- `split_manifest.csv` - filename, class, session, sheet, split (`excluded` for removed images)
- `class_counts.csv` - per-class counts per split
- `dataset_check_*` - automatic quality check output
