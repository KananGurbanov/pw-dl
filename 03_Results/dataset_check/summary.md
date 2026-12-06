# Dataset check

- Total original images: **150** (limit 400: OK)
- Per class: circle 40, square 36, triangle 37, star 37
- Sessions found: s1
- Unreadable / failed preprocessing: 0
- Bad filenames: 0
- Near-duplicate pairs (hash <= 0.1, crop diff <= 0.02): 0
- Exclusion candidates: **29** (see exclusion_candidates.csv and flagged_images.png)

## Counts (class x session)

| class | s1 | total |
|---|---|---|
| circle | 40 | 40 |
| square | 36 | 36 |
| triangle | 37 | 37 |
| star | 37 | 37 |
| total | 150 | 150 |

## Exclusion candidates

| file | reason |
|---|---|
| s1_circle_10.png | blurry (sharpness 2.7 vs session median 11) |
| s1_circle_13.png | blurry (sharpness 3.4 vs session median 11) |
| s1_circle_14.png | blurry (sharpness 2.5 vs session median 11) |
| s1_circle_17.png | blurry (sharpness 3.3 vs session median 11) |
| s1_circle_18.png | blurry (sharpness 3.9 vs session median 11) |
| s1_circle_19.png | blurry (sharpness 3.0 vs session median 11) |
| s1_circle_36.png | very elongated drawing (aspect 2.79) |
| s1_square_10.png | blurry (sharpness 3.4 vs session median 11) |
| s1_square_11.png | blurry (sharpness 2.6 vs session median 11) |
| s1_square_15.png | blurry (sharpness 2.9 vs session median 11) |
| s1_square_36.png | blurry (sharpness 2.6 vs session median 11) |
| s1_star_09.png | 3 large separate marks (more than one symbol / text?) |
| s1_star_11.png | blurry (sharpness 2.4 vs session median 11) |
| s1_star_12.png | blurry (sharpness 3.5 vs session median 11) |
| s1_star_14.png | blurry (sharpness 1.9 vs session median 11) |
| s1_star_16.png | blurry (sharpness 3.2 vs session median 11) |
| s1_star_18.png | blurry (sharpness 3.8 vs session median 11) |
| s1_star_20.png | blurry (sharpness 3.0 vs session median 11) |
| s1_star_30.png | very elongated drawing (aspect 2.01) |
| s1_triangle_01.png | blurry (sharpness 3.3 vs session median 11) |
| s1_triangle_03.png | 3 large separate marks (more than one symbol / text?) |
| s1_triangle_08.png | very elongated drawing (aspect 2.35) |
| s1_triangle_11.png | blurry (sharpness 3.3 vs session median 11) |
| s1_triangle_14.png | blurry (sharpness 1.7 vs session median 11) |
| s1_triangle_17.png | blurry (sharpness 3.0 vs session median 11) |
| s1_triangle_18.png | blurry (sharpness 2.8 vs session median 11) |
| s1_triangle_19.png | blurry (sharpness 3.4 vs session median 11) |
| s1_triangle_20.png | blurry (sharpness 3.1 vs session median 11) |
| s1_triangle_37.png | very elongated drawing (aspect 2.42) |
