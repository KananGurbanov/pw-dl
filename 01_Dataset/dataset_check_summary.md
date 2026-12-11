# Dataset check

- Total original images: **394** (limit 400: OK)
- Per class: circle 108, square 92, triangle 101, star 93
- Sessions found: s1, s2, s3
- Unreadable / failed preprocessing: 0
- Bad filenames: 0
- Near-duplicate pairs (hash <= 0.1, crop diff <= 0.02): 0
- Exclusion candidates: **60** (see exclusion_candidates.csv and flagged_images.png)

## Counts (class x session)

| class | s1 | s2 | s3 | total |
|---|---|---|---|---|
| circle | 40 | 61 | 7 | 108 |
| square | 36 | 53 | 3 | 92 |
| triangle | 37 | 57 | 7 | 101 |
| star | 37 | 50 | 6 | 93 |
| total | 150 | 221 | 23 | 394 |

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
| s2_circle_101.png | blurry (sharpness 1.6 vs session median 5) |
| s2_circle_42.png | very elongated drawing (aspect 2.03) |
| s2_circle_52.png | blurry (sharpness 1.7 vs session median 5) |
| s2_circle_58.png | blurry (sharpness 1.6 vs session median 5) |
| s2_circle_61.png | blurry (sharpness 1.7 vs session median 5) |
| s2_circle_67.png | very elongated drawing (aspect 2.16) |
| s2_circle_79.png | very elongated drawing (aspect 2.93) |
| s2_circle_84.png | very elongated drawing (aspect 2.21) |
| s2_circle_85.png | blurry (sharpness 1.3 vs session median 5); drawing touches the photo edge (cut off?) |
| s2_circle_98.png | blurry (sharpness 1.4 vs session median 5) |
| s3_circle_104.png | very elongated drawing (aspect 2.73) |
| s3_circle_107.png | very elongated drawing (aspect 2.64) |
| s3_circle_108.png | blurry (sharpness 11.9 vs session median 42) |
| s1_square_10.png | blurry (sharpness 3.4 vs session median 11) |
| s1_square_11.png | blurry (sharpness 2.6 vs session median 11) |
| s1_square_15.png | blurry (sharpness 2.9 vs session median 11) |
| s1_square_36.png | blurry (sharpness 2.6 vs session median 11) |
| s2_square_51.png | blurry (sharpness 1.7 vs session median 5) |
| s2_square_58.png | blurry (sharpness 1.5 vs session median 5) |
| s2_square_84.png | blurry (sharpness 1.5 vs session median 5) |
| s2_square_88.png | blurry (sharpness 1.7 vs session median 5) |
| s1_star_09.png | 3 large separate marks (more than one symbol / text?) |
| s1_star_11.png | blurry (sharpness 2.4 vs session median 11) |
| s1_star_12.png | blurry (sharpness 3.5 vs session median 11) |
| s1_star_14.png | blurry (sharpness 1.9 vs session median 11) |
| s1_star_16.png | blurry (sharpness 3.2 vs session median 11) |
| s1_star_18.png | blurry (sharpness 3.8 vs session median 11) |
| s1_star_20.png | blurry (sharpness 3.0 vs session median 11) |
| s1_star_30.png | very elongated drawing (aspect 2.01) |
| s2_star_56.png | blurry (sharpness 1.6 vs session median 5) |
| s2_star_75.png | blurry (sharpness 1.4 vs session median 5); drawing touches the photo edge (cut off?) |
| s2_star_82.png | blurry (sharpness 1.5 vs session median 5) |
| s2_star_87.png | drawing touches the photo edge (cut off?) |
| s3_star_90.png | blurry (sharpness 12.0 vs session median 42) |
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
| s2_triangle_45.png | 3 large separate marks (more than one symbol / text?) |
| s2_triangle_47.png | very elongated drawing (aspect 2.29) |
| s2_triangle_54.png | blurry (sharpness 1.6 vs session median 5) |
| s2_triangle_59.png | blurry (sharpness 1.4 vs session median 5) |
| s2_triangle_63.png | blurry (sharpness 1.6 vs session median 5) |
| s2_triangle_68.png | very elongated drawing (aspect 2.37) |
| s2_triangle_79.png | very elongated drawing (aspect 2.32) |
| s2_triangle_81.png | very elongated drawing (aspect 2.35) |
| s2_triangle_86.png | blurry (sharpness 1.7 vs session median 5) |
