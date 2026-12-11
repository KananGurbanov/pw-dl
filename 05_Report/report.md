# Hand-Drawn Shape Recognition with cVAE Augmentation

Introduction to Deep Learning - Course Project, Option 2. Group: Kanan, Sakina. December 2026.

## 1. Problem

We classify photos of a single hand-drawn shape into 4 classes (circle, square, triangle, star) and test whether synthetic images from a small class-conditional VAE (cVAE) improve a compact CNN on **unseen real drawings**. Two classifiers with identical architecture and training settings are compared: **Run A** is trained on real images only, and **Run B** on the same real images plus filtered cVAE samples. Both are evaluated once, after training, on the same untouched real test set. A Gradio app runs both models side by side.

## 2. Data design

**Collection.** We photographed **394 original drawings** (limit 400) in 3 capture sessions (s1, s2, s3). Every image shows exactly one shape and is labelled by its folder; the filename prefix `sX_` records the session and `data/import_log.csv` records the original cut-out name, including the sheet it came from. Session 1 drawings were photographed one per image; in sessions 2 and 3 we drew many shapes (all four classes mixed, several pens) on A4 sheets, photographed each sheet (12 + 2 photos) and cut out every drawing as its own image, so the 394 originals are individually drawn shapes.

All drawings were made and photographed indoors in an office under normal office lighting, with a phone camera (details in `01_Dataset/CAPTURE_NOTES.md`):

- **s1 (Kanan, 150 drawings):** white/cream office paper; pink and teal markers, red and blue/violet ballpoint pens, grey pencil; one photo per drawing.
- **s2 (Sakina, 221 drawings, 12 sheets):** white A4 paper with all four shapes mixed on each sheet; pink and teal markers, red and dark-blue ballpoint pens, grey pencil.
- **s3 (Sakina, 23 drawings, 2 sheets):** white A4 paper, all four shapes mixed; black ballpoint pen.

Within every session we varied size, position, orientation (triangles pointing in all directions, some squares drawn as diamonds), stroke thickness and proportions, and used every pen colour for every class, so colour cannot identify the class.

| class | s1 | s2 | s3 | total | excluded | used |
|---|---|---|---|---|---|---|
| circle | 40 | 61 | 7 | 108 | 0 | 108 |
| square | 36 | 53 | 3 | 92 | 0 | 92 |
| triangle | 37 | 57 | 7 | 101 | 2 | 99 |
| star | 37 | 50 | 6 | 93 | 0 | 93 |
| **total** | 150 | 221 | 23 | 394 | 2 | 392 |

**Cleaning.** An automatic check (`step1_check_dataset.py`) flagged unreadable files, wrong names, blurry photos (Laplacian variance inside the drawing's box below 35% of the session median), near-duplicates (similar whole-photo hash **and** near-identical 32x32 crop), several separate marks, and drawings cut off by the photo edge. We reviewed the candidates by eye and excluded **2** image(s):

- `s1_triangle_03.png`: drawn as three separate strokes; after preprocessing it reads as an open four-cornered shape, not a recognisable triangle
- `s2_triangle_45.png`: drawn as three separate strokes whose ends do not meet (same case as s1_triangle_03); not a closed triangle

Before import, we also left out **11** cut-outs that clearly did not show their class (listed with reasons in `data/not_imported.csv`; they are not counted in the totals above). Borderline drawings that a person would still call that shape (rectangles, mild ellipses, thin triangles, squares drawn as diamonds) were kept:

- `square_b2_01_03.png`: kite shape (two pairs of unequal sides), not a square
- `square_b2_04_02.png`: irregular four-sided shape, not a square
- `square_b2_04_17.png`: trapezoid, not a square
- `square_b2_09_09.png`: irregular four-sided shape, not a square
- `square_b3_01_01.png`: irregular four-sided shape, not a square
- `square_b3_01_05.png`: irregular four-sided shape (trapezoid-like), not a square
- `square_b3_01_10.png`: irregular four-sided shape, not a square
- `square_b3_02_10.png`: trapezoid, not a square
- `circle_b2_04_05.png`: extremely flat ellipse, reads as a line rather than a circle
- `circle_b2_04_18.png`: extremely flat ellipse, reads as a line rather than a circle
- `square_b2_01_14.png`: small square with a stray pen mark in the cut-out; preprocessing crops the mark together with the shape

**Split (before any augmentation or generation).** Target 70/15/15. Most drawings were drawn many to a page and cut out of a photo of the page (14 sheets); drawings on one sheet share paper, pen, light and photo, so **every sheet goes to exactly one split**, and session(s) without sheet information (s1) stay whole. The test set therefore contains only sheets the models never saw. Sheets were assigned by exhaustive search so that every class is as close as possible to the target: 70% / 15% / 15%:

| class | train | val | test |
|---|---|---|---|
| circle | 75 | 17 | 16 |
| square | 64 | 14 | 14 |
| triangle | 70 | 15 | 14 |
| star | 65 | 14 | 14 |

Assignment: **train**: s1, sheet b2-01, sheet b2-02, sheet b2-03, sheet b2-04, sheet b2-09, sheet b2-10, sheet b2-12, sheet b3-02; **val**: sheet b2-05, sheet b2-11, sheet b3-01; **test**: sheet b2-06, sheet b2-07, sheet b2-08.

**Preprocessing (one shared function for training and the app, `common.preprocess`).** Ink map (per-channel darkness relative to a paper colour estimated by a large morphological closing - robust to coloured sticky notes, coloured ink and uneven light) -> Otsu threshold with a floor (shape white, background black) -> remove specks and marks touching the photo edge -> bounding box + 10% margin -> pad to a square (no stretching) -> thin strokes thickened to ~1.5 output pixels -> resize to 32x32. More examples: `../03_Results/preprocessing/before_after_grid.png` and `all_processed_<class>.png`.

![preprocessing](../03_Results/preprocessing/before_after_compact.png)

## 3. Method

**Classifier (both runs).** `ShapeCNN`: 3 conv stages (32-32 / 64-64 / 128 filters, 3x3, BatchNorm, ReLU, max-pool) -> dropout -> FC 2048->128 -> dropout -> FC 128->4; 401,956 parameters, trained from scratch. Settings (identical for A and B):

| setting | value |
|---|---|
| epochs | 60 |
| batch_size | 64 |
| optimizer | Adam |
| lr | 0.001 |
| weight_decay | 0.0001 |
| lr_schedule | cosine |
| dropout | 0.3 |
| select_checkpoint_by | lowest val loss |
| aug_rotation_deg | 15 |
| aug_translate | 0.08 |
| aug_scale | (0.9, 1.1) |
| aug_brightness | (0.7, 1.3) |
| seeds | [42, 43, 44, 45, 46] (seed 42 = models in the app) |

Augmentations are applied on the fly to training images only (real and synthetic alike): rotation within ±15°, shift ±8%, scale (0.9, 1.1), stroke brightness x(0.7, 1.3). No flips or large rotations (a rotated triangle/star must stay plausible). Validation and test images are never augmented. The checkpoint with the lowest **real** validation loss is kept.

**cVAE.** Conv encoder (class given as 4 one-hot feature maps) -> z (16-d) -> deconv decoder conditioned on the one-hot class; 440,225 parameters. Loss = BCE + beta*KL with beta warmed up from 0 to 1.0 over 50 epochs; 400 epochs, Adam lr 0.001, batch 32. Trained on the **real training split only** (validation and test images are never loaded). Figures: `../03_Results/cvae/samples_grid.png`, `../03_Results/cvae/reconstructions.png`, `../03_Results/cvae/loss_curve.png`.

**Synthetic data.** For each class we sampled z ~ N(0, I) and accepted a sample only if (1) it is not empty, (2) the real-only baseline (Run A, seed 42) predicts the intended class with p >= 0.9, and (3) it is not a near-copy of a training image (mean abs. difference > 0.01). We aimed for 1 synthetic image per real training image (at most 10x as many candidates as needed):

| class | real train | candidates | auto-accepted | acceptance | rejected: wrong class / low conf. / empty / copy | removed by eye | **used** |
|---|---|---|---|---|---|---|---|
| circle | 75 | 133 | 75 | 56.4% | 27 / 31 / 0 / 0 | 35 | 40 |
| square | 64 | 284 | 64 | 22.5% | 151 / 69 / 0 / 0 | 18 | 46 |
| triangle | 70 | 344 | 70 | 20.3% | 152 / 122 / 0 / 0 | 60 | 10 |
| star | 65 | 75 | 65 | 86.7% | 4 / 6 / 0 / 0 | 49 | 16 |
| **total** | 274 | 836 | 274 | 32.8% | | 162 | 112 |

**Review by eye.** The confidence filter alone was not enough: Run A gives high 'star' confidence to many messy blobs, and most auto-accepted 'triangles' are open V-shaped strokes. As the assignment asks, we inspected every auto-accepted sample and removed the ones a person would not recognise as their class (`data/synthetic_manual_reject.csv`, one reason per image; grid of what was used: `../03_Results/cvae/used_in_runB_grid.png`).

Run A trains on 274 real images; Run B on the same 274 real + 112 synthetic images. Nothing else changes. See `../03_Results/cvae/accepted_grid.png` and `../03_Results/cvae/rejected_grid.png`.

![used in Run B](../03_Results/cvae/used_in_runB_grid.png)

## 4. Results (real test set)

Test set: 58 real images (circle 16, square 14, triangle 14, star 14); one image = 1.7 accuracy points. Primary seed 42:

| metric | Run A (real only) | Run B (real + cVAE) | B - A |
|---|---|---|---|
| accuracy | 0.966 | 0.948 | -0.017 |
| macro F1 | 0.966 | 0.949 | -0.017 |
| circle P / R / F1 | 1.00 / 0.94 / 0.97 | 1.00 / 0.88 / 0.93 | -0.03 (F1) |
| square P / R / F1 | 1.00 / 0.93 / 0.96 | 0.93 / 0.93 / 0.93 | -0.03 (F1) |
| triangle P / R / F1 | 0.88 / 1.00 / 0.93 | 0.88 / 1.00 / 0.93 | +0.00 (F1) |
| star P / R / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | +0.00 (F1) |
| selected epoch / val loss | 56 / 0.009 | 40 / 0.068 | |

Over 5 seeds (mean ± std, paired difference per seed):

| | Run A | Run B | B - A |
|---|---|---|---|
| accuracy | 0.959 ± 0.009 | 0.948 ± 0.017 | -0.010 ± 0.020 (B better 1, tie 1, A better 3) |
| macro F1 | 0.959 ± 0.010 | 0.949 ± 0.017 | -0.010 ± 0.020 (B better 1, tie 1, A better 3) |

McNemar exact test (seed 42): 2 test images only A got right, 1 only B got right, p = 1.000.

![confusion](../03_Results/evaluation/confusion_matrices.png)

![curves](../03_Results/evaluation/curves_A_vs_B.png)

## 5. Error analysis

Run A makes 2 error(s), Run B 3. Most frequent confusions (true -> predicted): A: square -> triangle (1), circle -> triangle (1); B: square -> triangle (1), circle -> triangle (1), circle -> square (1). Figures: `../03_Results/evaluation/errors_A.png`, `../03_Results/evaluation/errors_B.png`, `../03_Results/evaluation/disagreements.png`, `../03_Results/evaluation/correct_examples.png` (each shows the photo, the 32x32 model input and both predictions).

Across all 5 seeds of both runs (10 models) there are 27 test mistakes: Run A seed 42: `s2_circle_67.png` circle -> triangle (1.00); Run A seed 42: `s2_square_57.png` square -> triangle (0.91); Run B seed 42: `s2_circle_67.png` circle -> triangle (1.00); Run B seed 42: `s2_circle_68.png` circle -> square (0.63); Run B seed 42: `s2_square_56.png` square -> triangle (0.67); Run A seed 43: `s2_circle_67.png` circle -> triangle (1.00); Run A seed 43: `s2_square_57.png` square -> triangle (0.83); Run B seed 43: `s2_circle_67.png` circle -> triangle (1.00); Run B seed 43: `s2_square_57.png` square -> triangle (0.80); Run A seed 44: `s2_circle_67.png` circle -> triangle (0.99); Run A seed 44: `s2_square_56.png` square -> triangle (0.48); Run A seed 44: `s2_square_57.png` square -> triangle (0.76); Run B seed 44: `s2_circle_67.png` circle -> triangle (0.98); Run B seed 44: `s2_square_57.png` square -> triangle (0.57); Run A seed 45: `s2_circle_67.png` circle -> triangle (0.99); Run A seed 45: `s2_square_57.png` square -> triangle (0.87); Run B seed 45: `s2_circle_67.png` circle -> triangle (0.97); Run B seed 45: `s2_square_56.png` square -> triangle (0.49); Run B seed 45: `s2_square_57.png` square -> triangle (0.93); Run B seed 45: `s2_triangle_68.png` triangle -> star (0.78); Run A seed 46: `s2_circle_67.png` circle -> triangle (1.00); Run A seed 46: `s2_square_56.png` square -> triangle (0.39); Run A seed 46: `s2_square_57.png` square -> triangle (0.62); Run B seed 46: `s2_circle_67.png` circle -> triangle (0.99); Run B seed 46: `s2_circle_79.png` circle -> square (0.55); Run B seed 46: `s2_square_56.png` square -> triangle (0.67); Run B seed 46: `s2_square_57.png` square -> triangle (0.86) (`../03_Results/evaluation/errors_all_seeds.png`).

![errors all seeds](../03_Results/evaluation/errors_all_seeds.png)

**Stress test (analysis only, not used for any decision).** Because the test set has very few errors, we rotated every test photo by angles larger than the training augmentation (+-15 deg) and preprocessed it again, as if the paper were turned:

| rotation | 0 deg | 15 deg | 30 deg | 45 deg | 90 deg | 180 deg |
|---|---|---|---|---|---|---|
| Run A | 97% | 90% | 90% | 90% | 98% | 97% |
| Run B | 95% | 88% | 72% | 67% | 97% | 93% |

![stress](../03_Results/evaluation/stress_rotation.png)

**What goes wrong and why.** The real test errors come from only six drawings, and the same few drawings fail in almost every model, so the errors are about the drawings, not about random training noise:

1. **`s2_circle_67` - a very flat ellipse predicted as triangle (all 10 models, confidence 0.97-1.00).** Its width is about 3x its height. After the square padding it becomes a thin diagonal band in the middle of the 32x32 input, and the most similar training shapes are the flat, sliver-like triangles; almost all training circles are round or only slightly oval. This is a borderline drawing we decided to keep (section 2), and it shows where the class boundary of "circle" really is for the model.
2. **`s2_square_57` - a strongly skewed square (a parallelogram / rhombus) predicted as triangle (9 of 10 models).** Two of its corners are very sharp, so at 32x32 the shape looks like two thin triangles joined along a diagonal. Skewed squares are rare in training (most squares are near-rectangular).
3. **`s2_square_56` - a small square drawn as a diamond (tilted about 45 deg), predicted as triangle by 5 models, always with low confidence (0.39-0.67).** The right corner has a small stroke overshoot, which looks like a corner of a triangle; diamonds were rare in training.
4. **`s2_circle_68` and `s2_circle_79` - tall / flat ovals, only Run B gets them wrong (circle -> square, 0.55-0.63).** Run A classifies both correctly (0.88 and 0.97). The difference is caused by the synthetic data: many accepted cVAE "circles" and "squares" are both lumpy rounded rings (section 3), so Run B's boundary between circle and square is blurrier.
5. **`s2_triangle_68` - a very thin needle triangle, predicted as star by one Run B model (0.78).** The two long sides almost touch and cross at the tip, which at 32x32 looks like a star point.

**Stress test.** At 30-45 deg, Run A stays at 90%, but Run B drops to 72% / 67%: Run B calls **10 of the 14 tilted test squares "circle"**, Run A only 1. Our training data now contains some diamonds (batch 2), so Run A learned that a tilted four-cornered shape is still a square; the synthetic squares are all upright and blurry with rounded corners, and the synthetic circles include many slightly four-cornered rings, which most likely pushes rotated squares toward "circle" in Run B (our interpretation; we did not test it separately). Rotations of 90 and 180 deg are harmless for both runs (97-98%), because squares and stars look the same after a quarter/half turn and triangles were drawn pointing in many directions.

**Hardest correct predictions** (Run A, lowest confidence; `correct_examples.png`): `s2_square_56` (the diamond above, 0.76), `s2_circle_68` (tall oval, 0.88) and `s2_triangle_68` (needle triangle, 0.96) - the same unusual proportions where the other models fail.

**How to make it more robust:** more drawings with extreme proportions (flat ellipses, skewed squares, needle triangles) and more tilted squares; a larger rotation augmentation for circles and squares (their label does not change under rotation - we kept +-15 deg for both runs, as the project asks for small rotations); for the cVAE, more training data per class or a stricter filter so that ambiguous rounded "squares" and lumpy "circles" are not added; and in the app, the existing warning when confidence is below 0.6 or the two models disagree, which flags exactly cases 3 and 4.

## 6. Discussion: did the generated data help?

On this test set the cVAE data had **no measurable effect**: the mean paired accuracy difference over 5 seeds (-1.0 points) is smaller than one test image (1.7 points). With only 58 test images, a difference of one or two images is within run-to-run noise, which is why we report several seeds and a paired test rather than a single number.

Factors that limit how much the synthetic images can add: the cVAE learns only from the same 274 training images, so it mostly re-mixes styles already present; its samples are blurrier than real 32x32 inputs; and the confidence filter keeps exactly the samples the baseline already finds easy, so they carry little new information near the decision boundary (a selection bias toward 'typical' shapes). The filter does keep obviously wrong samples (e.g. round 'squares') out of the training data.

This matches the grids and the error sheets. The cVAE learns circles and upright squares reasonably well, but most of its "triangles" are open V-shapes or four-cornered shapes and most "stars" are blobs; the confidence filter (Run A >= 0.9) still accepted 274 samples, but after our review by eye only 112 were usable (circle 40, square 46, triangle 10, star 16; rejected ones listed in `data/synthetic_manual_reject.csv`). So Run B got little new information for triangles and stars, and its extra circles/squares are blurrier and more rounded than real drawings. This explains the two errors that only Run B makes (ovals -> square) and its much worse result on tilted squares in the stress test. Overall the synthetic data did not help and, if anything, made the model slightly less robust - but the difference on the real test set is within noise (p = 1.0).

**The data split matters more than the cVAE.** Before adding batches 2 and 3 we trained on session 1 only and tested on a random 15% of the same session: both runs reached 98.3%. The same session-1 models (seed 42, Run A and Run B alike) scored only 89% (227 / 255) on the new batches 2 and 3, i.e. on new sheets, pens and lighting. The current models, trained on all three sessions and tested on whole unseen sheets, reach 96% / 95%. A random split inside one session overestimated accuracy; testing on unseen sheets is the honest number.

## 7. Limitations

- Small test set (58 images): per-class scores move by several points per image.
- Test sheets are unseen, but all sessions were drawn by us with similar pens and paper within a few days, so photos taken in very different conditions (other people, other cameras, heavy shadows) may still be harder.
- The synthetic filter uses Run A, so Run B's extra data depends on the baseline (documented, applied before any test evaluation).
- Fixed 32x32 input loses detail; a strongly perspective-distorted photo or a shape with extra marks may be preprocessed badly.
- Only four classes; anything else (e.g. a heart) is forced into one of them - the app warns when confidence is low.

## 8. Reproducibility

`bash run_all.sh` reruns everything (steps 1-8 + make_submission). All settings are in `02_Model_training/config.py` and are saved with the weights (`*_config.json`). Seeds [42, 43, 44, 45, 46]; PyTorch 2.15.0+cpu; trained on cpu. Every script runs on a free Colab T4 in a few minutes.

## 9. Individual contributions

- **Kanan:** drew and photographed session 1 (150 drawings); wrote the preprocessing, the data split and the training code for the CNN (Run A / Run B) and the cVAE; ran the experiments over 5 seeds; built the Gradio app.
- **Sakina:** drew and photographed sessions 2 and 3 (14 sheets, 244 drawings) and cut out the individual drawings; checked the dataset (exclusions, borderline drawings); wrote the evaluation and error analysis and the discussion part of the report.
- **Both:** decided which drawings to exclude, reviewed the generated images by eye, looked through the error sheets together and wrote and proofread the final report.
