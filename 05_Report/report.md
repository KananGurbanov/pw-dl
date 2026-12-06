# Hand-Drawn Shape Recognition with cVAE Augmentation

Introduction to Deep Learning - Course Project, Option 2. Group: Kanan, Sakina. December 2026.

## 1. Problem

We classify photos of a single hand-drawn shape into 4 classes (circle, square, triangle, star) and test whether synthetic images from a small class-conditional VAE (cVAE) improve a compact CNN on **unseen real drawings**. Two classifiers with identical architecture and training settings are compared: **Run A** is trained on real images only, and **Run B** on the same real images plus filtered cVAE samples. Both are evaluated once, after training, on the same untouched real test set. A Gradio app runs both models side by side.

## 2. Data design

**Collection.** We photographed **150 original drawings** (limit 400) in a single capture session (s1). Every image shows exactly one shape and is labelled by its folder; the filename prefix `sX_` records the session.

> **TODO (us):** describe each session in one line: paper (white / sticky notes), pens/markers, lighting, phone, who drew, and how much size/rotation/stroke variation we used.

| class | s1 | total | excluded | used |
|---|---|---|---|---|
| circle | 40 | 40 | 0 | 40 |
| square | 36 | 36 | 0 | 36 |
| triangle | 37 | 37 | 1 | 36 |
| star | 37 | 37 | 0 | 37 |
| **total** | 150 | 150 | 1 | 149 |

**Cleaning.** An automatic check (`step1_check_dataset.py`) flagged unreadable files, wrong names, blurry photos (Laplacian variance inside the drawing's box below 35% of the session median), near-duplicates (similar whole-photo hash **and** near-identical 32x32 crop), several separate marks, and drawings cut off by the photo edge. We reviewed the candidates by eye and excluded **1** image(s):

- `s1_triangle_03.png`: drawn as three separate strokes; after preprocessing it reads as an open four-cornered shape, not a recognisable triangle

**Split (before any augmentation or generation).** Target 70/15/15. All drawings were made in one session, so keeping sessions apart (as the assignment suggests where feasible) was not possible. Instead we split **by drawing**: every image is a different physical drawing, exact and near-duplicates were checked and excluded first, and the remaining drawings were split per class at random with a fixed seed (42), which keeps the classes balanced. No drawing appears in two splits. Resulting split: 70% / 15% / 15%:

| class | train | val | test |
|---|---|---|---|
| circle | 28 | 6 | 6 |
| square | 25 | 5 | 6 |
| triangle | 25 | 5 | 6 |
| star | 26 | 6 | 5 |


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
| circle | 28 | 77 | 28 | 36.4% | 28 / 21 / 0 / 0 | 7 | 21 |
| square | 25 | 43 | 25 | 58.1% | 7 / 11 / 0 / 0 | 13 | 12 |
| triangle | 25 | 250 | 9 | 3.6% | 167 / 73 / 1 / 0 | 8 | 1 |
| star | 26 | 31 | 26 | 83.9% | 3 / 2 / 0 / 0 | 17 | 9 |
| **total** | 104 | 401 | 88 | 21.9% | | 45 | 43 |

**Review by eye.** The confidence filter alone was not enough: Run A gives high 'star' confidence to many messy blobs, and most auto-accepted 'triangles' are open V-shaped strokes. As the assignment asks, we inspected every auto-accepted sample and removed the ones a person would not recognise as their class (`data/synthetic_manual_reject.csv`, one reason per image; grid of what was used: `../03_Results/cvae/used_in_runB_grid.png`).

Run A trains on 104 real images; Run B on the same 104 real + 43 synthetic images. Nothing else changes. See `../03_Results/cvae/accepted_grid.png` and `../03_Results/cvae/rejected_grid.png`.

![used in Run B](../03_Results/cvae/used_in_runB_grid.png)

## 4. Results (real test set)

Test set: 23 real images (circle 6, square 6, triangle 6, star 5); one image = 4.3 accuracy points. Primary seed 42:

| metric | Run A (real only) | Run B (real + cVAE) | B - A |
|---|---|---|---|
| accuracy | 1.000 | 0.957 | -0.043 |
| macro F1 | 1.000 | 0.953 | -0.047 |
| circle P / R / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | +0.00 (F1) |
| square P / R / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | +0.00 (F1) |
| triangle P / R / F1 | 1.00 / 1.00 / 1.00 | 0.86 / 1.00 / 0.92 | -0.08 (F1) |
| star P / R / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 0.80 / 0.89 | -0.11 (F1) |
| selected epoch / val loss | 38 / 0.007 | 41 / 0.013 | |

Over 5 seeds (mean ± std, paired difference per seed):

| | Run A | Run B | B - A |
|---|---|---|---|
| accuracy | 0.983 ± 0.024 | 0.983 ± 0.024 | +0.000 ± 0.031 (B better 1, tie 3, A better 1) |
| macro F1 | 0.981 ± 0.026 | 0.981 ± 0.026 | +0.000 ± 0.033 (B better 1, tie 3, A better 1) |

McNemar exact test (seed 42): 1 test images only A got right, 0 only B got right, p = 1.000.

![confusion](../03_Results/evaluation/confusion_matrices.png)

![curves](../03_Results/evaluation/curves_A_vs_B.png)

## 5. Error analysis

Run A makes 0 error(s), Run B 1. Most frequent confusions (true -> predicted): A: none; B: star -> triangle (1). Figures: `../03_Results/evaluation/errors_B.png`, `../03_Results/evaluation/disagreements.png`, `../03_Results/evaluation/correct_examples.png` (each shows the photo, the 32x32 model input and both predictions).

Across all 5 seeds of both runs (10 models) there are 4 test mistakes: Run B seed 42: `s1_star_24.png` star -> triangle (0.51); Run A seed 45: `s1_star_24.png` star -> triangle (0.71); Run B seed 45: `s1_star_24.png` star -> triangle (0.77); Run A seed 46: `s1_star_24.png` star -> triangle (0.56) (`../03_Results/evaluation/errors_all_seeds.png`).

![errors all seeds](../03_Results/evaluation/errors_all_seeds.png)

**Stress test (analysis only, not used for any decision).** Because the test set has very few errors, we rotated every test photo by angles larger than the training augmentation (+-15 deg) and preprocessed it again, as if the paper were turned:

| rotation | 0 deg | 15 deg | 30 deg | 45 deg | 90 deg | 180 deg |
|---|---|---|---|---|---|---|
| Run A | 100% | 96% | 74% | 70% | 100% | 100% |
| Run B | 96% | 96% | 74% | 74% | 96% | 100% |

![stress](../03_Results/evaluation/stress_rotation.png)

**What goes wrong and why.** Representative cases (real test errors, the hardest correct predictions, and the stress test):

1. **`s1_star_24` - star predicted as triangle (the only real test error, made by 4 of the 10 models, always with low confidence 0.51-0.77).** It is the only one of the 5 test stars drawn as an *outline* (the other four are crossing-line pentagrams), and its points are uneven, with a long, narrow bottom: the two lower points almost merge into one large wedge, so at 32x32 the shape is dominated by one triangle-like silhouette. Most training stars are also crossing-line pentagrams, so outline stars with uneven points are rare in training.
2. **Tilted squares -> circle (stress test, 30-45 deg; at 45 deg all 6 test squares fail).** Every training square is drawn nearly upright and augmentation rotates only +-15 deg, so the models never saw a "diamond". After rotation the corners sit at the top/bottom/left/right, like the extreme points of a circle, and the models answer "circle", often with confidence above 0.95. This is the biggest robustness gap we found: it affects the instructor's new images if anyone draws a tilted square.
3. **Rotated thin triangle -> star (stress test, 45 deg, confidence 0.50).** A very flat triangle (`s1_triangle_34`) becomes a thin diagonal sliver whose strokes cross near one corner, which looks like part of a star.
4. **Hardest correct predictions** (Run A, lowest confidence; `correct_examples.png`): a small, thin-pencil rectangle that is much wider than tall (`s1_square_33`, 0.98), a thick marker circle drawn twice so the stroke doubles at the bottom (`s1_circle_14`, 0.99) and a very flat sliver triangle (`s1_triangle_34`, 0.99). All are correct, but they are the unusual proportions/strokes where confidence starts to drop; the only image below 0.95 is the misclassified-by-others star `s1_star_24` (Run A seed 42: correct with 0.80).
5. **Rotations of 90 and 180 deg are harmless** (100% for Run A): squares and stars look the same after a quarter or half turn, and triangles were drawn pointing in many directions, so these orientations are already in the training data. The failure is specific to *intermediate* angles that no training drawing covers.

**How to make it more robust:** draw more varied data (tilted squares/diamonds, outline stars with uneven points, very flat triangles), photographed in other rooms and on other paper; or widen rotation augmentation for the classes where any rotation keeps the label (squares, circles) - we kept +-15 deg for both runs because the project rules ask for small rotations; at test time, the app already warns when confidence is below 0.6 or the two models disagree, which is exactly the situation of error 1.

## 6. Discussion: did the generated data help?

On this test set the cVAE data had **no measurable effect**: the mean paired accuracy difference over 5 seeds (+0.0 points) is smaller than one test image (4.3 points). With only 23 test images, a difference of one or two images is within run-to-run noise, which is why we report several seeds and a paired test rather than a single number.

Factors that limit how much the synthetic images can add: the cVAE learns only from the same 104 training images, so it mostly re-mixes styles already present; its samples are blurrier than real 32x32 inputs; and the confidence filter keeps exactly the samples the baseline already finds easy, so they carry little new information near the decision boundary (a selection bias toward 'typical' shapes). The filter does keep obviously wrong samples (e.g. round 'squares') out of the training data.

This matches what we saw in the grids. With about 26 training drawings per class the cVAE learns circles and upright squares reasonably, but its "triangles" are mostly open V-shaped strokes and its "stars" mostly blobs, and the confidence filter alone let many of these through (Run A gives high "star" confidence to messy blobs). After review by eye only 43 of the 88 auto-accepted samples were usable, and just **one** triangle, so Run B received almost no new information for the two classes that cause the errors (star vs triangle) and nothing at all for the real weakness, tilted squares, because the cVAE can only reproduce the upright squares it was trained on. For transparency: an earlier Run B that used all 88 auto-accepted samples (before the review by eye, which the assignment requires) scored 0.991 +- 0.019 mean accuracy over the same 5 seeds (vs 0.983 for Run A, i.e. one test image better in one seed) - also within noise, so the conclusion does not depend on the review step.

## 7. Limitations

- Small test set (23 images): per-class scores move by several points per image.
- All drawings come from one session (same pens, paper and lighting in train and test), so the test score measures recognition of new drawings, not robustness to new capture conditions. New photos taken elsewhere (e.g. the instructor's) may be harder.
- The synthetic filter uses Run A, so Run B's extra data depends on the baseline (documented, applied before any test evaluation).
- Fixed 32x32 input loses detail; a strongly perspective-distorted photo or a shape with extra marks may be preprocessed badly.
- Tilted squares (30-45 deg) are classified as circles (stress test, section 5): the training squares are all nearly upright.
- Only four classes; anything else (e.g. a heart) is forced into one of them - the app warns when confidence is low.

## 8. Reproducibility

`bash run_all.sh` reruns everything (steps 1-8 + make_submission). All settings are in `02_Model_training/config.py` and are saved with the weights (`*_config.json`). Seeds [42, 43, 44, 45, 46]; PyTorch 2.15.0+cpu; trained on cpu. Every script runs on a free Colab T4 in a few minutes.

## 9. Individual contributions

> **TODO (Kanan & Sakina):** who collected which sessions, who labelled/cleaned, who wrote and ran which part, who built the app and wrote the report.
