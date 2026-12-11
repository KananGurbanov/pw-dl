"""Step 8: draft the report (05_Report/report.md + report.pdf) with every number filled in from results/.

Sections that need human judgement are marked  > **TODO** ...  (capture details, qualitative error
explanations, individual contributions). Figures are referenced as ../03_Results/... (the submission layout).
The PDF is rendered with headless Chrome/Chromium if available.
A report.md you have edited by hand is never overwritten (new numbers go to report_generated.md);
after editing, re-render with:  python step8_make_report.py --pdf-only
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys

import torch

from common import CLASSES, CVAE, ShapeCNN
from config import CLS_CFG, CVAE_CFG, MANIFEST, RESULTS, ROOT, SEED, SEEDS, SPLIT, SYNTH_CFG, WEIGHTS

OUT = ROOT / "05_Report"
R = "../03_Results"


def load(p):
    return json.loads((RESULTS / p).read_text())


def pct(x):
    return f"{100 * x:.1f}%"


def verdict(m):
    s = m["seed_stats"]["diff_macro_f1"]
    acc = m["seed_stats"]["diff_accuracy"]
    one = 1 / m["test_size"]
    n = s["b_better"] + s["equal"] + s["a_better"]
    p = m["mcnemar"]["p_value"]
    if abs(acc["mean"]) < one:
        return ("had **no measurable effect**", f"the mean paired accuracy difference over {n} seeds "
                f"({100 * acc['mean']:+.1f} points) is smaller than one test image ({100 * one:.1f} points)")
    direction = "helped" if s["mean"] > 0 else "hurt"
    consistent = (s["b_better"] if direction == "helped" else s["a_better"]) >= max(1, n - 1)
    if p < 0.05 and consistent:
        return (f"**{direction}**", f"the difference is consistent across seeds "
                f"(B better in {s['b_better']}/{n}) and significant for the primary seed (McNemar p = {p:.3f})")
    return (f"made **a small difference that is not reliable** (direction: {direction})",
            f"B was better in {s['b_better']}/{n} seeds, A in {s['a_better']}/{n}, and the McNemar test for the "
            f"primary seed gives p = {p:.3f}")


def top_confusions(cm, k=3):
    pairs = [(cm[i][j], CLASSES[i], CLASSES[j]) for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j and cm[i][j]]
    pairs.sort(reverse=True)
    return ", ".join(f"{t} -> {p} ({n})" for n, t, p in pairs[:k]) or "none"


def main():
    m = load("evaluation/metrics.json")
    split = load("split/split_info.json")
    synth = load("cvae/synthetic_stats.json")
    rows = list(csv.DictReader(open(MANIFEST)))
    n_total = len(rows)
    excl = [r for r in rows if r["split"] == "excluded"]
    sessions = sorted({r["session"] for r in rows}, key=lambda s: int(s[1:]))
    by_cs = {(c, s): sum(1 for r in rows if r["class"] == c and r["session"] == s) for c in CLASSES for s in sessions}
    cfgA = json.loads((WEIGHTS / "runA_config.json").read_text())
    cfgB = json.loads((WEIGHTS / "runB_config.json").read_text())
    cv_cfg = json.loads((WEIGHTS / "cvae_config.json").read_text())
    excl_reasons = []
    excl_file = ROOT / "data" / "exclusions.csv"
    if excl_file.exists():
        excl_reasons = list(csv.DictReader(open(excl_file)))
    A, B = m["A"], m["B"]
    n_real = cfgB["data"]["train_real_per_class"]
    n_syn = cfgB["data"]["train_synthetic_per_class"]
    by_eye = cfgB["data"].get("synthetic_rejected_by_eye_per_class", {})
    v_word, v_why = verdict(m)
    ss = m["seed_stats"]

    L = []
    w = L.append
    w("# Hand-Drawn Shape Recognition with cVAE Augmentation")
    w("")
    w("Introduction to Deep Learning - Course Project, Option 2. Group: Kanan, Sakina. December 2026.")
    w("")
    w("## 1. Problem")
    w("")
    w(f"We classify photos of a single hand-drawn shape into {len(CLASSES)} classes ({', '.join(CLASSES)}) and test whether "
      "synthetic images from a small class-conditional VAE (cVAE) improve a compact CNN on **unseen real drawings**. "
      "Two classifiers with identical architecture and training settings are compared: **Run A** is trained on real "
      "images only, and **Run B** on the same real images plus filtered cVAE samples. Both are evaluated once, after "
      "training, on the same untouched real test set. A Gradio app runs both models side by side.")
    w("")
    w("## 2. Data design")
    w("")
    w(f"**Collection.** We photographed **{n_total} original drawings** (limit 400) "
      + (f"in a single capture session ({sessions[0]}). " if len(sessions) == 1 else
         f"in {len(sessions)} capture sessions ({', '.join(sessions)}). ")
      + "Every image shows exactly one shape and is labelled by its folder; the filename prefix `sX_` records the session"
      + (" and `data/import_log.csv` records the original cut-out name, including the sheet it came from." if split["mode"] == "sheet" else "."))
    w("")
    w("> **TODO (us):** describe each session in one line: paper (white / sticky notes), pens/markers, lighting, phone, "
      "who drew, and how much size/rotation/stroke variation we used.")
    w("")
    w("| class | " + " | ".join(sessions) + " | total | excluded | used |")
    w("|---" * (len(sessions) + 4) + "|")
    for c in CLASSES:
        tot = sum(by_cs[(c, s)] for s in sessions)
        ex = sum(1 for r in excl if r["class"] == c)
        w(f"| {c} | " + " | ".join(str(by_cs[(c, s)]) for s in sessions) + f" | {tot} | {ex} | {tot - ex} |")
    w(f"| **total** | " + " | ".join(str(sum(by_cs[(c, s)] for c in CLASSES)) for s in sessions)
      + f" | {n_total} | {len(excl)} | {n_total - len(excl)} |")
    w("")
    w(f"**Cleaning.** An automatic check (`step1_check_dataset.py`) flagged unreadable files, wrong names, blurry photos "
      "(Laplacian variance inside the drawing's box below 35% of the session median), near-duplicates (similar whole-photo "
      "hash **and** near-identical 32x32 crop), several separate marks, and drawings cut off by the photo edge. We reviewed "
      f"the candidates by eye and excluded **{len(excl)}** image(s)" + (":" if excl_reasons else "."))
    if excl_reasons:
        w("")
    for r in excl_reasons:
        w(f"- `{r['filename']}`: {r.get('reason', '')}")
    w("")
    ni_file = ROOT / "data" / "not_imported.csv"
    if ni_file.exists():
        ni = list(csv.DictReader(open(ni_file)))
        w(f"Before import, we also left out **{len(ni)}** cut-outs that clearly did not show their class (listed with "
          "reasons in `data/not_imported.csv`; they are not counted in the totals above). Borderline drawings that a person "
          "would still call that shape (rectangles, mild ellipses, thin triangles, squares drawn as diamonds) were kept:")
        w("")
        for r in ni:
            w(f"- `{r['original_name']}`: {r['reason']}")
        w("")
    fr = split["fractions"]
    if split["mode"] == "image":
        w(f"**Split (before any augmentation or generation).** Target {'/'.join(str(int(100 * t)) for t in SPLIT['target'])}. "
          "All drawings were made in one session, so keeping sessions apart (as the assignment suggests where feasible) "
          "was not possible. Instead we split **by drawing**: every image is a different physical drawing, exact and "
          "near-duplicates were checked and excluded first, and the remaining drawings were split per class at random "
          f"with a fixed seed ({split.get('seed')}), which keeps the classes balanced. No drawing appears in two splits. "
          f"Resulting split: {fr[0]:.0%} / {fr[1]:.0%} / {fr[2]:.0%}:")
    elif split["mode"] == "sheet":
        n_sheets = sum(1 for g in split["assignment"] if g.startswith("sheet"))
        whole = sorted(g for g in split["assignment"] if not g.startswith("sheet"))
        w(f"**Split (before any augmentation or generation).** Target {'/'.join(str(int(100 * t)) for t in SPLIT['target'])}. "
          f"Most drawings were drawn many to a page and cut out of a photo of the page ({n_sheets} sheets); drawings on one "
          "sheet share paper, pen, light and photo, so **every sheet goes to exactly one split**"
          + (f", and session(s) without sheet information ({', '.join(whole)}) stay whole" if whole else "")
          + ". The test set therefore contains only sheets the models never saw. Sheets were assigned by exhaustive "
          f"search so that every class is as close as possible to the target: {fr[0]:.0%} / {fr[1]:.0%} / {fr[2]:.0%}:")
    else:
        w(f"**Split (before any augmentation or generation).** Target {'/'.join(str(int(100 * t)) for t in SPLIT['target'])}. "
        "To prevent leakage we never split by random image. "
        + ("Whole capture sessions go to one split, so test drawings come from a session (paper, pen, lighting) the models never saw. "
           if split["mode"] == "session" else
           "With only a few sessions a whole-session split could not get close to 70/15/15, so each (session, class) group - one "
           "batch of drawings - goes to exactly one split. A drawing and its capture batch never appear in two splits, but "
           "the same session can contribute other classes to another split. ")
        + f"The split chosen by exhaustive search is {fr[0]:.0%} / {fr[1]:.0%} / {fr[2]:.0%}:")
    w("")
    w("| class | train | val | test |")
    w("|---|---|---|---|")
    for c in CLASSES:
        k = split["counts"][c]
        w(f"| {c} | {k['train']} | {k['val']} | {k['test']} |")
    w("")
    if "assignment" in split:
        w("Assignment: " + "; ".join(f"**{sp}**: " + ", ".join(sorted(g for g, s in split["assignment"].items() if s == sp))
                                   for sp in ["train", "val", "test"]) + ".")
    w("")
    w("**Preprocessing (one shared function for training and the app, `common.preprocess`).** Ink map (per-channel "
      "darkness relative to a paper colour estimated by a large morphological closing - robust to coloured sticky notes, "
      "coloured ink and uneven light) -> Otsu threshold with a floor (shape white, background black) -> remove specks and "
      "marks touching the photo edge -> bounding box + 10% margin -> pad to a square (no stretching) -> thin strokes "
      "thickened to ~1.5 output pixels -> resize to 32x32. "
      f"More examples: `{R}/preprocessing/before_after_grid.png` and `all_processed_<class>.png`.")
    w("")
    w(f"![preprocessing]({R}/preprocessing/before_after_compact.png)")
    w("")
    w("## 3. Method")
    w("")
    w(f"**Classifier (both runs).** `ShapeCNN`: 3 conv stages (32-32 / 64-64 / 128 filters, 3x3, BatchNorm, ReLU, max-pool) "
      f"-> dropout -> FC 2048->128 -> dropout -> FC 128->{len(CLASSES)}; {cfgA['n_params']:,} parameters, trained from "
      "scratch. Settings (identical for A and B):")
    w("")
    w("| setting | value |")
    w("|---|---|")
    for k, v in CLS_CFG.items():
        w(f"| {k} | {v} |")
    w(f"| seeds | {SEEDS} (seed {SEED} = models in the app) |")
    w("")
    w("Augmentations are applied on the fly to training images only (real and synthetic alike): rotation within "
      f"±{CLS_CFG['aug_rotation_deg']}°, shift ±{int(100 * CLS_CFG['aug_translate'])}%, scale {CLS_CFG['aug_scale']}, "
      f"stroke brightness x{CLS_CFG['aug_brightness']}. No flips or large rotations (a rotated triangle/star must stay "
      "plausible). Validation and test images are never augmented. The checkpoint with the lowest **real** validation "
      "loss is kept.")
    w("")
    w(f"**cVAE.** Conv encoder (class given as {len(CLASSES)} one-hot feature maps) -> z ({CVAE_CFG['z_dim']}-d) -> "
      f"deconv decoder conditioned on the one-hot class; {cv_cfg['n_params']:,} parameters. Loss = BCE + beta*KL with "
      f"beta warmed up from 0 to {CVAE_CFG['beta']} over {CVAE_CFG['kl_warmup_epochs']} epochs; {CVAE_CFG['epochs']} epochs, "
      f"Adam lr {CVAE_CFG['lr']}, batch {CVAE_CFG['batch_size']}. Trained on the **real training split only** "
      "(validation and test images are never loaded). "
      f"Figures: `{R}/cvae/samples_grid.png`, `{R}/cvae/reconstructions.png`, `{R}/cvae/loss_curve.png`.")
    w("")
    w(f"**Synthetic data.** For each class we sampled z ~ N(0, I) and accepted a sample only if (1) it is not empty, "
      f"(2) the real-only baseline (Run A, seed {SEED}) predicts the intended class with p >= {SYNTH_CFG['min_confidence']}, "
      f"and (3) it is not a near-copy of a training image (mean abs. difference > {SYNTH_CFG['near_copy_mad']}). "
      f"We aimed for {SYNTH_CFG['ratio']:g} synthetic image per real training image (at most "
      f"{SYNTH_CFG['max_candidates_factor']}x as many candidates as needed):")
    w("")
    w("| class | real train | candidates | auto-accepted | acceptance | rejected: wrong class / low conf. / empty / copy | removed by eye | **used** |")
    w("|---|---|---|---|---|---|---|---|")
    for c in CLASSES:
        s = synth["per_class"][c]
        r = s["rejected"]
        w(f"| {c} | {s['real_train']} | {s['candidates']} | {s['accepted']} | {pct(s['acceptance_rate'])} | "
          f"{r['wrong_class']} / {r['low_confidence']} / {r['empty']} / {r['near_copy']} | {by_eye.get(c, 0)} | {n_syn[c]} |")
    t = synth["total"]
    w(f"| **total** | {t['real_train']} | {t['candidates']} | {t['accepted']} | {pct(t['accepted'] / max(1, t['candidates']))} | "
      f"| {sum(by_eye.values())} | {sum(n_syn.values())} |")
    w("")
    w("**Review by eye.** The confidence filter alone was not enough: Run A gives high 'star' confidence to many "
      "messy blobs, and most auto-accepted 'triangles' are open V-shaped strokes. As the assignment asks, we inspected "
      "every auto-accepted sample and removed the ones a person would not recognise as their class "
      f"(`data/synthetic_manual_reject.csv`, one reason per image; grid of what was used: `{R}/cvae/used_in_runB_grid.png`).")
    w("")
    w(f"Run A trains on {sum(n_real.values())} real images; Run B on the same {sum(n_real.values())} real + "
      f"{sum(n_syn.values())} synthetic images. Nothing else changes. "
      f"See `{R}/cvae/accepted_grid.png` and `{R}/cvae/rejected_grid.png`.")
    w("")
    w(f"![used in Run B]({R}/cvae/used_in_runB_grid.png)")
    w("")
    w("## 4. Results (real test set)")
    w("")
    w(f"Test set: {m['test_size']} real images ({', '.join(f'{c} {n}' for c, n in m['test_per_class'].items())}); "
      f"one image = {100 / m['test_size']:.1f} accuracy points. Primary seed {SEED}:")
    w("")
    w("| metric | Run A (real only) | Run B (real + cVAE) | B - A |")
    w("|---|---|---|---|")
    w(f"| accuracy | {A['accuracy']:.3f} | {B['accuracy']:.3f} | {B['accuracy'] - A['accuracy']:+.3f} |")
    w(f"| macro F1 | {A['macro_f1']:.3f} | {B['macro_f1']:.3f} | {B['macro_f1'] - A['macro_f1']:+.3f} |")
    for c in CLASSES:
        a, b = A["per_class"][c], B["per_class"][c]
        w(f"| {c} P / R / F1 | {a['precision']:.2f} / {a['recall']:.2f} / {a['f1']:.2f} | "
          f"{b['precision']:.2f} / {b['recall']:.2f} / {b['f1']:.2f} | {b['f1'] - a['f1']:+.2f} (F1) |")
    w(f"| selected epoch / val loss | {m['best_epoch']['A']} / {m['val']['A']['loss']:.3f} | "
      f"{m['best_epoch']['B']} / {m['val']['B']['loss']:.3f} | |")
    w("")
    n = len([r for r in m["per_seed"] if "B_accuracy" in r])
    w(f"Over {n} seeds (mean ± std, paired difference per seed):")
    w("")
    w("| | Run A | Run B | B - A |")
    w("|---|---|---|---|")
    for k, lab in [("accuracy", "accuracy"), ("macro_f1", "macro F1")]:
        a, b, d = ss[f"A_{k}"], ss[f"B_{k}"], ss[f"diff_{k}"]
        w(f"| {lab} | {a['mean']:.3f} ± {a['std']:.3f} | {b['mean']:.3f} ± {b['std']:.3f} | "
          f"{d['mean']:+.3f} ± {d['std']:.3f} (B better {d['b_better']}, tie {d['equal']}, A better {d['a_better']}) |")
    mc = m["mcnemar"]
    w("")
    w(f"McNemar exact test (seed {SEED}): {mc['a_right_b_wrong']} test images only A got right, "
      f"{mc['a_wrong_b_right']} only B got right, p = {mc['p_value']:.3f}.")
    w("")
    w(f"![confusion]({R}/evaluation/confusion_matrices.png)")
    w("")
    w(f"![curves]({R}/evaluation/curves_A_vs_B.png)")
    w("")
    w("## 5. Error analysis")
    w("")
    w(f"Run A makes {m['n_errors']['A']} error(s), Run B {m['n_errors']['B']}. Most frequent confusions (true -> predicted): "
      f"A: {top_confusions(A['confusion'])}; B: {top_confusions(B['confusion'])}. "
      "Figures: " + ", ".join(f"`{R}/evaluation/{f}`" for f in ["errors_A.png", "errors_B.png", "disagreements.png",
                                                                   "correct_examples.png"]
                              if (RESULTS / "evaluation" / f).exists())
      + " (each shows the photo, the 32x32 model input and both predictions).")
    w("")
    se = m.get("seed_errors", [])
    if se:
        w(f"Across all {len(SEEDS)} seeds of both runs ({2 * len(SEEDS)} models) there are {len(se)} test mistakes: "
          + "; ".join(f"Run {e['run']} seed {e['seed']}: `{e['file']}` {e['true']} -> {e['pred']} ({e['conf']:.2f})" for e in se)
          + f" (`{R}/evaluation/errors_all_seeds.png`).")
        w("")
        w(f"![errors all seeds]({R}/evaluation/errors_all_seeds.png)")
        w("")
    st = m.get("stress_rotation", [])
    if st:
        w("**Stress test (analysis only, not used for any decision).** Because the test set has very few errors, we "
          "rotated every test photo by angles larger than the training augmentation (+-15 deg) and preprocessed it again, "
          "as if the paper were turned:")
        w("")
        w("| rotation | " + " | ".join(f"{r['angle']} deg" for r in st) + " |")
        w("|---" * (len(st) + 1) + "|")
        for run in "AB":
            w(f"| Run {run} | " + " | ".join(f"{r[f'{run}_accuracy']:.0%}" for r in st) + " |")
        w("")
        w(f"![stress]({R}/evaluation/stress_rotation.png)")
        w("")
    w("> **TODO (after looking at the error sheets):** for at least five examples, say why the model likely failed "
      "(e.g. open/overlapping strokes, rounded square corners, shadow or paper edge in the crop, very thin or faint pen, "
      "unusual proportions) and how to make it more robust (more varied drawings, better thresholding, test-time checks).")
    w("")
    w("## 6. Discussion: did the generated data help?")
    w("")
    w(f"On this test set the cVAE data {v_word}: {v_why}. With only {m['test_size']} test images, a difference of one or two "
      "images is within run-to-run noise, which is why we report several seeds and a paired test rather than a single number.")
    w("")
    w("Factors that limit how much the synthetic images can add: the cVAE learns only from the same "
      f"{sum(n_real.values())} training images, so it mostly re-mixes styles already present; its samples are blurrier "
      "than real 32x32 inputs; and the confidence filter keeps exactly the samples the baseline already finds easy, so they "
      "carry little new information near the decision boundary (a selection bias toward 'typical' shapes). The filter does "
      "keep obviously wrong samples (e.g. round 'squares') out of the training data.")
    w("")
    w("> **TODO (us):** one or two sentences connecting this to what we saw in the gallery and in the error sheets.")
    w("")
    w("## 7. Limitations")
    w("")
    w(f"- Small test set ({m['test_size']} images): per-class scores move by several points per image.")
    if split["mode"] == "image":
        w("- All drawings come from one session (same pens, paper and lighting in train and test), so the test score "
          "measures recognition of new drawings, not robustness to new capture conditions. New photos taken elsewhere "
          "(e.g. the instructor's) may be harder.")
    elif split["mode"] == "sheet":
        w("- Test sheets are unseen, but all sessions were drawn by us with similar pens and paper within a few days, so "
          "photos taken in very different conditions (other people, other cameras, heavy shadows) may still be harder.")
    else:
        w(f"- Split mode `{split['mode']}`" + ("" if split["mode"] == "session" else
          ": sessions are shared between splits for different classes, so pen/paper/lighting styles can leak across splits") + ".")
    w("- The synthetic filter uses Run A, so Run B's extra data depends on the baseline (documented, applied before any test evaluation).")
    w("- Fixed 32x32 input loses detail; a strongly perspective-distorted photo or a shape with extra marks may be preprocessed badly.")
    w("- Only four classes; anything else (e.g. a heart) is forced into one of them - the app warns when confidence is low.")
    w("")
    w("## 8. Reproducibility")
    w("")
    w(f"`bash run_all.sh` reruns everything (steps 1-8 + make_submission). All settings are in `02_Model_training/config.py` and are saved with "
      f"the weights (`*_config.json`). Seeds {SEEDS}; PyTorch {torch.__version__}; trained on {cfgA['device']}. "
      "Every script runs on a free Colab T4 in a few minutes.")
    w("")
    w("## 9. Individual contributions")
    w("")
    w("> **TODO (Kanan & Sakina):** who collected which sessions, who labelled/cleaned, who wrote and ran which part, "
      "who built the app and wrote the report.")
    w("")

    OUT.mkdir(parents=True, exist_ok=True)
    md = "\n".join(L)
    report, stamp = OUT / "report.md", OUT / ".report_generated.md5"
    edited = report.exists() and (not stamp.exists() or
                                  hashlib.md5(report.read_bytes()).hexdigest() != stamp.read_text().strip())
    if edited:   # never overwrite text we wrote by hand
        (OUT / "report_generated.md").write_text(md)
        print(f"report.md was edited by hand - NOT overwritten. New numbers are in {OUT / 'report_generated.md'}; "
              "merge them, then run: python step8_make_report.py --pdf-only")
    else:
        report.write_text(md)
        stamp.write_text(hashlib.md5(report.read_bytes()).hexdigest())
        print(f"Wrote {report}")
    render_pdf(report.read_text())


def render_pdf(md):
    try:
        import markdown
    except ImportError:
        print("`markdown` not installed - skipping PDF (pip install markdown)")
        return
    chrome = next((shutil.which(b) for b in ["chromium", "google-chrome-stable", "google-chrome", "chromium-browser"]
                   if shutil.which(b)), None)
    if not chrome:
        print("No Chrome/Chromium found - skipping PDF. Convert 05_Report/report.md yourself.")
        return
    body = markdown.markdown(md, extensions=["tables"])
    body = body.replace(f'src="{R}/', f'src="{RESULTS.resolve().as_uri()}/')
    css = ("body{font-family:sans-serif;font-size:10.5pt;line-height:1.35;margin:0 6mm}h1{font-size:17pt}"
           "h2{font-size:13pt;border-bottom:1px solid #ccc;margin-top:14px}table{border-collapse:collapse;margin:6px 0;"
           "font-size:9pt}td,th{border:1px solid #bbb;padding:2px 6px}img{max-width:100%;max-height:330px;display:block;"
           "margin:6px auto}blockquote{background:#fff6d6;border-left:4px solid #e0b000;margin:6px 0;padding:4px 8px}"
           "code{font-size:9pt}")
    html = OUT / "report.html"
    html.write_text(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>")
    pdf = OUT / "report.pdf"
    r = subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--print-to-pdf={pdf}", html.resolve().as_uri()], capture_output=True, text=True, timeout=120)
    html.unlink()
    print(f"Wrote {pdf}" if pdf.exists() else f"PDF rendering failed: {r.stderr[-500:]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-only", action="store_true", help="only re-render report.pdf from the (edited) report.md")
    if ap.parse_args().pdf_only:
        render_pdf((OUT / "report.md").read_text())
    else:
        sys.exit(main())
