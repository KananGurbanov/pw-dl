"""Step 7: final evaluation on the untouched REAL test split (the only script that loads 'test').

Main comparison: Run A vs Run B with the primary seed (the models used in the app).
Robustness check: the same metrics for every seed in SEEDS, with mean +- std and paired differences.

Writes results/evaluation/: metrics.json, comparison_table.md/.csv, per_seed.csv, predictions_test.csv,
classification_report_{A,B}.txt, confusion_matrices.png, curves_A_vs_B.png, errors_{A,B}.png,
correct_examples.png, disagreements.png
"""
import csv
import json
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from common import CLASSES, ShapeCNN, load_rgb
from config import RAW, RESULTS, SEED, SEEDS, WEIGHTS
from data_utils import load_split
from viz import thumb

OUT = RESULTS / "evaluation"
NAMES = {"A": "Run A (real only)", "B": "Run B (real + cVAE)"}


def load_model(path):
    ck = torch.load(path, weights_only=False)
    m = ShapeCNN(len(CLASSES), ck["config"]["dropout"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


@torch.no_grad()
def predict(model, X):
    return torch.softmax(model(X), 1).numpy()


def metrics(y, p):
    pred = p.argmax(1)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
                per_class={c: dict(precision=prec[i], recall=rec[i], f1=f1[i], support=int(sup[i]))
                           for i, c in enumerate(CLASSES)},
                confusion=confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist())


def mcnemar_exact(correct_a, correct_b):
    b = int((correct_a & ~correct_b).sum())   # A right, B wrong
    c = int((~correct_a & correct_b).sum())   # A wrong, B right
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    return dict(a_right_b_wrong=b, a_wrong_b_right=c, p_value=p)


def example_sheet(items, path, title):
    """items: list of (filename, true_idx, probs_A, probs_B). Shows photo + model input + both predictions."""
    if not items:
        return
    n = len(items)
    fig, axes = plt.subplots(n, 2, figsize=(6.4, 2.2 * n), squeeze=False)
    for r, (fn, t, pa, pb, x) in enumerate(items):
        cls = CLASSES[t]
        axes[r, 0].imshow(thumb(load_rgb(RAW / cls / fn), 220))
        axes[r, 0].set_title(fn, fontsize=8)
        axes[r, 1].imshow(x, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].set_title(f"true: {cls}\nA: {CLASSES[pa.argmax()]} ({pa.max():.2f})   "
                             f"B: {CLASSES[pb.argmax()]} ({pb.max():.2f})", fontsize=8)
        for a in axes[r]:
            a.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (2.2 * n)))   # leave room for the title
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, files = load_split("test")
    y = y.numpy()
    print(f"Test set: {len(y)} real images " + str({c: int((y == i).sum()) for i, c in enumerate(CLASSES)}))

    # ---------------- primary models
    probs, ckpts, res = {}, {}, {}
    for run, fname in [("A", "baseline.pt"), ("B", "augmented.pt")]:
        m, ckpts[run] = load_model(WEIGHTS / fname)
        probs[run] = predict(m, X)
        res[run] = metrics(y, probs[run])
        (OUT / f"classification_report_{run}.txt").write_text(
            classification_report(y, probs[run].argmax(1), labels=range(len(CLASSES)), target_names=CLASSES,
                                  digits=3, zero_division=0))
    correct = {r: probs[r].argmax(1) == y for r in "AB"}
    mc = mcnemar_exact(correct["A"], correct["B"])

    # ---------------- all seeds
    per_seed = []
    for s in SEEDS:
        row = dict(seed=s)
        for run in "AB":
            path = WEIGHTS / f"run{run}_seed{s}.pt"
            if path.exists():
                mm = metrics(y, predict(load_model(path)[0], X))
                row[f"{run}_accuracy"], row[f"{run}_macro_f1"] = mm["accuracy"], mm["macro_f1"]
        per_seed.append(row)
    full = [r for r in per_seed if "A_accuracy" in r and "B_accuracy" in r]
    seed_stats = {}
    for k in ["A_accuracy", "B_accuracy", "A_macro_f1", "B_macro_f1"]:
        v = np.array([r[k] for r in full])
        seed_stats[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    for k in ["accuracy", "macro_f1"]:
        d = np.array([r[f"B_{k}"] - r[f"A_{k}"] for r in full])
        seed_stats[f"diff_{k}"] = dict(mean=float(d.mean()), std=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                                       b_better=int((d > 0).sum()), equal=int((d == 0).sum()), a_better=int((d < 0).sum()))
    with open(OUT / "per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "A_accuracy", "B_accuracy", "A_macro_f1", "B_macro_f1"])
        w.writeheader()
        w.writerows(per_seed)

    # ---------------- comparison table
    rows = [("Accuracy", res["A"]["accuracy"], res["B"]["accuracy"]),
            ("Macro F1", res["A"]["macro_f1"], res["B"]["macro_f1"])]
    for c in CLASSES:
        for k in ["precision", "recall", "f1"]:
            rows.append((f"{c} {k}", res["A"]["per_class"][c][k], res["B"]["per_class"][c][k]))
    with open(OUT / "comparison_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "run_A_real_only", "run_B_real_plus_cvae", "B_minus_A"])
        for name, a, b in rows:
            w.writerow([name, round(a, 4), round(b, 4), round(b - a, 4)])
    md = [f"Test set: {len(y)} real images. Primary seed {SEED}.", "",
          "| Metric | Run A (real only) | Run B (real + cVAE) | B - A |", "|---|---|---|---|"]
    md += [f"| {n} | {a:.3f} | {b:.3f} | {b - a:+.3f} |" for n, a, b in rows]
    md += ["", f"Over {len(full)} seeds ({', '.join(str(r['seed']) for r in full)}): ", "",
           "| | Run A | Run B | B - A (paired) |", "|---|---|---|---|"]
    for k, label in [("accuracy", "Accuracy"), ("macro_f1", "Macro F1")]:
        a, b, d = seed_stats[f"A_{k}"], seed_stats[f"B_{k}"], seed_stats[f"diff_{k}"]
        md.append(f"| {label} | {a['mean']:.3f} ± {a['std']:.3f} | {b['mean']:.3f} ± {b['std']:.3f} | "
                  f"{d['mean']:+.3f} ± {d['std']:.3f} (B better in {d['b_better']}, equal {d['equal']}, A better {d['a_better']}) |")
    md += ["", f"McNemar exact test (seed {SEED}): A right/B wrong = {mc['a_right_b_wrong']}, "
               f"A wrong/B right = {mc['a_wrong_b_right']}, p = {mc['p_value']:.3f}",
           f"One test image = {100 / len(y):.1f} accuracy points."]
    (OUT / "comparison_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ---------------- predictions
    with open(OUT / "predictions_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "true", "pred_A", "conf_A", "pred_B", "conf_B"])
        for i, fn in enumerate(files):
            w.writerow([fn, CLASSES[y[i]], CLASSES[probs["A"][i].argmax()], round(float(probs["A"][i].max()), 4),
                        CLASSES[probs["B"][i].argmax()], round(float(probs["B"][i].max()), 4)])

    # ---------------- confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, run in zip(axes, "AB"):
        cm = np.array(res[run]["confusion"])
        ax.imshow(cm, cmap="Blues")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{NAMES[run]}\nacc {res[run]['accuracy']:.3f}, macro-F1 {res[run]['macro_f1']:.3f}")
    fig.suptitle(f"Confusion matrices on the real test set (n={len(y)})")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=120); plt.close(fig)

    # ---------------- A vs B curves (primary seed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run, col in zip("AB", ["C0", "C3"]):
        h = json.loads((RESULTS / "training" / f"run{run}_seed{SEED}_history.json").read_text())
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], col, ls="--", lw=1, label=f"{run} train")
        axes[0].plot(ep, h["val_loss"], col, lw=2, label=f"{run} val")
        axes[1].plot(ep, h["train_acc"], col, ls="--", lw=1, label=f"{run} train")
        axes[1].plot(ep, h["val_acc"], col, lw=2, label=f"{run} val")
        axes[0].axvline(ckpts[run]["best_epoch"], color=col, ls=":", lw=1)
    for ax, t in zip(axes, ["Loss", "Accuracy"]):
        ax.set_title(t); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle(f"Training curves, seed {SEED} (dotted line = selected checkpoint, lowest real val loss)")
    fig.tight_layout(); fig.savefig(OUT / "curves_A_vs_B.png", dpi=120); plt.close(fig)

    # ---------------- example sheets
    Xn = X[:, 0].numpy()
    item = lambda i: (files[i], y[i], probs["A"][i], probs["B"][i], Xn[i])
    for run in "AB":
        wrong = np.where(~correct[run])[0]
        wrong = wrong[np.argsort(-probs[run][wrong].max(1))][:12]     # most confident mistakes first
        example_sheet([item(i) for i in wrong], OUT / f"errors_{run}.png",
                      f"{NAMES[run]}: misclassified test images ({(~correct[run]).sum()} total)")
    both = np.where(correct["A"] & correct["B"])[0]
    rng = np.random.default_rng(SEED)
    pick = list(rng.choice(both, size=min(6, len(both)), replace=False)) if len(both) else []
    least = both[np.argsort(probs["A"][both].max(1))][:4] if len(both) else []   # hardest correct ones
    example_sheet([item(i) for i in pick] + [item(i) for i in least if i not in pick], OUT / "correct_examples.png",
                  "Correct predictions (6 random + 4 least confident)")
    dis = np.where(correct["A"] != correct["B"])[0][:12]
    example_sheet([item(i) for i in dis], OUT / "disagreements.png", "Test images where exactly one model is right")

    out = dict(test_size=int(len(y)), test_per_class={c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
               primary_seed=SEED, A=res["A"], B=res["B"], mcnemar=mc, per_seed=per_seed, seed_stats=seed_stats,
               best_epoch={r: ckpts[r]["best_epoch"] for r in "AB"},
               val={r: dict(loss=ckpts[r]["val_loss"], acc=ckpts[r]["val_acc"], macro_f1=ckpts[r]["val_macro_f1"]) for r in "AB"},
               n_errors={r: int((~correct[r]).sum()) for r in "AB"})
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
