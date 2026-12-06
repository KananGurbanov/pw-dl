"""Step 4 (Run A) and the Run B step: train the shape classifier.

  python step4_train_classifier.py --run A     # real training images only (baseline)
  python step4_train_classifier.py --run B     # real + accepted cVAE images

Everything except the training data is identical between the runs (CLS_CFG in config.py):
same architecture, optimizer, LR schedule, epochs, batch size, augmentations, seeds and
checkpoint rule (lowest REAL validation loss). The test split is never loaded here.

Each run is trained with every seed in SEEDS so A-vs-B differences can be compared with
run-to-run noise. The seed-42 models are the ones used by the app (baseline.pt / augmented.pt).
"""
import argparse
import json
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import CLASSES, ShapeCNN
from config import CLS_CFG, RESULTS, SEED, SEEDS, SYNTH_CFG, SYNTHETIC, WEIGHTS, device, set_seed
from data_utils import AugDataset, load_split, load_synthetic
from viz import class_rows

PRIMARY_NAME = {"A": "baseline.pt", "B": "augmented.pt"}


@torch.no_grad()
def evaluate(model, X, y, dev):
    model.eval()
    logits = torch.cat([model(X[i:i + 256].to(dev)).cpu() for i in range(0, len(X), 256)])
    loss = F.cross_entropy(logits, y).item()
    pred = logits.argmax(1)
    return loss, (pred == y).float().mean().item(), f1_score(y, pred, average="macro")


def train_one(run, seed, Xtr, ytr, Xva, yva, data_info):
    dev = device()
    set_seed(seed)
    cfg = CLS_CFG
    model = ShapeCNN(len(CLASSES), cfg["dropout"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loader = DataLoader(AugDataset(Xtr, ytr, cfg), batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"]}
    best = (float("inf"), -1, None)
    for epoch in range(cfg["epochs"]):
        model.train()
        tot_loss = tot_correct = n = 0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(xb)
            tot_correct += (out.argmax(1) == yb).sum().item()
            n += len(xb)
        sched.step()
        vl, va, vf = evaluate(model, Xva, yva, dev)
        for k, v in zip(hist, [tot_loss / n, tot_correct / n, vl, va, vf]):
            hist[k].append(v)
        if vl < best[0]:
            best = (vl, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    ckpt = dict(state_dict=best[2], run=run, seed=seed, best_epoch=best[1] + 1, classes=CLASSES,
                config=cfg, data=data_info, val_loss=best[0],
                val_acc=hist["val_acc"][best[1]], val_macro_f1=hist["val_macro_f1"][best[1]])
    return ckpt, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["A", "B"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    Xtr, ytr, _ = load_split("train")
    Xva, yva, _ = load_split("val")
    n_real = {c: int((ytr == i).sum()) for i, c in enumerate(CLASSES)}
    data_info = dict(train_real_per_class=n_real, val_per_class={c: int((yva == i).sum()) for i, c in enumerate(CLASSES)})
    if args.run == "B":
        Xs, ys, _ = load_synthetic()
        data_info["train_synthetic_per_class"] = {c: int((ys == i).sum()) for i, c in enumerate(CLASSES)}
        data_info["synthetic_settings"] = SYNTH_CFG
        auto_acc = {c: len(list((SYNTHETIC / c).glob("*.png"))) for c in CLASSES}
        data_info["synthetic_auto_accepted_per_class"] = auto_acc
        data_info["synthetic_rejected_by_eye_per_class"] = {
            c: auto_acc[c] - data_info["train_synthetic_per_class"][c] for c in CLASSES}
        (RESULTS / "cvae").mkdir(parents=True, exist_ok=True)
        class_rows({c: [Xs[i, 0].numpy() for i in np.where(ys.numpy() == k)[0]] for k, c in enumerate(CLASSES)},
                   RESULTS / "cvae" / "used_in_runB_grid.png",
                   "Synthetic images used in Run B (after the confidence filter and review by eye)")
        Xtr, ytr = torch.cat([Xtr, Xs]), torch.cat([ytr, ys])
    else:
        data_info["train_synthetic_per_class"] = {c: 0 for c in CLASSES}
    print(f"Run {args.run}: {len(Xtr)} training images {data_info}")

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    out_dir = RESULTS / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    histories = {}
    for seed in args.seeds:
        t0 = time.time()
        ckpt, hist = train_one(args.run, seed, Xtr, ytr, Xva, yva, data_info)
        torch.save(ckpt, WEIGHTS / f"run{args.run}_seed{seed}.pt")
        (out_dir / f"run{args.run}_seed{seed}_history.json").write_text(json.dumps(hist))
        histories[seed] = hist
        summary.append(dict(seed=seed, best_epoch=ckpt["best_epoch"], val_loss=round(ckpt["val_loss"], 4),
                            val_acc=round(ckpt["val_acc"], 4), val_macro_f1=round(ckpt["val_macro_f1"], 4),
                            seconds=round(time.time() - t0, 1)))
        print(f"  seed {seed}: best epoch {ckpt['best_epoch']}, val loss {ckpt['val_loss']:.4f}, "
              f"val acc {ckpt['val_acc']:.3f}, val macro-F1 {ckpt['val_macro_f1']:.3f} ({time.time() - t0:.0f}s)")
        if seed == SEED:
            shutil.copy(WEIGHTS / f"run{args.run}_seed{seed}.pt", WEIGHTS / PRIMARY_NAME[args.run])

    (WEIGHTS / f"run{args.run}_config.json").write_text(json.dumps(
        dict(run=args.run, model="ShapeCNN (common.py)", n_params=sum(p.numel() for p in ShapeCNN().parameters()),
             classifier_config=CLS_CFG, data=data_info, seeds=args.seeds, device=str(device()),
             torch=torch.__version__, per_seed=summary), indent=2))

    # curves: all seeds faint, primary seed bold
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for seed, h in histories.items():
        lw, a = (2, 1) if seed == SEED else (0.8, 0.35)
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], "C0", lw=lw, alpha=a, label="train" if seed == SEED else None)
        axes[0].plot(ep, h["val_loss"], "C1", lw=lw, alpha=a, label="val (real)" if seed == SEED else None)
        axes[1].plot(ep, h["train_acc"], "C0", lw=lw, alpha=a, label="train" if seed == SEED else None)
        axes[1].plot(ep, h["val_acc"], "C1", lw=lw, alpha=a, label="val (real)" if seed == SEED else None)
    for ax, t in zip(axes, ["Cross-entropy loss", "Accuracy"]):
        ax.set_xlabel("epoch"); ax.set_title(t); ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle(f"Run {args.run} ({'real only' if args.run == 'A' else 'real + cVAE'}) - bold: seed {SEED}, faint: other seeds")
    fig.tight_layout()
    fig.savefig(out_dir / f"run{args.run}_curves.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
