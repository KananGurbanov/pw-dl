"""Step 6: sample the cVAE per class and keep only valid samples.

A candidate for class c is ACCEPTED only if all hold:
  1. not near-empty: max pixel >= SYNTH_CFG['min_peak']
  2. the real-only baseline (Run A, seed 42) predicts c with probability >= SYNTH_CFG['min_confidence']
  3. not a near-copy of a real training image (mean |diff| > SYNTH_CFG['near_copy_mad'])
We keep round(ratio * n_real_train[c]) accepted images per class (or fewer if the candidate
budget runs out - the actual numbers are recorded).

Writes data/synthetic/<class>/*.png, results/cvae/{synthetic_log.csv, synthetic_stats.json,
accepted_grid.png, rejected_grid.png}.
"""
import csv
import json
import shutil

import cv2
import numpy as np
import torch

from common import CLASSES, CVAE, ShapeCNN
from config import RESULTS, SYNTH_CFG, SYNTHETIC, WEIGHTS, set_seed
from data_utils import load_split
from viz import class_rows


def main():
    cfg = SYNTH_CFG
    set_seed(cfg["seed"])
    ck = torch.load(WEIGHTS / "cvae.pt", weights_only=False)
    cvae = CVAE(len(CLASSES), ck["config"]["z_dim"])
    cvae.load_state_dict(ck["state_dict"])
    cvae.eval()
    base_ck = torch.load(WEIGHTS / "baseline.pt", weights_only=False)
    base = ShapeCNN(len(CLASSES), base_ck["config"]["dropout"])
    base.load_state_dict(base_ck["state_dict"])
    base.eval()

    Xtr, ytr, _ = load_split("train")
    if SYNTHETIC.exists():
        shutil.rmtree(SYNTHETIC)
    out = RESULTS / "cvae"
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(cfg["seed"])
    log, stats, acc_show, rej_show = [], {}, {}, {}
    for ci, c in enumerate(CLASSES):
        real_c = Xtr[ytr == ci].reshape(-1, 32 * 32)
        need = int(round(cfg["ratio"] * len(real_c)))
        budget = need * cfg["max_candidates_factor"]
        accepted, rejected, n_cand = [], [], 0
        reasons = {"empty": 0, "low_confidence": 0, "wrong_class": 0, "near_copy": 0}
        while len(accepted) < need and n_cand < budget:
            with torch.no_grad():
                imgs = cvae.sample(torch.full((128,), ci), cfg["temperature"], generator=g)
                probs = torch.softmax(base(imgs), 1)
            nearest = torch.cdist(imgs.reshape(-1, 1024), real_c, p=1).min(1).values / 1024
            for k in range(len(imgs)):
                n_cand += 1
                p = probs[k]
                if imgs[k].max() < cfg["min_peak"]:
                    why = "empty"
                elif p.argmax().item() != ci:
                    why = "wrong_class"
                elif p[ci] < cfg["min_confidence"]:
                    why = "low_confidence"
                elif nearest[k] <= cfg["near_copy_mad"]:
                    why = "near_copy"
                else:
                    why = ""
                img = (imgs[k, 0].numpy() * 255).round().astype(np.uint8)
                log.append(dict(cls=c, candidate=n_cand, baseline_pred=CLASSES[p.argmax().item()],
                                conf_intended=round(p[ci].item(), 4), nearest_train_mad=round(nearest[k].item(), 4),
                                accepted=not why, reject_reason=why))
                if why:
                    reasons[why] += 1
                    rejected.append((img, f"{why}\n{CLASSES[p.argmax().item()]} {p.max().item():.2f}"))
                else:
                    accepted.append(img)
                if len(accepted) >= need or n_cand >= budget:
                    break
        d = SYNTHETIC / c
        d.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(accepted):
            cv2.imwrite(str(d / f"synth_{c}_{i:04d}.png"), img)
        stats[c] = dict(real_train=len(real_c), target=need, candidates=n_cand, accepted=len(accepted),
                        acceptance_rate=round(len(accepted) / max(1, n_cand), 3), rejected=reasons)
        print(f"  {c}: {len(accepted)}/{need} accepted from {n_cand} candidates; rejected {reasons}")
        acc_show[c] = accepted[:16]
        rej_show[c] = [r[0] for r in rejected[:16]]

    with open(out / "synthetic_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    total = dict(real_train=sum(s["real_train"] for s in stats.values()),
                 accepted=sum(s["accepted"] for s in stats.values()),
                 candidates=sum(s["candidates"] for s in stats.values()))
    (out / "synthetic_stats.json").write_text(json.dumps(dict(settings=cfg, per_class=stats, total=total), indent=2))
    class_rows(acc_show, out / "accepted_grid.png", f"ACCEPTED cVAE samples (baseline conf >= {cfg['min_confidence']})")
    class_rows(rej_show, out / "rejected_grid.png", "REJECTED cVAE samples (empty / wrong class / low confidence / copy)")
    print(f"Total: {total}")


if __name__ == "__main__":
    main()
