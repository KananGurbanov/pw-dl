"""Step 5: train the class-conditional VAE on the REAL TRAIN split only (no val/test images are loaded).

Loss = BCE(reconstruction) + beta_t * KL, with beta linearly warmed up over kl_warmup_epochs.
Fixed number of epochs (no validation-based stopping, so the generator never sees val/test).

Writes weights/cvae.pt (+ cvae_config.json) and results/cvae/{loss_curve, reconstructions, samples_grid}.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import CLASSES, CVAE
from config import CLS_CFG, CVAE_CFG, RESULTS, SEED, WEIGHTS, device, set_seed
from data_utils import AugDataset, load_split
from viz import class_rows


def main():
    cfg = CVAE_CFG
    dev = device()
    set_seed(SEED)
    X, y, _ = load_split("train")          # REAL TRAIN ONLY
    print(f"cVAE training on {len(X)} real training images")
    model = CVAE(len(CLASSES), cfg["z_dim"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loader = DataLoader(AugDataset(X, y, CLS_CFG, augment=cfg["augment"]), batch_size=cfg["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    hist = dict(total=[], recon=[], kl=[], beta=[])
    for epoch in range(cfg["epochs"]):
        model.train()
        beta = cfg["beta"] * min(1.0, (epoch + 1) / max(1, cfg["kl_warmup_epochs"]))
        sums = np.zeros(3)
        n = 0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            logits, mu, logvar = model(xb, yb)
            recon = F.binary_cross_entropy_with_logits(logits, xb, reduction="sum") / len(xb)
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(xb)
            loss = recon + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += np.array([loss.item(), recon.item(), kl.item()]) * len(xb)
            n += len(xb)
        for k, v in zip(["total", "recon", "kl"], sums / n):
            hist[k].append(float(v))
        hist["beta"].append(beta)
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  epoch {epoch + 1:4d}  loss {hist['total'][-1]:.1f}  recon {hist['recon'][-1]:.1f}  "
                  f"KL {hist['kl'][-1]:.2f}  beta {beta:.2f}")

    model = model.cpu().eval()
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), classes=CLASSES, config=cfg,
                    train_images_per_class={c: int((y == i).sum()) for i, c in enumerate(CLASSES)}),
               WEIGHTS / "cvae.pt")
    (WEIGHTS / "cvae_config.json").write_text(json.dumps(dict(model="CVAE (common.py)", config=cfg,
        n_params=sum(p.numel() for p in model.parameters()), trained_on="real train split only",
        final_loss={k: hist[k][-1] for k in ["total", "recon", "kl"]}), indent=2))

    out = RESULTS / "cvae"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cvae_history.json").write_text(json.dumps(hist))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(hist["recon"], label="reconstruction (BCE)"); ax[0].plot(hist["total"], label="total")
    ax[1].plot(hist["kl"], "C2", label="KL"); ax2 = ax[1].twinx(); ax2.plot(hist["beta"], "k--", lw=0.8)
    ax2.set_ylabel("beta (dashed)")
    for a in ax:
        a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    fig.suptitle("cVAE training loss (real train split only)")
    fig.tight_layout(); fig.savefig(out / "loss_curve.png", dpi=120); plt.close(fig)

    # reconstructions: originals (row 1) vs reconstructions (row 2), 2 per class
    with torch.no_grad():
        idx = torch.cat([torch.nonzero(y == i).flatten()[:3] for i in range(len(CLASSES))])
        mu, _ = model.encode(X[idx], y[idx])
        rec = torch.sigmoid(model.decode(mu, y[idx]))
    class_rows({"real": list(X[idx, 0].numpy()), "reconstructed": list(rec[:, 0].numpy())},
               out / "reconstructions.png", "cVAE reconstructions of training images", cell=1.0)

    g = torch.Generator().manual_seed(SEED)
    samples = {c: list(model.sample(torch.full((12,), i), generator=g)[:, 0].numpy()) for i, c in enumerate(CLASSES)}
    class_rows(samples, out / "samples_grid.png", "Raw cVAE samples (unfiltered), 12 per class", cell=1.0)
    print(f"Saved {WEIGHTS / 'cvae.pt'} and figures in {out}")


if __name__ == "__main__":
    main()
