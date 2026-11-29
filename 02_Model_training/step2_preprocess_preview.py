"""Step 2: show what preprocess() does.

Writes results/preprocessing/:
  before_after_grid.png   original photo | ink mask + bounding box | final 32x32 (3 random images per class)
  all_processed_<class>.png  every processed image of a class (quick visual QA of the whole dataset)
"""
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, PreprocessError, load_rgb, preprocess
from config import RAW, RESULTS, SEED, IMG_EXTS
from viz import image_grid

OUT = RESULTS / "preprocessing"
PER_CLASS = 3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    fig, axes = plt.subplots(len(CLASSES) * PER_CLASS, 3, figsize=(7.5, 2.3 * len(CLASSES) * PER_CLASS))
    for ci, c in enumerate(CLASSES):
        files = sorted(f for f in (RAW / c).iterdir() if f.suffix.lower() in IMG_EXTS)
        rng.shuffle(files)
        processed, names = [], []
        shown = 0
        for f in files:
            try:
                out, dbg = preprocess(load_rgb(f), return_debug=True)
            except PreprocessError as e:
                print(f"  {f.name}: {e}")
                continue
            processed.append(out)
            names.append(f.stem)
            if shown < PER_CLASS:
                row = ci * PER_CLASS + shown
                vis = cv2.cvtColor((dbg["mask"] * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
                x0, y0, x1, y1 = dbg["bbox"]
                cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (255, 60, 60), 3)
                for ax, img, title in zip(axes[row], [dbg["small"], vis, out],
                                          [f"{f.name}", "ink mask + box", "32x32 input"]):
                    ax.imshow(img, cmap="gray")
                    ax.set_title(title, fontsize=8)
                    ax.axis("off")
                shown += 1
        order = np.argsort(names)
        image_grid([processed[i] for i in order], [names[i][-12:] for i in order], ncols=14,
                   path=OUT / f"all_processed_{c}.png", suptitle=f"All processed '{c}' images ({len(processed)})",
                   cell=0.95, title_size=5)
    # compact version for the report: first example of each class, one column per class
    fig2, ax2 = plt.subplots(3, len(CLASSES), figsize=(2.6 * len(CLASSES), 7))
    for ci in range(len(CLASSES)):
        for r in range(3):
            ims = axes[ci * PER_CLASS, r].get_images()
            if ims:
                ax2[r, ci].imshow(ims[0].get_array(), cmap="gray")
            ax2[r, ci].axis("off")
        ax2[0, ci].set_title(CLASSES[ci], fontsize=11)
    for r, lab in enumerate(["photo", "ink mask + box", "32x32 input"]):
        ax2[r, 0].text(-0.08, 0.5, lab, transform=ax2[r, 0].transAxes, rotation=90, ha="right", va="center", fontsize=10)
    fig2.tight_layout()
    fig2.savefig(OUT / "before_after_compact.png", dpi=110)
    plt.close(fig2)
    fig.suptitle("Preprocessing: before -> after", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "before_after_grid.png", dpi=110)
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
