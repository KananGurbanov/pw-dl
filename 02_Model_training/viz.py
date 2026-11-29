"""Small matplotlib helpers for image grids. All figures are saved, never shown."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def image_grid(images, titles=None, ncols=8, path=None, suptitle=None, cell=1.6, cmap="gray", title_size=7):
    """images: list of HxW or HxWx3 arrays. Saves to `path`."""
    n = max(1, len(images))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * cell, nrows * cell * 1.12), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, img in enumerate(images):
        ax = axes.ravel()[i]
        ax.imshow(img, cmap=cmap if np.ndim(img) == 2 else None, vmin=0, vmax=255 if np.asarray(img).dtype == np.uint8 else 1)
        if titles:
            ax.set_title(titles[i], fontsize=title_size)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def class_rows(rows_by_class, path, suptitle=None, cell=0.9):
    """rows_by_class: dict class -> list of 2D arrays in [0,1] or uint8. One row per class."""
    names = list(rows_by_class)
    ncols = max(1, max(len(v) for v in rows_by_class.values()))
    fig, axes = plt.subplots(len(names), ncols, figsize=(ncols * cell + 1, len(names) * cell), squeeze=False)
    for r, name in enumerate(names):
        for c in range(ncols):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c < len(rows_by_class[name]):
                img = rows_by_class[name][c]
                ax.imshow(img, cmap="gray", vmin=0, vmax=255 if np.asarray(img).dtype == np.uint8 else 1)
            if c == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def thumb(rgb, size=160):
    """Downscale an RGB image so its long side is `size` (for contact sheets)."""
    import cv2
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    return cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
