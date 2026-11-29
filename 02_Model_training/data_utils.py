"""Loading processed 32x32 images and training-only augmentation."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from common import CLASSES
from config import PROCESSED, SYNTHETIC, MANIFEST


def read_manifest():
    with open(MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def _load_pngs(paths):
    arr = np.stack([np.asarray(Image.open(p).convert("L"), np.float32) / 255.0 for p in paths])
    return torch.from_numpy(arr)[:, None]


def load_split(split):
    """Return (X, y, filenames) for a REAL split ('train', 'val' or 'test') using the manifest."""
    rows = [r for r in read_manifest() if r["split"] == split]
    if not rows:
        raise RuntimeError(f"No images for split '{split}'. Run step3_split.py first.")
    paths = [PROCESSED / split / r["class"] / (Path(r["filename"]).stem + ".png") for r in rows]
    y = torch.tensor([CLASSES.index(r["class"]) for r in rows])
    return _load_pngs(paths), y, [r["filename"] for r in rows]


def load_synthetic():
    """Accepted cVAE samples from data/synthetic/<class>/*.png."""
    paths, labels = [], []
    for c, name in enumerate(CLASSES):
        files = sorted((SYNTHETIC / name).glob("*.png"))
        paths += files
        labels += [c] * len(files)
    if not paths:
        raise RuntimeError("No synthetic images found. Run step6_generate_synthetic.py first.")
    return _load_pngs(paths), torch.tensor(labels), [p.name for p in paths]


class AugDataset(Dataset):
    """Applies the training-only augmentations: small rotation, shift/scale, brightness. No flips."""

    def __init__(self, X, y, cfg, augment=True):
        self.X, self.y, self.augment = X, y, augment
        self.affine = v2.RandomAffine(degrees=cfg["aug_rotation_deg"],
                                      translate=(cfg["aug_translate"], cfg["aug_translate"]),
                                      scale=cfg["aug_scale"], fill=0.0)
        self.brightness = cfg["aug_brightness"]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        if self.augment:
            x = self.affine(x)
            lo, hi = self.brightness
            x = (x * (lo + (hi - lo) * torch.rand(1))).clamp(0, 1)
        return x, self.y[i]
