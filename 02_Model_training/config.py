"""Paths and ALL hyperparameters in one place. Every training script copies the relevant dict
into the saved checkpoint and into a JSON next to the weights."""
import os
import random
import re
from pathlib import Path

import numpy as np
import torch

# Project root. SHAPES_ROOT lets you point the pipeline at another copy (e.g. on Colab / Drive).
ROOT = Path(os.environ.get("SHAPES_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "data" / "raw"                       # data/raw/<class>/sX_<class>_NN.jpg
PROCESSED = ROOT / "data" / "processed"           # data/processed/<split>/<class>/*.png
SYNTHETIC = ROOT / "data" / "synthetic"           # data/synthetic/<class>/*.png (accepted cVAE samples)
SYNTH_REVIEW = ROOT / "data" / "synthetic_manual_reject.csv"   # samples rejected by eye (filename,md5,reason)
MANIFEST = ROOT / "data" / "split_manifest.csv"
EXCLUSIONS = ROOT / "data" / "exclusions.csv"     # filename,reason  (confirmed exclusions, edited by hand)
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights"

FILENAME_RE = re.compile(r"^s(\d+)_([a-z]+)_(\d+)\.(jpe?g|png)$", re.IGNORECASE)
IMG_EXTS = {".jpg", ".jpeg", ".png"}
MAX_ORIGINAL_IMAGES = 400

SEED = 42                       # primary seed: these models are used in the app
SEEDS = [42, 43, 44, 45, 46]    # extra seeds only to measure run-to-run variance (A vs B)

SPLIT = dict(target=(0.70, 0.15, 0.15), group="auto", max_deviation=0.07)

# Classifier settings: IDENTICAL for Run A and Run B (only the training data differs).
CLS_CFG = dict(
    epochs=60, batch_size=64, optimizer="Adam", lr=1e-3, weight_decay=1e-4, lr_schedule="cosine",
    dropout=0.3, select_checkpoint_by="lowest val loss",
    aug_rotation_deg=15, aug_translate=0.08, aug_scale=(0.9, 1.1), aug_brightness=(0.7, 1.3),
)

CVAE_CFG = dict(
    epochs=400, batch_size=32, lr=1e-3, z_dim=16, beta=1.0, kl_warmup_epochs=50,
    augment=True,   # same mild training-only augmentations as the classifier
)

SYNTH_CFG = dict(
    ratio=1.0,             # synthetic images per REAL training image, per class
    min_confidence=0.90,   # baseline (Run A, seed 42) must predict the intended class with p >= this
    temperature=1.0,       # z ~ N(0, temperature^2 I)
    max_candidates_factor=10,
    min_peak=0.5,          # reject near-empty samples (max pixel < 0.5)
    near_copy_mad=0.01,    # reject samples whose mean |diff| to a training image is below this
    seed=SEED,
)


# SHAPES_QUICK=1 is used ONLY by tools/selftest.sh --quick to check that the code runs (tiny epochs, no filter).
# Never set it for the real experiment.
if os.environ.get("SHAPES_QUICK") == "1":
    SEEDS = [42, 43]
    CLS_CFG["epochs"] = 3
    CVAE_CFG.update(epochs=5, kl_warmup_epochs=2)
    SYNTH_CFG["min_confidence"] = 0.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
