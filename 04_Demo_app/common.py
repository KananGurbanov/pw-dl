"""Shared code used by BOTH training and the Gradio app (04_Demo_app/common.py is an identical copy).

- load_rgb():    open an image file / PIL image, apply EXIF rotation, flatten transparency onto white.
- preprocess():  the ONE preprocessing function: photo -> 32x32 grayscale, white shape on black.
- ShapeCNN:      the classifier used for Run A (real only) and Run B (real + cVAE).
- CVAE:          the small class-conditional VAE (32x32).
"""
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image, ImageOps

try:  # optional: lets PIL open iPhone HEIC/HEIF photos
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

CLASSES = ["circle", "square", "triangle", "star"]
IMG_SIZE = 32
WORK_SIZE = 512        # long side used internally before cropping
MARGIN = 0.10          # margin around the bounding box, per side, relative to the box size


class PreprocessError(ValueError):
    """Raised when an image cannot be turned into a valid 32x32 shape (message is user-facing)."""


# --------------------------------------------------------------------------- loading
def load_rgb(src):
    """Path or PIL.Image -> uint8 RGB array (EXIF orientation applied, transparency -> white)."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img)
    return np.asarray(img.convert("RGB"))


# --------------------------------------------------------------------------- preprocessing
def _ink_map(rgb):
    """Per-pixel 'ink darkness' in [0,1], robust to paper colour and uneven lighting.

    Grayscale step: for every colour channel we estimate the local paper colour with a large
    morphological closing (which erases thin dark strokes), then measure how much darker the
    pixel is than the paper. Taking the max over channels makes e.g. red ink on yellow sticky
    notes and blue ink on green paper both show up strongly.
    """
    img = rgb.astype(np.float32)
    h, w = img.shape[:2]
    # Estimate the paper at 1/4 resolution with a ~100 px (full-res) kernel: much wider than any pen or
    # marker stroke (and stroke crossings), but still small compared with lighting gradients.
    low = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE)
    paper = cv2.resize(cv2.GaussianBlur(low, (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR)
    ink = np.clip(1.0 - img / np.maximum(paper, 1.0), 0, 1).max(axis=2)
    # Very dark "paper" (table, shadow outside the sheet) gives noisy ratios: ignore it.
    paper_brightness = paper.max(axis=2)
    ink[paper_brightness < 0.35 * np.percentile(paper_brightness, 95)] = 0
    return cv2.GaussianBlur(ink, (3, 3), 0)


def preprocess(rgb, return_debug=False):
    """RGB (or gray) uint8 image -> uint8 32x32 array, shape white (255) on black (0).

    Steps: ink map (grayscale + background normalisation) -> Otsu threshold (= invert, shape
    becomes white) -> remove specks / sheet edges -> bounding box of the drawing + 10% margin ->
    pad to square (no stretching) -> normalise stroke width -> resize to 32x32.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise PreprocessError("Unsupported image format (expected an RGB or grayscale image).")
    rgb = rgb[..., :3].astype(np.uint8)
    h, w = rgb.shape[:2]
    if min(h, w) < 16:
        raise PreprocessError(f"Image is too small ({w}x{h} px). Use at least 32x32 px.")

    scale = WORK_SIZE / max(h, w)
    small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    # Light drawing on a dark background (e.g. an already-processed image): invert first.
    gray = small.mean(axis=2)
    inverted = bool(np.median(gray) < 60 and (gray > 128).mean() < 0.3)
    if inverted:
        small = 255 - small

    ink = _ink_map(small)
    ink8 = (ink * 255).astype(np.uint8)
    otsu, _ = cv2.threshold(ink8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu), 0.12 * 255)          # floor: paper texture alone never becomes "ink"
    mask = (ink8 > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    H, W = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    ids = [i + 1 for i, a in enumerate(areas) if a >= max(15, 0.0002 * H * W)]
    if not ids:
        raise PreprocessError("No drawing found. Draw one dark shape on light paper and try again.")

    def touches_border(i):
        x, y, bw, bh = stats[i, :4]
        return x == 0 or y == 0 or x + bw >= W or y + bh >= H

    inner = [i for i in ids if not touches_border(i)]
    if inner:                                   # sheet edges / shadows usually touch the border
        ids = inner
    largest = max(stats[i, cv2.CC_STAT_AREA] for i in ids)
    ids = [i for i in ids if stats[i, cv2.CC_STAT_AREA] >= 0.05 * largest]   # drop small specks
    big_parts = sum(stats[i, cv2.CC_STAT_AREA] >= 0.25 * largest for i in ids)

    keep = np.isin(labels, ids).astype(np.float32)
    ink_fraction = float(keep.mean())
    if ink_fraction > 0.35:
        raise PreprocessError("Too much dark area. Upload a photo of ONE drawn shape on plain light paper.")
    x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in ids)
    y0 = min(stats[i, cv2.CC_STAT_TOP] for i in ids)
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in ids)
    y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in ids)
    side = max(x1 - x0, y1 - y0)
    if side < 12:
        raise PreprocessError("The drawing is too small. Make the shape larger in the picture.")

    # Square crop centred on the box, with margin; pad with black where it leaves the image.
    side_m = int(round(side * (1 + 2 * MARGIN)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - side_m / 2)), int(round(cy - side_m / 2))
    padded = np.pad(keep, side_m)
    crop = padded[top + side_m: top + 2 * side_m, left + side_m: left + 2 * side_m]

    # Stroke-width normalisation: thin pen strokes are thickened to ~1.5 output pixels so they survive
    # the downscale to 32x32; strokes that are already thick (markers, sketchpad) are left alone.
    # Stroke width estimate for a line drawing: width ~= 2 * area / perimeter.
    contours, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    stroke = 2 * crop.sum() / max(perimeter, 1.0)
    target = 1.5 * side_m / IMG_SIZE
    k = int(round(target - stroke))
    if k >= 2:
        crop = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    out = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    out = (out / max(out.max(), 1e-6) * 255).round().astype(np.uint8)

    if not return_debug:
        return out
    return out, dict(small=small, ink=ink, mask=keep, bbox=(x0, y0, x1, y1), threshold=thr / 255,
                     ink_fraction=ink_fraction, n_components=len(ids), n_big_components=int(big_parts),
                     touches_border=any(touches_border(i) for i in ids), inverted=inverted,
                     bbox_aspect=float(max(x1 - x0, y1 - y0) / max(1, min(x1 - x0, y1 - y0))))


def to_tensor(img32):
    """uint8 32x32 -> float tensor (1,1,32,32) in [0,1]."""
    return torch.from_numpy(np.asarray(img32, np.float32) / 255.0)[None, None]


# --------------------------------------------------------------------------- models
def _conv_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ShapeCNN(nn.Module):
    """Compact CNN for 1x32x32 inputs (~0.4M parameters). Same architecture for Run A and Run B."""

    def __init__(self, n_classes=len(CLASSES), dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv_bn(1, 32), _conv_bn(32, 32), nn.MaxPool2d(2),      # 16x16
            _conv_bn(32, 64), _conv_bn(64, 64), nn.MaxPool2d(2),     # 8x8
            _conv_bn(64, 128), nn.MaxPool2d(2),                      # 4x4
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128 * 16, 128),
                                  nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class CVAE(nn.Module):
    """Small conditional VAE for 1x32x32 images. The class enters the encoder as constant one-hot
    feature maps and the decoder as a one-hot vector concatenated to z."""

    def __init__(self, n_classes=len(CLASSES), z_dim=16):
        super().__init__()
        self.n_classes, self.z_dim = n_classes, z_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1 + n_classes, 32, 4, 2, 1), nn.LeakyReLU(0.2),                        # 16
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),               # 8
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),             # 4
            nn.Flatten())
        self.fc_mu = nn.Linear(128 * 16, z_dim)
        self.fc_logvar = nn.Linear(128 * 16, z_dim)
        self.dec_fc = nn.Linear(z_dim + n_classes, 128 * 16)
        self.dec = nn.Sequential(
            nn.ReLU(), nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),            # 8
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),             # 16
            nn.ConvTranspose2d(32, 1, 4, 2, 1))                                             # 32 (logits)

    def _onehot(self, y):
        return nn.functional.one_hot(y, self.n_classes).float()

    def encode(self, x, y):
        maps = self._onehot(y)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = self.enc(torch.cat([x, maps], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z, y):
        return self.dec(self.dec_fc(torch.cat([z, self._onehot(y)], dim=1)))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def sample(self, y, temperature=1.0, generator=None):
        z = torch.randn(len(y), self.z_dim, generator=generator, device=y.device) * temperature
        return torch.sigmoid(self.decode(z, y))
