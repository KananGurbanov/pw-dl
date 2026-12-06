"""Hand-drawn shape recognition demo (circle / square / triangle / star).

Upload a photo or draw a shape -> both classifiers predict side by side:
  * Run A: CNN trained on real photos only
  * Run B: same CNN, trained on real photos + filtered cVAE-generated images
plus a gallery of cVAE-generated shapes per class.

Launch:  python app.py      (then open http://127.0.0.1:7860)
"""
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from common import CLASSES, CVAE, HEIC_SUPPORTED, PreprocessError, ShapeCNN, load_rgb, preprocess, to_tensor

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"
EXAMPLES = HERE / "example_images"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"} | ({".heic", ".heif"} if HEIC_SUPPORTED else set())
MAX_MB = 25
LOW_CONF = 0.60
GALLERY_MIN_CONF = 0.90   # same threshold used to filter the synthetic training images


def _load(cls, name, **kw):
    path = WEIGHTS / name
    if not path.exists():
        raise SystemExit(f"Missing weights: {path}\nCopy baseline.pt, augmented.pt and cvae.pt into {WEIGHTS}.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = cls(len(CLASSES), **{k: ck["config"][k] for k in kw})
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


MODEL_A, CK_A = _load(ShapeCNN, "baseline.pt", dropout=None)
MODEL_B, CK_B = _load(ShapeCNN, "augmented.pt", dropout=None)
CVAE_MODEL, CK_C = _load(CVAE, "cvae.pt", z_dim=None)


@torch.no_grad()   # grad mode is thread-local; Gradio calls handlers from worker threads
def _probs(model, x):
    return torch.softmax(model(x), 1)[0].numpy()


def _composite_on_white(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 4:
        a = arr[..., 3:4].astype(np.float32) / 255
        arr = (arr[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    return arr


def classify_rgb(rgb):
    try:
        img32, dbg = preprocess(rgb, return_debug=True)
    except PreprocessError as e:
        raise gr.Error(str(e))
    x = to_tensor(img32)
    pa, pb = _probs(MODEL_A, x), _probs(MODEL_B, x)
    notes = []
    if max(pa.max(), pb.max()) < LOW_CONF:
        notes.append(f"⚠️ Both models are unsure (max confidence < {LOW_CONF:.0%}). "
                     f"The drawing may not be one of: {', '.join(CLASSES)}.")
    if pa.argmax() != pb.argmax():
        notes.append("ℹ️ The two models disagree on this image.")
    if dbg["n_big_components"] >= 3:
        notes.append("⚠️ Several separate marks were found. The models expect exactly ONE shape per image.")
    if dbg["touches_border"]:
        notes.append("⚠️ The drawing touches the image edge - it may be cut off.")
    verdict = (f"**Run A (real only):** {CLASSES[pa.argmax()]} ({pa.max():.1%})  \n"
               f"**Run B (real + cVAE):** {CLASSES[pb.argmax()]} ({pb.max():.1%})")
    preview = cv2.resize(img32, (160, 160), interpolation=cv2.INTER_NEAREST)
    return ({c: float(p) for c, p in zip(CLASSES, pa)}, {c: float(p) for c, p in zip(CLASSES, pb)},
            preview, verdict + ("\n\n" + "\n\n".join(notes) if notes else ""))


def classify_upload(path):
    if not path:
        raise gr.Error("Please upload an image first.")
    p = Path(path)
    if p.suffix.lower() not in ALLOWED_EXT:
        raise gr.Error(f"Unsupported file type '{p.suffix}'. Use one of: {', '.join(sorted(ALLOWED_EXT))}.")
    if p.stat().st_size > MAX_MB * 1024 * 1024:
        raise gr.Error(f"File is larger than {MAX_MB} MB.")
    try:
        rgb = load_rgb(p)
    except (UnidentifiedImageError, OSError) as e:
        raise gr.Error(f"Could not read the image ({e.__class__.__name__}). Is it a valid photo?")
    return classify_rgb(rgb)


def classify_sketch(value):
    comp = value.get("composite") if isinstance(value, dict) else value
    if comp is None:
        raise gr.Error("Draw a shape on the canvas first.")
    rgb = _composite_on_white(comp)
    if (rgb.min(axis=2) < 128).mean() < 0.0005:
        raise gr.Error("The canvas is empty. Draw a shape first.")
    return classify_rgb(rgb)


@torch.no_grad()
def make_gallery(cls_name, n, only_valid, seed):
    ci = CLASSES.index(cls_name)
    g = torch.Generator().manual_seed(int(seed))
    keep, tries = [], 0
    while len(keep) < n and tries < 20:
        tries += 1
        imgs = CVAE_MODEL.sample(torch.full((64,), ci), generator=g)
        probs = torch.softmax(MODEL_A(imgs), 1)[:, ci].numpy()
        for img, p in zip(imgs[:, 0].numpy(), probs):
            if only_valid and p < GALLERY_MIN_CONF:
                continue
            big = cv2.resize((img * 255).astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST)
            keep.append((big, f"baseline p({cls_name}) = {p:.2f}"))
            if len(keep) >= n:
                break
    return keep


def _examples():
    if not EXAMPLES.exists():
        return []
    return [[str(f)] for f in sorted(EXAMPLES.iterdir()) if f.suffix.lower() in ALLOWED_EXT]


def _info():
    a, b = CK_A["data"], CK_B["data"]
    return (f"Classes: {', '.join(CLASSES)}. Run A trained on {sum(a['train_real_per_class'].values())} real images; "
            f"Run B on the same {sum(b['train_real_per_class'].values())} real + "
            f"{sum(b['train_synthetic_per_class'].values())} cVAE images. Identical architecture and settings.")


with gr.Blocks(title="Hand-drawn shape recognition") as demo:
    gr.Markdown("# ✏️ Hand-drawn shape recognition: real-only vs. cVAE-augmented CNN\n"
                "Upload a photo of **one** hand-drawn shape (dark pen on light paper) or draw one. "
                + _info())
    with gr.Tab("Classify"):
        with gr.Row():
            with gr.Column():
                with gr.Tab("Upload photo"):
                    up = gr.Image(type="filepath", sources=["upload", "clipboard", "webcam"], label="Photo", height=320)
                    up_btn = gr.Button("Classify photo", variant="primary")
                    ex = _examples()
                    if ex:
                        gr.Examples(ex, inputs=up, label="Example photos (from our test set)")
                with gr.Tab("Draw"):
                    sk = gr.Sketchpad(type="numpy", image_mode="RGBA", canvas_size=(400, 400), label="Draw ONE shape - click the brush icon on the left first",
                                      brush=gr.Brush(default_size=6, colors=["#000000"], color_mode="fixed"))
                    sk_btn = gr.Button("Classify drawing", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                with gr.Row():
                    out_a = gr.Label(num_top_classes=4, label="Run A - real only")
                    out_b = gr.Label(num_top_classes=4, label="Run B - real + cVAE")
                prev = gr.Image(label="What the models see (32x32 after preprocessing)", height=180, interactive=False)
        outs = [out_a, out_b, prev, verdict]
        up_btn.click(classify_upload, up, outs)
        sk_btn.click(classify_sketch, sk, outs)
    with gr.Tab("cVAE gallery"):
        gr.Markdown("Shapes generated by the conditional VAE (trained on the real training split only). "
                    f"With the filter on, only samples the real-only baseline classifies as the chosen class with "
                    f"p ≥ {GALLERY_MIN_CONF} are shown - the same rule used to pick the synthetic training images.")
        with gr.Row():
            g_cls = gr.Dropdown(CLASSES, value=CLASSES[0], label="Class")
            g_n = gr.Slider(4, 32, value=16, step=4, label="Number of samples")
            g_valid = gr.Checkbox(True, label="Only valid samples (baseline filter)")
            g_seed = gr.Number(0, precision=0, label="Random seed")
        g_btn = gr.Button("Generate", variant="primary")
        gallery = gr.Gallery(columns=8, height=420, label="Generated samples")
        g_btn.click(make_gallery, [g_cls, g_n, g_valid, g_seed], gallery)
        demo.load(make_gallery, [g_cls, g_n, g_valid, g_seed], gallery)

if __name__ == "__main__":
    import sys
    demo.launch(max_file_size=f"{MAX_MB}mb", share="--share" in sys.argv, show_error=True)   # --share: public link (e.g. on Colab)
