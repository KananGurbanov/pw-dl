# Demo app: hand-drawn shape recognition (real-only vs. cVAE-augmented)

Upload a photo of **one** hand-drawn shape (circle, square, triangle or star) or draw one on the canvas. The app shows
the predictions and confidences of both classifiers side by side:

- **Run A** - CNN trained on our real photos only (`weights/baseline.pt`)
- **Run B** - the same CNN with identical settings, trained on real photos + filtered cVAE images (`weights/augmented.pt`)

It also shows the 32x32 image the models actually see, and a **cVAE gallery** tab that generates new shapes per class
with the conditional VAE (`weights/cvae.pt`).

## Install and launch

Python 3.10-3.12 recommended.

```bash
cd 04_Demo_app
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860. On Colab run `python app.py --share` to get a public link.

## Files

| path | what |
|---|---|
| `app.py` | Gradio interface |
| `common.py` | preprocessing + model definitions; identical copy of `02_Model_training/common.py` (same preprocessing as training) |
| `weights/baseline.pt` | Run A, seed 42 |
| `weights/augmented.pt` | Run B, seed 42 |
| `weights/cvae.pt` | conditional VAE (trained on the real training split only) |
| `weights/*_config.json` | hyperparameters and data counts used for each model |
| `example_images/` | real test-set photos you can click to try |

## Tips and input validation

- Use dark pen on plain light paper, one shape per photo, the shape fully inside the picture.
- **Draw tab:** click the brush icon on the left of the canvas first, then draw.
- Accepted files: .jpg, .jpeg, .png, .bmp, .webp (and iPhone .heic via pillow-heif), up to 25 MB. Unreadable files, empty canvases, photos with no
  drawing, or photos that are mostly dark give a clear error message instead of a prediction.
- Warnings are shown when both models are unsure (< 60%), when the models disagree, when several separate marks are
  found, or when the drawing touches the image edge.
