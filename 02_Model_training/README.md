# Model training

Plain Python scripts, run in order from this folder (or `bash ../run_all.sh` from the project root).
All hyperparameters live in `config.py` and are saved next to the weights (`weights/*_config.json`).

| step | script | reads | writes |
|---|---|---|---|
| 1 | `step1_check_dataset.py` | `data/raw/` | `results/dataset_check/` (counts, blur, duplicates, exclusion candidates) |
| - | *you* | the contact sheets | `data/exclusions.csv` (`filename,reason`) |
| 2 | `step2_preprocess_preview.py` | `data/raw/` | `results/preprocessing/` (before/after grid, all crops) |
| 3 | `step3_split.py` | raw + exclusions | `data/split_manifest.csv`, `data/processed/<split>/<class>/` |
| 4 | `step4_train_classifier.py --run A` | train + val | `weights/runA_seed*.pt`, `weights/baseline.pt` |
| 5 | `step5_train_cvae.py` | **train only** | `weights/cvae.pt`, `results/cvae/` |
| 6 | `step6_generate_synthetic.py` | cVAE + baseline | `data/synthetic/<class>/`, `results/cvae/` |
| 7 | `step4_train_classifier.py --run B` | train + synthetic + val | `weights/runB_seed*.pt`, `weights/augmented.pt` |
| 8 | `step7_evaluate.py` | **test (only here)** | `results/evaluation/` |
| 9 | `step8_make_report.py` | results | `05_Report/report.md`, `report.pdf` |

Shared code: `common.py` (the one preprocessing function + `ShapeCNN` + `CVAE`; copied unchanged into the app),
`data_utils.py` (loading + training-only augmentation), `viz.py` (figures).

## Fairness rules enforced in code

- The split is made once from raw photos (by session / session+class, never by random image) before any augmentation
  or generation. The test split is loaded only by `step7_evaluate.py`.
- The cVAE loads only `load_split("train")` and trains for a fixed number of epochs (no validation-based stopping).
- Run A and Run B call the same function with the same `CLS_CFG`, seeds and checkpoint rule; only the training tensors differ.
- Each run is trained with 5 seeds so that the A-vs-B difference can be compared with run-to-run variation.

## Google Colab (T4)

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/<our-folder>
!pip install -q -r 02_Model_training/requirements.txt
!bash run_all.sh
```
On a CPU laptop the whole pipeline takes about 10-15 minutes; on a T4 it is faster.
