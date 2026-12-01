# Hand-drawn shape recognition with cVAE augmentation (Option 2)

Kanan & Sakina - Introduction to Deep Learning course project.

**New here? Read [`START_HERE.md`](START_HERE.md) first** (what the project is, what is left to do, how to draw).

| folder | contents |
|---|---|
| `01_Dataset/` | original photos, split manifest, class counts, dataset-check output, capture plan + notes |
| `02_Model_training/` | training scripts (steps 1-8), config, Colab notebook, saved weights for every run and seed, synthetic images |
| `03_Results/` | dataset check, preprocessing grids, training curves, cVAE grids, evaluation (metrics, confusion matrices, errors) |
| `04_Demo_app/` | Gradio app (`python app.py`), requirements, weights, example images, README |
| `05_Report/` | report (`report.md` / `report.pdf`) |
| `tools/` | `import_photos.py` (rename/convert phone photos), `selftest.sh` (pipeline check on fake data) |

## Workflow

1. **Setup** (once): `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r 02_Model_training/requirements.txt -r 04_Demo_app/requirements.txt`
   (or `python -m venv .venv && .venv/bin/pip install -r ...`). Check it works: `bash tools/selftest.sh --quick` (~2 min, fake data in a temp folder).
2. **Take photos** following `01_Dataset/CAPTURE_PLAN.md` (session sizes 32/32/13/13 per class -> clean 70/15/15 session split).
3. **Import** each session/class folder: `.venv/bin/python tools/import_photos.py --session 1 --class circle <folder>`
4. **Check**: `cd 02_Model_training && ../.venv/bin/python step1_check_dataset.py`, review `results/dataset_check/`,
   list confirmed exclusions in `data/exclusions.csv` (`filename,reason`).
5. **Run everything**: `bash run_all.sh` (~10-15 min CPU), or `02_Model_training/colab_run.ipynb` on Colab.
6. **Finish the report**: fill the TODO blocks in `05_Report/report.md` and `01_Dataset/CAPTURE_NOTES.md`, then
   `cd 02_Model_training && ../.venv/bin/python step8_make_report.py --pdf-only`. Re-running the pipeline never
   overwrites an edited report.md (new numbers go to `report_generated.md`).
7. **Demo**: `cd 04_Demo_app && ../.venv/bin/python app.py`

Working folders used by the scripts (`data/`, `results/`, `weights/`) are copied into 01-05 by `make_submission.py`
(`--dest <folder>` builds a separate copy for Google Drive). Original photos are not committed to git.
