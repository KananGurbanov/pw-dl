# Hand-drawn shape recognition with cVAE augmentation (Option 2)

Kanan & Sakina - Introduction to Deep Learning course project.

| folder | contents |
|---|---|
| `01_Dataset/` | original photos, split manifest, class counts, dataset-check output, capture notes |
| `02_Model_training/` | training scripts (steps 1-8), config, saved weights for every run and seed, synthetic images |
| `03_Results/` | dataset check, preprocessing grids, training curves, cVAE grids, evaluation (metrics, confusion matrices, errors) |
| `04_Demo_app/` | Gradio app (`python app.py`), requirements, weights, example images, README |
| `05_Report/` | report (`report.md` / `report.pdf`) |

Reproduce everything: put the photos in `data/raw/<class>/sX_<class>_NN.jpg`, then

```bash
python -m venv .venv && .venv/bin/pip install -r 02_Model_training/requirements.txt
bash run_all.sh
```

Working folders used by the scripts (`data/`, `results/`, `weights/`) are copied into 01-05 by `make_submission.py`.
