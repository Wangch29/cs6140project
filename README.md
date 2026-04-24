# CS6140 Final Project

Robust binary voice activity detection on AudioSet segments.

Classes:
- `class 1`: human voice, including speech and whispering
- `class 0`: non-voice environmental noise

## Repository Layout

```text
project/
├── data/
│   ├── raw/
│   ├── downloaded_segments/
│   ├── filtered_segments/
│   └── dataset_splits/
├── src/
├── outputs/
│   ├── mfcc_features/
│   ├── logreg_results/
│   ├── svm_results/
│   ├── mlp_results/
│   ├── model_comparison/
│   ├── qc_reports/
│   └── figures/
├── scripts/
│   └── run_baseline.sh
├── docs/
├── requirements.txt
└── README.md
```

## Prerequisites

- `python3 >= 3.9` available on the system `PATH`.
- Internet access (for fetching AudioSet segment audio from YouTube).

All other dependencies — `yt-dlp`, `ffmpeg` (via `imageio-ffmpeg`), PyTorch, librosa, scikit-learn, etc. — are installed automatically by `scripts/run_baseline.sh` into a local `.venv/`. No manual `pip install` or system package installation is required.

## One-Command Run

From the repo root:

```bash
./scripts/run_baseline.sh
```

On first run this will:

1. Create `.venv/` and install everything from `requirements.txt`.
2. Generate the dataset manifests, download audio via `yt-dlp`, run QC, and build train/val/test splits.
3. Extract MFCC features and train Logistic Regression, SVM, and MLP models.
4. Write the final comparison table to `outputs/model_comparison/`.

Useful options:

```bash
./scripts/run_baseline.sh --skip-download
./scripts/run_baseline.sh --force
./scripts/run_baseline.sh --cookies-from-browser chrome
```

## Pipeline

1. `src/fetch_dataset.py`
2. `src/download_segments.py`
3. `src/qc_dataset.py`
4. `src/split_dataset.py`
5. `src/extract_mfcc_features.py`
6. `src/train_logreg.py`
7. `src/train_svm.py`
8. `src/train_mlp.py` using PyTorch
9. `src/compare_models.py`

## Outputs

- split CSVs: `data/dataset_splits/`
- MFCC features: `outputs/mfcc_features/`
- model outputs: `outputs/logreg_results/`, `outputs/svm_results/`, `outputs/mlp_results/`
- model comparison: `outputs/model_comparison/model_comparison.csv`
- QC reports: `outputs/qc_reports/`
- ROC figures: `outputs/figures/`
