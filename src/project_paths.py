from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FILTERED_SEGMENTS_DIR = DATA_DIR / "filtered_segments"
DOWNLOADED_SEGMENTS_DIR = DATA_DIR / "downloaded_segments"
DATASET_SPLITS_DIR = DATA_DIR / "dataset_splits"
OUTPUTS_DIR = REPO_ROOT / "outputs"
MFCC_FEATURES_DIR = OUTPUTS_DIR / "mfcc_features"
LOGREG_RESULTS_DIR = OUTPUTS_DIR / "logreg_results"
SVM_RESULTS_DIR = OUTPUTS_DIR / "svm_results"
MLP_RESULTS_DIR = OUTPUTS_DIR / "mlp_results"
QC_REPORTS_DIR = OUTPUTS_DIR / "qc_reports"
MODEL_COMPARISON_DIR = OUTPUTS_DIR / "model_comparison"
FIGURES_DIR = OUTPUTS_DIR / "figures"
DOCS_DIR = REPO_ROOT / "docs"
PRE_SAMPLE_DIR = RAW_DATA_DIR / "pre_sample"
RAW_AUDIOSET_CSV = RAW_DATA_DIR / "unbalanced_train_segments.csv"
ONTOLOGY_JSON = RAW_DATA_DIR / "ontology.json"
CACHE_DIR = REPO_ROOT / ".cache"
YOUTUBE_AUDIO_CACHE_DIR = CACHE_DIR / "youtube_audio"
MPLCONFIG_DIR = REPO_ROOT / ".matplotlib"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
