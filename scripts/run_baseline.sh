#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PROJECT_ROOT}/.venv"
PYTHON_BIN_DEFAULT="${PYTHON_BIN:-python3}"
PYTHON=""
PIP=""

FORCE_RUN=0
SKIP_DOWNLOAD=0
SKIP_QC=0
DOWNLOAD_LIMIT=""
COOKIES_FILE=""
COOKIES_FROM_BROWSER=""

usage() {
  cat <<'EOF'
Usage: ./scripts/run_baseline.sh [options]

One-command bootstrap + end-to-end run for the CS6140 audio classification project.

Options:
  --force                   Re-run all stages even if output artifacts already exist.
  --skip-download           Do not run download_segments.py even if audio is missing.
  --skip-qc                 Skip qc_dataset.py.
  --download-limit N        Only download the first N deduplicated segments.
  --cookies FILE            Pass a Netscape-format cookie file to yt-dlp.
  --cookies-from-browser B  Pass a browser name such as chrome to yt-dlp.
  --help                    Show this help text.

Examples:
  ./scripts/run_baseline.sh
  ./scripts/run_baseline.sh --force
  ./scripts/run_baseline.sh --skip-download
  ./scripts/run_baseline.sh --cookies-from-browser chrome
EOF
}

log() {
  printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

fail() {
  printf '\nERROR: %s\n' "$*" >&2
  exit 1
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --force)
        FORCE_RUN=1
        shift
        ;;
      --skip-download)
        SKIP_DOWNLOAD=1
        shift
        ;;
      --skip-qc)
        SKIP_QC=1
        shift
        ;;
      --download-limit)
        [[ $# -ge 2 ]] || fail "--download-limit requires a value"
        DOWNLOAD_LIMIT="$2"
        shift 2
        ;;
      --cookies)
        [[ $# -ge 2 ]] || fail "--cookies requires a file path"
        COOKIES_FILE="$2"
        shift 2
        ;;
      --cookies-from-browser)
        [[ $# -ge 2 ]] || fail "--cookies-from-browser requires a browser name"
        COOKIES_FROM_BROWSER="$2"
        shift 2
        ;;
      --help|-h)
        usage
        exit 0
        ;;
      *)
        fail "Unknown argument: $1"
        ;;
    esac
  done

  if [[ -n "${COOKIES_FILE}" && -n "${COOKIES_FROM_BROWSER}" ]]; then
    fail "Use either --cookies or --cookies-from-browser, not both."
  fi
}

setup_python() {
  local chosen_python
  chosen_python="$(command -v "${PYTHON_BIN_DEFAULT}" || true)"
  [[ -n "${chosen_python}" ]] || fail "Could not find Python interpreter: ${PYTHON_BIN_DEFAULT}"

  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    log "Creating virtual environment at ${VENV_DIR}"
    "${chosen_python}" -m venv "${VENV_DIR}"
  fi

  PYTHON="${VENV_DIR}/bin/python"
  PIP="${VENV_DIR}/bin/pip"

  if "${PYTHON}" - <<'PY'
from __future__ import annotations

import importlib.util
import shutil
import sys

required_modules = [
    "joblib",
    "librosa",
    "matplotlib",
    "numpy",
    "pandas",
    "sklearn",
    "soundfile",
    "torch",
    "yt_dlp",
]
missing = [name for name in required_modules if importlib.util.find_spec(name) is None]
ffmpeg_ready = shutil.which("ffmpeg") is not None or importlib.util.find_spec("imageio_ffmpeg") is not None

if missing or not ffmpeg_ready:
    if missing:
        print("missing_python_modules=" + ",".join(missing))
    if not ffmpeg_ready:
        print("missing_ffmpeg_dependency=ffmpeg_or_imageio_ffmpeg")
    raise SystemExit(1)
PY
  then
    log "Python dependencies already available; skipping pip install"
    return
  fi

  log "Installing Python dependencies"
  "${PIP}" install -r "${PROJECT_ROOT}/requirements.txt"

  "${PYTHON}" - <<'PY'
from __future__ import annotations

import importlib.util
import shutil
import sys

required_modules = [
    "joblib",
    "librosa",
    "matplotlib",
    "numpy",
    "pandas",
    "sklearn",
    "soundfile",
    "torch",
    "yt_dlp",
]
missing = [name for name in required_modules if importlib.util.find_spec(name) is None]
ffmpeg_ready = shutil.which("ffmpeg") is not None or importlib.util.find_spec("imageio_ffmpeg") is not None

if missing or not ffmpeg_ready:
    parts = []
    if missing:
        parts.append("missing modules: " + ", ".join(missing))
    if not ffmpeg_ready:
        parts.append("ffmpeg is still unavailable")
    raise SystemExit("; ".join(parts))
PY
}

run_python() {
  log "python $*"
  "${PYTHON}" "$@"
}

fetch_audioset_seed_csv() {
  local target="${PROJECT_ROOT}/data/raw/unbalanced_train_segments.csv"
  local url="http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/unbalanced_train_segments.csv"
  if [[ -s "${target}" ]]; then
    return 0
  fi
  mkdir -p "${PROJECT_ROOT}/data/raw"
  log "Downloading AudioSet seed CSV (~101 MB) to ${target}"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "${target}" "${url}" || fail "Failed to download AudioSet CSV from ${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${target}" "${url}" || fail "Failed to download AudioSet CSV from ${url}"
  else
    fail "Neither curl nor wget is available to download ${url}"
  fi
  [[ -s "${target}" ]] || fail "AudioSet CSV download produced an empty file: ${target}"
}

should_run_stage() {
  local output_path="$1"
  if [[ "${FORCE_RUN}" -eq 1 ]]; then
    return 0
  fi
  [[ ! -e "${output_path}" ]]
}

has_downloaded_audio() {
  [[ -s "${PROJECT_ROOT}/data/downloaded_segments/download_summary.csv" ]] && return 0
  find "${PROJECT_ROOT}/data/downloaded_segments" -type f -name '*.wav' -print -quit 2>/dev/null | grep -q .
}

validate_partial_download() {
  "${PYTHON}" - <<'PY'
from __future__ import annotations

import csv
from pathlib import Path

summary_path = Path("data/downloaded_segments/download_summary.csv")
if not summary_path.is_file():
    raise SystemExit(1)

counts = {"class_0": 0, "class_1": 0}
with summary_path.open("r", encoding="utf-8", newline="") as handle:
    for row in csv.DictReader(handle):
        class_name = (row.get("class_name") or "").strip()
        if class_name in counts:
            counts[class_name] += 1

if min(counts.values()) < 500:
    raise SystemExit(
        f"downloaded data is too small to continue safely: "
        f"class_0={counts['class_0']}, class_1={counts['class_1']}"
    )

print(
    "Partial download accepted: "
    f"class_0={counts['class_0']}, class_1={counts['class_1']}"
)
PY
}

main() {
  parse_args "$@"

  export MPLCONFIGDIR="${PROJECT_ROOT}/.matplotlib"
  mkdir -p "${MPLCONFIGDIR}"

  cd "${PROJECT_ROOT}"
  setup_python
  fetch_audioset_seed_csv

  if should_run_stage "${PROJECT_ROOT}/data/filtered_segments/class_1_manifest.csv" || should_run_stage "${PROJECT_ROOT}/data/filtered_segments/class_0_manifest.csv"; then
    run_python src/fetch_dataset.py --samples-per-class 2000 --seed 6140
  else
    log "Skipping manifest generation; filtered_segments manifests already exist"
  fi

  if [[ "${SKIP_DOWNLOAD}" -eq 1 ]]; then
    log "Skipping audio download by request"
  elif [[ "${FORCE_RUN}" -eq 1 || ! has_downloaded_audio ]]; then
    download_args=(
      download_segments.py
      --cleanup-cache
    )
    if [[ -n "${DOWNLOAD_LIMIT}" ]]; then
      download_args+=(--limit "${DOWNLOAD_LIMIT}")
    fi
    if [[ -n "${COOKIES_FILE}" ]]; then
      download_args+=(--cookies "${COOKIES_FILE}")
    fi
    if [[ -n "${COOKIES_FROM_BROWSER}" ]]; then
      download_args+=(--cookies-from-browser "${COOKIES_FROM_BROWSER}")
    fi

    log "Running audio download stage"
    download_args[0]="src/download_segments.py"

    if ! "${PYTHON}" "${download_args[@]}"; then
      log "download_segments.py reported failures; checking whether enough audio was downloaded to continue"
      validate_partial_download || fail "Download failed and the remaining data is too small to continue."
    fi
  else
    log "Skipping audio download; downloaded_segments already exists"
  fi

  if [[ "${SKIP_QC}" -eq 1 ]]; then
    log "Skipping dataset QC by request"
  elif [[ ! -f "${PROJECT_ROOT}/data/raw/pre_sample/sample_a_speech.wav" ]]; then
    log "Skipping dataset QC; reference audio samples not bundled in this checkout"
  elif should_run_stage "${PROJECT_ROOT}/outputs/qc_reports/file_level_qc.csv"; then
    run_python src/qc_dataset.py
  else
    log "Skipping dataset QC; qc_reports already exists"
  fi

  if should_run_stage "${PROJECT_ROOT}/data/dataset_splits/train.csv"; then
    run_python src/split_dataset.py --output-dir data/dataset_splits --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --seed 6140
  else
    log "Skipping dataset split; dataset_splits/train.csv already exists"
  fi

  if should_run_stage "${PROJECT_ROOT}/outputs/mfcc_features/X_train.npy"; then
    run_python src/extract_mfcc_features.py --train-csv data/dataset_splits/train.csv --val-csv data/dataset_splits/val.csv --test-csv data/dataset_splits/test.csv --output-dir outputs/mfcc_features --sr 16000 --n-mfcc 20 --frame-length-ms 25 --hop-length-ms 10 --min-duration-sec 9.5
  else
    log "Skipping MFCC extraction; mfcc_features already exists"
  fi

  if should_run_stage "${PROJECT_ROOT}/outputs/logreg_results/metrics.json"; then
    run_python src/train_logreg.py --features-dir outputs/mfcc_features --output-dir outputs/logreg_results --use-val-for-threshold-tuning --max-iter 3000 --cv-folds 5 --random-seed 6140
  else
    log "Skipping Logistic Regression; logreg_results already exists"
  fi

  if should_run_stage "${PROJECT_ROOT}/outputs/svm_results/metrics.json"; then
    run_python src/train_svm.py --features-dir outputs/mfcc_features --output-dir outputs/svm_results --use-val-for-threshold-tuning --cv-folds 5 --random-seed 6140 --class-weight none --refit-metric f1
  else
    log "Skipping SVM; svm_results already exists"
  fi

  if should_run_stage "${PROJECT_ROOT}/outputs/mlp_results/metrics.json"; then
    run_python src/train_mlp.py --features-dir outputs/mfcc_features --output-dir outputs/mlp_results --use-val-for-threshold-tuning --max-iter 500 --cv-folds 5 --random-seed 6140 --refit-metric recall
  else
    log "Skipping MLP; mlp_results already exists"
  fi

  run_python src/compare_models.py --result-dirs outputs/logreg_results outputs/svm_results outputs/mlp_results --output-dir outputs/model_comparison

  mkdir -p "${PROJECT_ROOT}/outputs/figures"
  cp "${PROJECT_ROOT}/outputs/logreg_results/roc_curve.png" "${PROJECT_ROOT}/outputs/figures/logreg_roc_curve.png"
  cp "${PROJECT_ROOT}/outputs/svm_results/roc_curve.png" "${PROJECT_ROOT}/outputs/figures/svm_roc_curve.png"
  cp "${PROJECT_ROOT}/outputs/mlp_results/roc_curve.png" "${PROJECT_ROOT}/outputs/figures/mlp_roc_curve.png"

  log "Final comparison table"
  "${PYTHON}" - <<'PY'
from pathlib import Path
import pandas as pd

csv_path = Path("outputs/model_comparison/model_comparison.csv")
df = pd.read_csv(csv_path)
cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "threshold"]
print(df[cols].to_string(index=False))
print(f"\nSaved comparison files:\n  {csv_path}\n  outputs/model_comparison/model_comparison.md")
PY
}

main "$@"
