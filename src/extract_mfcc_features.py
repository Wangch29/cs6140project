from __future__ import annotations

import argparse
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from project_paths import DATASET_SPLITS_DIR, MFCC_FEATURES_DIR, REPO_ROOT

DEFAULT_SPLIT_DIR = DATASET_SPLITS_DIR
DEFAULT_TRAIN_CSV = DEFAULT_SPLIT_DIR / "train.csv"
DEFAULT_VAL_CSV = DEFAULT_SPLIT_DIR / "val.csv"
DEFAULT_TEST_CSV = DEFAULT_SPLIT_DIR / "test.csv"
DEFAULT_OUTPUT_DIR = MFCC_FEATURES_DIR
REQUIRED_COLUMNS = [
    "filepath",
    "label",
    "YTID",
    "start_seconds",
    "end_seconds",
    "positive_labels",
]
METADATA_COLUMNS = [
    "filepath",
    "label",
    "YTID",
    "start_seconds",
    "end_seconds",
    "positive_labels",
    "num_samples",
    "duration_sec",
    "n_frames",
    "feature_dim",
]
SKIPPED_COLUMNS = [
    "filepath",
    "label",
    "YTID",
    "start_seconds",
    "end_seconds",
    "positive_labels",
    "reason",
]

LOGGER = logging.getLogger("extract_mfcc_features")


@dataclass(frozen=True)
class SplitResult:
    name: str
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame
    skipped: pd.DataFrame
    processed_rows: int
    skipped_rows: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract mean/std pooled MFCC baseline features from train/val/test audio split CSVs.",
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=DEFAULT_TRAIN_CSV,
        help=f"Path to training split CSV. Default: {DEFAULT_TRAIN_CSV}",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        default=DEFAULT_VAL_CSV,
        help=f"Path to validation split CSV. Default: {DEFAULT_VAL_CSV}",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=DEFAULT_TEST_CSV,
        help=f"Path to test split CSV. Default: {DEFAULT_TEST_CSV}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for .npy feature arrays and metadata CSVs. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=16_000,
        help="Target sample rate for librosa loading and MFCC extraction. Default: 16000",
    )
    parser.add_argument(
        "--n-mfcc",
        type=int,
        default=20,
        help="Number of MFCC coefficients to extract per frame. Default: 20",
    )
    parser.add_argument(
        "--frame-length-ms",
        type=float,
        default=25.0,
        help="Analysis frame length in milliseconds. Default: 25.0",
    )
    parser.add_argument(
        "--hop-length-ms",
        type=float,
        default=10.0,
        help="Frame hop length in milliseconds. Default: 10.0",
    )
    parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=None,
        help="Optional minimum waveform duration after loading/resampling. Shorter files are skipped.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.sr <= 0:
        raise ValueError(f"--sr must be positive, got {args.sr}")
    if args.n_mfcc <= 0:
        raise ValueError(f"--n-mfcc must be positive, got {args.n_mfcc}")
    if args.frame_length_ms <= 0:
        raise ValueError(f"--frame-length-ms must be positive, got {args.frame_length_ms}")
    if args.hop_length_ms <= 0:
        raise ValueError(f"--hop-length-ms must be positive, got {args.hop_length_ms}")
    if args.min_duration_sec is not None and args.min_duration_sec < 0:
        raise ValueError(f"--min-duration-sec must be non-negative, got {args.min_duration_sec}")


def require_csv(path: Path, name: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{name} CSV not found: {resolved}")
    return resolved


def load_split_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"{path} is missing required columns: {missing_text}")

    df = df.copy()
    df["filepath"] = df["filepath"].astype(str)
    df["YTID"] = df["YTID"].astype(str)
    df["positive_labels"] = df["positive_labels"].fillna("").astype(str)
    df["start_seconds"] = df["start_seconds"].astype(float)
    df["end_seconds"] = df["end_seconds"].astype(float)
    df["label"] = df["label"].astype(int)

    invalid_labels = sorted(set(df["label"].unique()) - {0, 1})
    if invalid_labels:
        raise ValueError(f"{path} contains non-binary labels: {invalid_labels}")

    return df


def resolve_audio_path(filepath_value: str, csv_path: Path) -> Path:
    raw_path = Path(filepath_value).expanduser()
    candidates: list[Path] = []

    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append((csv_path.parent / raw_path).resolve())
        candidates.append((REPO_ROOT / raw_path).resolve())

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if raw_path.is_absolute():
        return raw_path.resolve()
    return (csv_path.parent / raw_path).resolve()


def load_audio(path: Path, sr: int) -> np.ndarray:
    waveform, _ = librosa.load(path, sr=sr, mono=True)
    if waveform.ndim != 1:
        raise ValueError(f"Expected mono waveform after loading, got shape {waveform.shape}")
    return waveform.astype(np.float32, copy=False)


def ms_to_samples(sr: int, duration_ms: float) -> int:
    return max(1, int(round(sr * duration_ms / 1000.0)))


def extract_mfcc_feature_vector(
    waveform: np.ndarray,
    sr: int,
    n_mfcc: int,
    frame_length_ms: float,
    hop_length_ms: float,
) -> tuple[np.ndarray, int]:
    frame_length = ms_to_samples(sr, frame_length_ms)
    hop_length = ms_to_samples(sr, hop_length_ms)

    if waveform.size < frame_length:
        padded = np.zeros(frame_length, dtype=np.float32)
        padded[: waveform.size] = waveform
        waveform = padded

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=frame_length,
        win_length=frame_length,
        hop_length=hop_length,
        center=False,
    )

    if mfcc.ndim != 2 or mfcc.shape[0] != n_mfcc or mfcc.shape[1] == 0:
        raise ValueError(f"Unexpected MFCC shape: {mfcc.shape}")

    # Mean/std pooling converts a variable-length frame sequence into a fixed-size
    # vector so simple classifiers like Logistic Regression can consume each clip.
    mean_vector = np.mean(mfcc, axis=1)
    std_vector = np.std(mfcc, axis=1)
    feature_vector = np.concatenate([mean_vector, std_vector], axis=0).astype(np.float32, copy=False)
    return feature_vector, int(mfcc.shape[1])


def process_split(
    split_name: str,
    csv_path: Path,
    *,
    sr: int,
    n_mfcc: int,
    frame_length_ms: float,
    hop_length_ms: float,
    min_duration_sec: float | None,
) -> SplitResult:
    df = load_split_csv(csv_path)
    LOGGER.info("Processing %s split from %s (%d rows)", split_name, csv_path, len(df))

    features: list[np.ndarray] = []
    labels: list[int] = []
    metadata_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []

    for index, row in enumerate(df.itertuples(index=False), start=1):
        resolved_path = resolve_audio_path(str(row.filepath), csv_path)

        if not resolved_path.is_file():
            skipped_rows.append(
                {
                    "filepath": str(resolved_path),
                    "label": int(row.label),
                    "YTID": str(row.YTID),
                    "start_seconds": float(row.start_seconds),
                    "end_seconds": float(row.end_seconds),
                    "positive_labels": str(row.positive_labels),
                    "reason": "missing_file",
                }
            )
            continue

        try:
            waveform = load_audio(resolved_path, sr=sr)
            duration_sec = float(waveform.shape[0]) / float(sr)

            if min_duration_sec is not None and duration_sec < min_duration_sec:
                skipped_rows.append(
                    {
                        "filepath": str(resolved_path),
                        "label": int(row.label),
                        "YTID": str(row.YTID),
                        "start_seconds": float(row.start_seconds),
                        "end_seconds": float(row.end_seconds),
                        "positive_labels": str(row.positive_labels),
                        "reason": "shorter_than_min_duration",
                    }
                )
                continue

            feature_vector, n_frames = extract_mfcc_feature_vector(
                waveform=waveform,
                sr=sr,
                n_mfcc=n_mfcc,
                frame_length_ms=frame_length_ms,
                hop_length_ms=hop_length_ms,
            )
        except Exception as exc:
            skipped_rows.append(
                {
                    "filepath": str(resolved_path),
                    "label": int(row.label),
                    "YTID": str(row.YTID),
                    "start_seconds": float(row.start_seconds),
                    "end_seconds": float(row.end_seconds),
                    "positive_labels": str(row.positive_labels),
                    "reason": f"load_or_extract_error: {exc}",
                }
            )
            continue

        features.append(feature_vector)
        labels.append(int(row.label))
        metadata_rows.append(
            {
                "filepath": str(resolved_path),
                "label": int(row.label),
                "YTID": str(row.YTID),
                "start_seconds": float(row.start_seconds),
                "end_seconds": float(row.end_seconds),
                "positive_labels": str(row.positive_labels),
                "num_samples": int(waveform.shape[0]),
                "duration_sec": duration_sec,
                "n_frames": n_frames,
                "feature_dim": int(feature_vector.shape[0]),
            }
        )

        if index % 250 == 0:
            LOGGER.info(
                "%s progress: %d/%d rows scanned | kept=%d | skipped=%d",
                split_name,
                index,
                len(df),
                len(features),
                len(skipped_rows),
            )

    feature_dim = 2 * n_mfcc
    if features:
        X = np.vstack(features).astype(np.float32, copy=False)
    else:
        X = np.empty((0, feature_dim), dtype=np.float32)

    if labels:
        y = np.asarray(labels, dtype=np.int64)
    else:
        y = np.empty((0,), dtype=np.int64)

    metadata = pd.DataFrame(metadata_rows, columns=METADATA_COLUMNS)
    skipped = pd.DataFrame(skipped_rows, columns=SKIPPED_COLUMNS)

    return SplitResult(
        name=split_name,
        X=X,
        y=y,
        metadata=metadata,
        skipped=skipped,
        processed_rows=len(features),
        skipped_rows=len(skipped_rows),
    )


def save_split_outputs(result: SplitResult, output_dir: Path) -> None:
    np.save(output_dir / f"X_{result.name}.npy", result.X)
    np.save(output_dir / f"y_{result.name}.npy", result.y)
    result.metadata.to_csv(output_dir / f"{result.name}_features_metadata.csv", index=False)
    result.skipped.to_csv(output_dir / f"{result.name}_skipped_files.csv", index=False)


def format_class_balance(labels: np.ndarray) -> str:
    counts = Counter(labels.tolist())
    total = int(labels.shape[0])
    if total == 0:
        return "class_1=0 (0.00%), class_0=0 (0.00%)"

    class_1 = counts.get(1, 0)
    class_0 = counts.get(0, 0)
    return (
        f"class_1={class_1} ({100.0 * class_1 / total:.2f}%), "
        f"class_0={class_0} ({100.0 * class_0 / total:.2f}%)"
    )


def print_summary(results: list[SplitResult]) -> None:
    print("MFCC extraction summary:")
    for result in results:
        print(
            f"  {result.name}: processed={result.processed_rows}, "
            f"skipped={result.skipped_rows}, "
            f"X_shape={result.X.shape}, y_shape={result.y.shape}"
        )
        print(f"    class balance: {format_class_balance(result.y)}")


def main() -> int:
    configure_logging()
    args = parse_args()
    validate_args(args)

    train_csv = require_csv(args.train_csv, "train")
    val_csv = require_csv(args.val_csv, "val")
    test_csv = require_csv(args.test_csv, "test")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results = [
        process_split(
            "train",
            train_csv,
            sr=args.sr,
            n_mfcc=args.n_mfcc,
            frame_length_ms=args.frame_length_ms,
            hop_length_ms=args.hop_length_ms,
            min_duration_sec=args.min_duration_sec,
        ),
        process_split(
            "val",
            val_csv,
            sr=args.sr,
            n_mfcc=args.n_mfcc,
            frame_length_ms=args.frame_length_ms,
            hop_length_ms=args.hop_length_ms,
            min_duration_sec=args.min_duration_sec,
        ),
        process_split(
            "test",
            test_csv,
            sr=args.sr,
            n_mfcc=args.n_mfcc,
            frame_length_ms=args.frame_length_ms,
            hop_length_ms=args.hop_length_ms,
            min_duration_sec=args.min_duration_sec,
        ),
    ]

    for result in results:
        save_split_outputs(result, output_dir)

    print_summary(results)
    LOGGER.info("Saved feature arrays and metadata to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Example:
# python src/extract_mfcc_features.py --train-csv data/dataset_splits/train.csv --val-csv data/dataset_splits/val.csv --test-csv data/dataset_splits/test.csv --output-dir outputs/mfcc_features --sr 16000 --n-mfcc 20 --frame-length-ms 25 --hop-length-ms 10
