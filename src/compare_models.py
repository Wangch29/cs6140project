from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from project_paths import LOGREG_RESULTS_DIR, MLP_RESULTS_DIR, MODEL_COMPARISON_DIR, SVM_RESULTS_DIR

DEFAULT_RESULT_DIRS = [
    LOGREG_RESULTS_DIR,
    SVM_RESULTS_DIR,
    MLP_RESULTS_DIR,
]
DEFAULT_OUTPUT_DIR = MODEL_COMPARISON_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect metrics.json files from multiple model runs and build a comparison table.",
    )
    parser.add_argument(
        "--result-dirs",
        nargs="*",
        type=Path,
        default=DEFAULT_RESULT_DIRS,
        help="Model result directories containing metrics.json. Default: outputs/logreg_results outputs/svm_results outputs/mlp_results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where comparison tables are written. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return parser.parse_args()


def load_metrics(result_dir: Path) -> dict[str, Any]:
    metrics_path = result_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics.json not found in {result_dir}")
    with metrics_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_row(result_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    test_metrics = payload.get("test_metrics", {})
    train_cv = payload.get("train_cv", {})
    threshold_selection = payload.get("threshold_selection", {})
    config = payload.get("config", {})

    return {
        "model": payload.get("model", result_dir.name),
        "result_dir": str(result_dir),
        "accuracy": test_metrics.get("accuracy"),
        "precision": test_metrics.get("precision"),
        "recall": test_metrics.get("recall"),
        "f1": test_metrics.get("f1"),
        "roc_auc": test_metrics.get("roc_auc"),
        "threshold": test_metrics.get("threshold"),
        "threshold_source": "validation" if threshold_selection.get("used_validation") else "default",
        "train_cv_recall_mean": ((train_cv.get("recall") or {}).get("mean") if isinstance(train_cv.get("recall"), dict) else None),
        "train_cv_f1_mean": ((train_cv.get("f1") or {}).get("mean") if isinstance(train_cv.get("f1"), dict) else None),
        "train_cv_roc_auc_mean": ((train_cv.get("roc_auc") or {}).get("mean") if isinstance(train_cv.get("roc_auc"), dict) else None),
        "class_weight": config.get("class_weight"),
        "refit_metric": config.get("refit_metric"),
    }


def make_markdown_table(df: pd.DataFrame) -> str:
    rounded = df.copy()
    for column in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "threshold",
        "train_cv_recall_mean",
        "train_cv_f1_mean",
        "train_cv_roc_auc_mean",
    ]:
        if column in rounded.columns:
            rounded[column] = rounded[column].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    headers = list(rounded.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in rounded.iterrows():
        values = [str(row[column]) if not pd.isna(row[column]) else "" for column in headers]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for raw_dir in args.result_dirs:
        result_dir = raw_dir.expanduser().resolve()
        if not result_dir.exists():
            continue
        payload = load_metrics(result_dir)
        rows.append(build_row(result_dir, payload))

    if not rows:
        raise FileNotFoundError("No valid metrics.json files were found in the provided result directories")

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["recall", "f1", "roc_auc"], ascending=[False, False, False]).reset_index(drop=True)

    csv_path = output_dir / "model_comparison.csv"
    md_path = output_dir / "model_comparison.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(make_markdown_table(df), encoding="utf-8")

    print("Model comparison:")
    print(df[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "threshold"]].to_string(index=False))
    print(f"\nSaved:\n  {csv_path}\n  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Example:
# python src/compare_models.py --result-dirs outputs/logreg_results outputs/svm_results outputs/mlp_results --output-dir outputs/model_comparison
