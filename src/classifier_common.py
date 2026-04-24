from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class SplitData:
    name: str
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame | None


@dataclass(frozen=True)
class EvaluationResult:
    threshold: float
    metrics: dict[str, Any]
    confusion_df: pd.DataFrame
    predictions: pd.DataFrame
    roc_curve_data: tuple[np.ndarray, np.ndarray] | None


def load_split(features_dir: Path, split_name: str, *, required: bool) -> SplitData | None:
    X_path = features_dir / f"X_{split_name}.npy"
    y_path = features_dir / f"y_{split_name}.npy"
    metadata_path = features_dir / f"{split_name}_features_metadata.csv"

    x_exists = X_path.is_file()
    y_exists = y_path.is_file()
    if not x_exists and not y_exists:
        if required:
            raise FileNotFoundError(f"Missing required split files: {X_path} and {y_path}")
        return None
    if x_exists != y_exists:
        raise FileNotFoundError(
            f"Incomplete split files for {split_name}: expected both {X_path.name} and {y_path.name}"
        )

    X = np.load(X_path, allow_pickle=False)
    y = np.load(y_path, allow_pickle=False)
    if X.ndim != 2:
        raise ValueError(f"{X_path} must be a 2D array, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"{y_path} must be a 1D array, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Feature/label row mismatch for {split_name}: X has {X.shape[0]} rows, y has {y.shape[0]}"
        )

    y = y.astype(np.int64, copy=False)
    invalid_labels = sorted(set(np.unique(y).tolist()) - {0, 1})
    if invalid_labels:
        raise ValueError(f"{y_path} contains non-binary labels: {invalid_labels}")

    metadata: pd.DataFrame | None = None
    if metadata_path.is_file():
        metadata = pd.read_csv(metadata_path)
        if len(metadata) != X.shape[0]:
            raise ValueError(
                f"{metadata_path} has {len(metadata)} rows, but {split_name} features have {X.shape[0]} rows"
            )

    return SplitData(name=split_name, X=X.astype(np.float32, copy=False), y=y, metadata=metadata)


def ensure_compatible_shapes(train: SplitData, val: SplitData | None, test: SplitData) -> None:
    feature_dim = train.X.shape[1]
    if train.X.shape[0] == 0:
        raise ValueError("Training split is empty")
    if feature_dim == 0:
        raise ValueError("Training features have zero columns")
    if len(np.unique(train.y)) < 2:
        raise ValueError("Training split must contain both classes")

    for split in (val, test):
        if split is None:
            continue
        if split.X.shape[1] != feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: train has {feature_dim}, {split.name} has {split.X.shape[1]}"
            )


def choose_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    objective: str,
    default_threshold: float = 0.5,
) -> dict[str, Any]:
    if y_true.size == 0:
        return {"used_validation": False, "threshold": float(default_threshold), "reason": "Validation split is empty"}
    if len(np.unique(y_true)) < 2:
        return {
            "used_validation": False,
            "threshold": float(default_threshold),
            "reason": "Validation split contains only one class",
        }

    thresholds = np.unique(np.concatenate([y_score, np.array([0.0, default_threshold, 1.0])]))
    best: dict[str, Any] | None = None
    best_key: tuple[float, float, float, float] | None = None

    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(np.int64)
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        if objective == "recall":
            key = (recall, f1, precision, -float(threshold))
        else:
            key = (f1, recall, precision, -float(threshold))

        if best_key is None or key > best_key:
            best_key = key
            best = {
                "used_validation": True,
                "objective": objective,
                "threshold": float(threshold),
                "validation_metrics": {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                },
                "num_thresholds_evaluated": int(len(thresholds)),
            }

    if best is None:
        return {
            "used_validation": False,
            "threshold": float(default_threshold),
            "reason": "Threshold search produced no candidates",
        }
    return best


def evaluate(split: SplitData, y_score: np.ndarray, *, threshold: float) -> EvaluationResult:
    y_pred = (y_score >= threshold).astype(np.int64)

    accuracy = float(accuracy_score(split.y, y_pred))
    precision = float(precision_score(split.y, y_pred, zero_division=0))
    recall = float(recall_score(split.y, y_pred, zero_division=0))
    f1 = float(f1_score(split.y, y_pred, zero_division=0))

    roc_auc: float | None
    roc_curve_data: tuple[np.ndarray, np.ndarray] | None
    try:
        roc_auc = float(roc_auc_score(split.y, y_score))
        fpr, tpr, _ = roc_curve(split.y, y_score)
        roc_curve_data = (fpr, tpr)
    except ValueError:
        roc_auc = None
        roc_curve_data = None

    cm = confusion_matrix(split.y, y_pred, labels=[0, 1])
    confusion_df = pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])

    report_dict = classification_report(split.y, y_pred, output_dict=True, zero_division=0)
    report_text = classification_report(split.y, y_pred, digits=4, zero_division=0)

    prediction_df = pd.DataFrame(
        {
            "y_true": split.y.astype(np.int64),
            "y_pred": y_pred.astype(np.int64),
            "y_score": y_score.astype(np.float64),
        }
    )
    if split.metadata is not None:
        prediction_df = pd.concat([prediction_df, split.metadata.reset_index(drop=True)], axis=1)

    metrics = {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }
    return EvaluationResult(
        threshold=float(threshold),
        metrics=metrics,
        confusion_df=confusion_df,
        predictions=prediction_df,
        roc_curve_data=roc_curve_data,
    )


def plot_roc_curve(
    roc_curve_data: tuple[np.ndarray, np.ndarray] | None,
    roc_auc: float | None,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    if roc_curve_data is None or roc_auc is None:
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
        ax.text(0.5, 0.5, "ROC unavailable", ha="center", va="center", fontsize=12)
    else:
        fpr, tpr = roc_curve_data
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}", linewidth=2.0)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
        ax.legend(loc="lower right")

    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle=":", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_serializable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [to_serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def save_model_outputs(
    output_dir: Path,
    *,
    model: Any,
    metrics_payload: dict[str, Any],
    test_eval: EvaluationResult,
    model_filename: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(to_serializable(metrics_payload), handle, indent=2, sort_keys=True)

    test_eval.confusion_df.to_csv(output_dir / "confusion_matrix.csv")
    test_eval.predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    joblib.dump(model, output_dir / model_filename)
    plot_roc_curve(test_eval.roc_curve_data, test_eval.metrics["roc_auc"], output_dir / "roc_curve.png")


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def class_count_payload(y: np.ndarray) -> dict[str, int]:
    return {str(key): int(value) for key, value in Counter(y.tolist()).items()}
