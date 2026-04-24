from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

from project_paths import LOGREG_RESULTS_DIR, MFCC_FEATURES_DIR, MPLCONFIG_DIR

MPLCONFIGDIR = MPLCONFIG_DIR
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from classifier_common import (
    SplitData,
    class_count_payload,
    choose_threshold,
    ensure_compatible_shapes,
    evaluate,
    format_metric,
    load_split,
    save_model_outputs,
)


DEFAULT_FEATURES_DIR = MFCC_FEATURES_DIR
DEFAULT_OUTPUT_DIR = LOGREG_RESULTS_DIR
LOGGER = logging.getLogger("train_logreg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Logistic Regression baseline on saved MFCC feature arrays.",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=DEFAULT_FEATURES_DIR,
        help=f"Directory containing X_*.npy / y_*.npy feature files. Default: {DEFAULT_FEATURES_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for model artifacts and evaluation outputs. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--use-val-for-threshold-tuning",
        action="store_true",
        help="If validation features exist, tune the decision threshold on validation scores.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=3000,
        help="Maximum iterations for LogisticRegression. Default: 3000",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified CV folds for train-only cross-validation summary. Default: 5",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=6140,
        help="Random seed for CV shuffling and LogisticRegression. Default: 6140",
    )
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced"),
        default="none",
        help="Optional LogisticRegression class_weight. Default: none",
    )
    parser.add_argument(
        "--threshold-metric",
        choices=("f1", "recall"),
        default="f1",
        help="Metric used for simple validation threshold tuning. Default: f1",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def validate_args(args: argparse.Namespace) -> None:
    if args.max_iter <= 0:
        raise ValueError(f"--max-iter must be positive, got {args.max_iter}")
    if args.cv_folds < 0:
        raise ValueError(f"--cv-folds must be non-negative, got {args.cv_folds}")


def build_pipeline(max_iter: int, random_seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=random_seed,
                    class_weight=class_weight,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def build_scoring() -> dict[str, Any]:
    return {
        "accuracy": make_scorer(accuracy_score),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }


def compute_cv_summary(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_iter: int,
    cv_folds: int,
    random_seed: int,
    class_weight: str | None,
) -> dict[str, Any]:
    if cv_folds < 2:
        return {"used": False, "reason": "cv_folds < 2"}

    min_class_count = int(np.min(np.bincount(y)))
    effective_folds = min(cv_folds, min_class_count)
    if effective_folds < 2:
        return {
            "used": False,
            "reason": f"Not enough samples per class for CV (min_class_count={min_class_count})",
        }

    scoring = build_scoring()
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)
    LOGGER.info("Running %d-fold train CV summary", effective_folds)
    scores = cross_validate(
        build_pipeline(max_iter=max_iter, random_seed=random_seed, class_weight=class_weight),
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=None,
        return_train_score=False,
        error_score="raise",
    )

    summary: dict[str, Any] = {"used": True, "n_splits": int(effective_folds)}
    for metric_name in scoring:
        values = scores[f"test_{metric_name}"]
        summary[metric_name] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return summary


def train_model(
    train: SplitData,
    *,
    max_iter: int,
    random_seed: int,
    class_weight: str | None,
) -> Pipeline:
    model = build_pipeline(max_iter=max_iter, random_seed=random_seed, class_weight=class_weight)
    model.fit(train.X, train.y)
    return model


def print_summary(
    train: SplitData,
    val: SplitData | None,
    test: SplitData,
    *,
    threshold_info: dict[str, Any],
    cv_summary: dict[str, Any],
    test_metrics: dict[str, Any],
) -> None:
    print("Logistic Regression baseline")
    print(
        f"train={train.X.shape}, "
        f"val={val.X.shape if val is not None else 'missing'}, "
        f"test={test.X.shape}"
    )
    if cv_summary.get("used"):
        print(
            "train CV: "
            f"roc_auc={format_metric(cv_summary['roc_auc']['mean'])}, "
            f"recall={format_metric(cv_summary['recall']['mean'])}, "
            f"f1={format_metric(cv_summary['f1']['mean'])}"
        )
    threshold = float(threshold_info["threshold"])
    if threshold_info.get("used_validation"):
        print(f"threshold tuned on val ({threshold_info['objective']}): {threshold:.4f}")
    else:
        print(f"threshold: {threshold:.4f}")
    print(
        "test: "
        f"accuracy={format_metric(test_metrics['accuracy'])}, "
        f"precision={format_metric(test_metrics['precision'])}, "
        f"recall={format_metric(test_metrics['recall'])}, "
        f"f1={format_metric(test_metrics['f1'])}, "
        f"roc_auc={format_metric(test_metrics['roc_auc'])}"
    )


def main() -> int:
    configure_logging()
    args = parse_args()
    validate_args(args)

    features_dir = args.features_dir.expanduser().resolve()
    if not features_dir.is_dir():
        raise FileNotFoundError(f"features directory not found: {features_dir}")
    output_dir = args.output_dir.expanduser().resolve()
    class_weight = None if args.class_weight == "none" else args.class_weight

    train = load_split(features_dir, "train", required=True)
    val = load_split(features_dir, "val", required=False)
    test = load_split(features_dir, "test", required=True)
    assert train is not None
    assert test is not None

    ensure_compatible_shapes(train, val, test)

    cv_summary = compute_cv_summary(
        train.X,
        train.y,
        max_iter=args.max_iter,
        cv_folds=args.cv_folds,
        random_seed=args.random_seed,
        class_weight=class_weight,
    )

    model = train_model(
        train,
        max_iter=args.max_iter,
        random_seed=args.random_seed,
        class_weight=class_weight,
    )

    threshold_info: dict[str, Any] = {"used_validation": False, "threshold": 0.5}
    validation_metrics: dict[str, Any] | None = None
    if val is not None and args.use_val_for_threshold_tuning:
        LOGGER.info("Using validation split for threshold tuning (%s objective)", args.threshold_metric)
        val_scores = model.predict_proba(val.X)[:, 1]
        threshold_info = choose_threshold(
            val.y,
            val_scores,
            objective=args.threshold_metric,
            default_threshold=0.5,
        )
        validation_metrics = evaluate(val, val_scores, threshold=float(threshold_info["threshold"])).metrics
    elif val is not None:
        val_scores = model.predict_proba(val.X)[:, 1]
        validation_metrics = evaluate(val, val_scores, threshold=0.5).metrics
    elif args.use_val_for_threshold_tuning:
        LOGGER.warning("Validation threshold tuning requested, but no validation split was found. Using threshold=0.5")
        threshold_info = {
            "used_validation": False,
            "threshold": 0.5,
            "reason": "No validation split found",
        }

    test_scores = model.predict_proba(test.X)[:, 1]
    test_eval = evaluate(test, test_scores, threshold=float(threshold_info["threshold"]))

    metrics_payload: dict[str, Any] = {
        "model": "logistic_regression_baseline",
        "config": {
            "features_dir": str(features_dir),
            "output_dir": str(output_dir),
            "max_iter": int(args.max_iter),
            "cv_folds": int(args.cv_folds),
            "random_seed": int(args.random_seed),
            "class_weight": class_weight,
            "use_val_for_threshold_tuning": bool(args.use_val_for_threshold_tuning),
            "threshold_metric": args.threshold_metric,
        },
        "data": {
            "train_shape": list(train.X.shape),
            "val_shape": list(val.X.shape) if val is not None else None,
            "test_shape": list(test.X.shape),
            "train_class_counts": class_count_payload(train.y),
            "val_class_counts": class_count_payload(val.y) if val is not None else None,
            "test_class_counts": class_count_payload(test.y),
        },
        "train_cv": cv_summary,
        "threshold_selection": threshold_info,
        "validation_metrics": validation_metrics,
        "test_metrics": test_eval.metrics,
    }

    save_model_outputs(
        output_dir,
        model=model,
        metrics_payload=metrics_payload,
        test_eval=test_eval,
        model_filename="logreg_pipeline.joblib",
    )
    print_summary(train, val, test, threshold_info=threshold_info, cv_summary=cv_summary, test_metrics=test_eval.metrics)
    LOGGER.info("Saved model artifacts to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Example:
# python src/train_logreg.py --features-dir outputs/mfcc_features --output-dir outputs/logreg_results --use-val-for-threshold-tuning --max-iter 3000 --cv-folds 5 --random-seed 6140
