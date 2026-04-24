from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

from project_paths import MPLCONFIG_DIR, MFCC_FEATURES_DIR, SVM_RESULTS_DIR

MPLCONFIGDIR = MPLCONFIG_DIR
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")

from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
DEFAULT_OUTPUT_DIR = SVM_RESULTS_DIR
LOGGER = logging.getLogger("train_svm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate an RBF-SVM model on saved MFCC feature arrays.",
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
        "--cv-folds",
        type=int,
        default=5,
        help="Number of train-only CV folds for SVM hyper-parameter search. Default: 5",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=6140,
        help="Random seed for CV shuffling. Default: 6140",
    )
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced"),
        default="balanced",
        help="SVC class_weight. Default: balanced",
    )
    parser.add_argument(
        "--c-values",
        default="0.1,1,10,100",
        help="Comma-separated grid of C values. Default: 0.1,1,10,100",
    )
    parser.add_argument(
        "--gamma-values",
        default="scale,0.001,0.01,0.1,1",
        help="Comma-separated grid of gamma values. Default: scale,0.001,0.01,0.1,1",
    )
    parser.add_argument(
        "--refit-metric",
        choices=("accuracy", "precision", "recall", "f1", "roc_auc"),
        default="recall",
        help="Metric used to choose the best hyper-parameters in CV. Default: recall",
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
    if args.cv_folds < 2:
        raise ValueError(f"--cv-folds must be at least 2, got {args.cv_folds}")


def parse_c_values(raw_text: str) -> list[float]:
    values: list[float] = []
    for token in raw_text.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if value <= 0:
            raise ValueError(f"C values must be positive, got {value}")
        values.append(value)
    if not values:
        raise ValueError("At least one C value must be provided")
    return values


def parse_gamma_values(raw_text: str) -> list[str | float]:
    values: list[str | float] = []
    for token in raw_text.split(","):
        token = token.strip()
        if not token:
            continue
        if token in {"scale", "auto"}:
            values.append(token)
            continue
        value = float(token)
        if value <= 0:
            raise ValueError(f"Numeric gamma values must be positive, got {value}")
        values.append(value)
    if not values:
        raise ValueError("At least one gamma value must be provided")
    return values


def build_pipeline(*, class_weight: str | None) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight=class_weight,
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


def tune_hyperparameters(
    train: SplitData,
    *,
    cv_folds: int,
    random_seed: int,
    class_weight: str | None,
    c_values: list[float],
    gamma_values: list[str | float],
    refit_metric: str,
) -> tuple[Pipeline, dict[str, Any]]:
    min_class_count = min(class_count_payload(train.y).values())
    effective_folds = min(cv_folds, min_class_count)
    if effective_folds < 2:
        raise ValueError(
            f"Not enough samples per class for CV tuning: min_class_count={min_class_count}"
        )

    scoring = build_scoring()
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)
    grid = GridSearchCV(
        estimator=build_pipeline(class_weight=class_weight),
        param_grid={"svm__C": c_values, "svm__gamma": gamma_values},
        scoring=scoring,
        refit=refit_metric,
        cv=cv,
        n_jobs=None,
        verbose=0,
        return_train_score=False,
        error_score="raise",
    )

    LOGGER.info(
        "Running %d-fold SVM grid search over %d hyper-parameter combinations",
        effective_folds,
        len(c_values) * len(gamma_values),
    )
    grid.fit(train.X, train.y)

    best_index = int(grid.best_index_)
    summary = {
        "used": True,
        "n_splits": int(effective_folds),
        "refit_metric": refit_metric,
        "best_params": {key: value for key, value in grid.best_params_.items()},
        "best_score": float(grid.best_score_),
        "best_cv_metrics": {
            metric_name: {
                "mean": float(grid.cv_results_[f"mean_test_{metric_name}"][best_index]),
                "std": float(grid.cv_results_[f"std_test_{metric_name}"][best_index]),
            }
            for metric_name in scoring
        },
    }
    return grid.best_estimator_, summary


def print_summary(
    train: SplitData,
    val: SplitData | None,
    test: SplitData,
    *,
    tuning_summary: dict[str, Any],
    threshold_info: dict[str, Any],
    test_metrics: dict[str, Any],
) -> None:
    print("RBF-SVM model")
    print(
        f"train={train.X.shape}, "
        f"val={val.X.shape if val is not None else 'missing'}, "
        f"test={test.X.shape}"
    )
    print(
        "best CV params: "
        f"C={tuning_summary['best_params']['svm__C']}, "
        f"gamma={tuning_summary['best_params']['svm__gamma']}"
    )
    print(
        "train CV: "
        f"roc_auc={format_metric(tuning_summary['best_cv_metrics']['roc_auc']['mean'])}, "
        f"recall={format_metric(tuning_summary['best_cv_metrics']['recall']['mean'])}, "
        f"f1={format_metric(tuning_summary['best_cv_metrics']['f1']['mean'])}"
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
    c_values = parse_c_values(args.c_values)
    gamma_values = parse_gamma_values(args.gamma_values)

    train = load_split(features_dir, "train", required=True)
    val = load_split(features_dir, "val", required=False)
    test = load_split(features_dir, "test", required=True)
    assert train is not None
    assert test is not None

    ensure_compatible_shapes(train, val, test)
    model, tuning_summary = tune_hyperparameters(
        train,
        cv_folds=args.cv_folds,
        random_seed=args.random_seed,
        class_weight=class_weight,
        c_values=c_values,
        gamma_values=gamma_values,
        refit_metric=args.refit_metric,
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
        "model": "rbf_svm",
        "config": {
            "features_dir": str(features_dir),
            "output_dir": str(output_dir),
            "cv_folds": int(args.cv_folds),
            "random_seed": int(args.random_seed),
            "class_weight": class_weight,
            "c_values": c_values,
            "gamma_values": gamma_values,
            "refit_metric": args.refit_metric,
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
        "train_cv": tuning_summary,
        "threshold_selection": threshold_info,
        "validation_metrics": validation_metrics,
        "test_metrics": test_eval.metrics,
    }

    save_model_outputs(
        output_dir,
        model=model,
        metrics_payload=metrics_payload,
        test_eval=test_eval,
        model_filename="svm_pipeline.joblib",
    )
    print_summary(train, val, test, tuning_summary=tuning_summary, threshold_info=threshold_info, test_metrics=test_eval.metrics)
    LOGGER.info("Saved model artifacts to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Example:
# python src/train_svm.py --features-dir outputs/mfcc_features --output-dir outputs/svm_results --use-val-for-threshold-tuning --cv-folds 5 --random-seed 6140
