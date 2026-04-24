from __future__ import annotations

import argparse
import copy
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from project_paths import MLP_RESULTS_DIR, MFCC_FEATURES_DIR, MPLCONFIG_DIR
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
except ImportError:
    from src.project_paths import MLP_RESULTS_DIR, MFCC_FEATURES_DIR, MPLCONFIG_DIR
    from src.classifier_common import (
        SplitData,
        class_count_payload,
        choose_threshold,
        ensure_compatible_shapes,
        evaluate,
        format_metric,
        load_split,
        save_model_outputs,
    )

MPLCONFIGDIR = MPLCONFIG_DIR
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_FEATURES_DIR = MFCC_FEATURES_DIR
DEFAULT_OUTPUT_DIR = MLP_RESULTS_DIR
DEFAULT_BATCH_SIZE = 128
DEFAULT_PATIENCE = 20
LOGGER = logging.getLogger("train_mlp")


@dataclass(frozen=True)
class TrainingConfig:
    input_dim: int
    hidden_layers: tuple[int, ...]
    alpha: float
    learning_rate: float
    max_epochs: int
    random_seed: int


@dataclass(frozen=True)
class FoldMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


class TorchMLPNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_layers: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())
            in_features = hidden_size
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


class TorchMLPArtifact:
    def __init__(
        self,
        *,
        scaler: StandardScaler,
        input_dim: int,
        hidden_layers: tuple[int, ...],
        state_dict_arrays: dict[str, np.ndarray],
    ) -> None:
        self.scaler = scaler
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.state_dict_arrays = state_dict_arrays

    def _build_model(self) -> TorchMLPNetwork:
        model = TorchMLPNetwork(self.input_dim, self.hidden_layers)
        state_dict = {
            key: torch.from_numpy(value.copy())
            for key, value in self.state_dict_arrays.items()
        }
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        model = self._build_model()
        X_array = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler.transform(X_array).astype(np.float32, copy=False)
        tensor = torch.from_numpy(X_scaled)

        batches: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, tensor.shape[0], 1024):
                batch = tensor[start : start + 1024]
                logits = model(batch)
                probs = torch.sigmoid(logits).cpu().numpy()
                batches.append(probs)

        positive_scores = np.concatenate(batches, axis=0) if batches else np.empty((0,), dtype=np.float32)
        positive_scores = positive_scores.astype(np.float64, copy=False)
        return np.column_stack([1.0 - positive_scores, positive_scores])


def artifact_to_payload(artifact: TorchMLPArtifact) -> dict[str, Any]:
    return {
        "backend": "pytorch",
        "artifact_type": "mlp_dnn",
        "scaler": artifact.scaler,
        "input_dim": artifact.input_dim,
        "hidden_layers": artifact.hidden_layers,
        "state_dict_arrays": artifact.state_dict_arrays,
    }


def artifact_from_payload(payload: dict[str, Any]) -> TorchMLPArtifact:
    return TorchMLPArtifact(
        scaler=payload["scaler"],
        input_dim=int(payload["input_dim"]),
        hidden_layers=tuple(int(value) for value in payload["hidden_layers"]),
        state_dict_arrays={
            str(key): np.asarray(value)
            for key, value in payload["state_dict_arrays"].items()
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a PyTorch MLP-based DNN baseline on saved MFCC feature arrays.",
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
        default=500,
        help="Maximum training epochs for the PyTorch MLP. Default: 500",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of train-only CV folds for PyTorch MLP hyper-parameter search. Default: 5",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=6140,
        help="Random seed for CV shuffling and PyTorch initialization. Default: 6140",
    )
    parser.add_argument(
        "--hidden-layer-configs",
        default="128x64,64x32,128x64x32",
        help="Comma-separated hidden-layer configs. Use x to separate layer sizes. Default: 128x64,64x32,128x64x32",
    )
    parser.add_argument(
        "--alpha-values",
        default="0.0001,0.001,0.01",
        help="Comma-separated L2 weight-decay values. Default: 0.0001,0.001,0.01",
    )
    parser.add_argument(
        "--learning-rate-values",
        default="0.001,0.0005",
        help="Comma-separated Adam learning-rate values. Default: 0.001,0.0005",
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
    if args.max_iter <= 0:
        raise ValueError(f"--max-iter must be positive, got {args.max_iter}")
    if args.cv_folds < 2:
        raise ValueError(f"--cv-folds must be at least 2, got {args.cv_folds}")


def parse_hidden_layer_configs(raw_text: str) -> list[tuple[int, ...]]:
    configs: list[tuple[int, ...]] = []
    for token in raw_text.split(","):
        token = token.strip()
        if not token:
            continue
        parts = [part.strip() for part in token.replace("-", "x").split("x") if part.strip()]
        if not parts:
            continue
        config = tuple(int(part) for part in parts)
        if any(value <= 0 for value in config):
            raise ValueError(f"Hidden-layer sizes must be positive, got {config}")
        configs.append(config)
    if not configs:
        raise ValueError("At least one hidden-layer config must be provided")
    return configs


def parse_float_values(raw_text: str, *, name: str) -> list[float]:
    values: list[float] = []
    for token in raw_text.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if value <= 0:
            raise ValueError(f"{name} values must be positive, got {value}")
        values.append(value)
    if not values:
        raise ValueError(f"At least one {name} value must be provided")
    return values


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_config(
    *,
    input_dim: int,
    hidden_layers: tuple[int, ...],
    alpha: float,
    learning_rate: float,
    max_epochs: int,
    random_seed: int,
) -> TrainingConfig:
    return TrainingConfig(
        input_dim=input_dim,
        hidden_layers=hidden_layers,
        alpha=alpha,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        random_seed=random_seed,
    )


def build_model(config: TrainingConfig) -> TorchMLPNetwork:
    return TorchMLPNetwork(config.input_dim, config.hidden_layers)


def make_tensor_loader(X: np.ndarray, y: np.ndarray, *, shuffle: bool, seed: int) -> DataLoader:
    X_tensor = torch.from_numpy(X.astype(np.float32, copy=False))
    y_tensor = torch.from_numpy(y.astype(np.float32, copy=False))
    dataset = TensorDataset(X_tensor, y_tensor)
    generator = torch.Generator()
    generator.manual_seed(seed)
    batch_size = min(DEFAULT_BATCH_SIZE, max(1, len(dataset)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, *, threshold: float = 0.5) -> FoldMetrics:
    y_pred = (y_score >= threshold).astype(np.int64)
    return FoldMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_score)),
    )


def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_loss = 0.0
    total_examples = 0
    with torch.no_grad():
        for batch_inputs, batch_targets in loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            logits = model(batch_inputs)
            loss = criterion(logits, batch_targets)
            batch_size = int(batch_inputs.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size
    return total_loss / max(total_examples, 1)


def split_for_early_stopping(
    X: np.ndarray,
    y: np.ndarray,
    *,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    class_counts = class_count_payload(y)
    if min(class_counts.values()) < 2 or len(y) < 40:
        return X, y, None, None

    X_train, X_stop, y_train, y_stop = train_test_split(
        X,
        y,
        test_size=0.1,
        stratify=y,
        random_state=random_seed,
    )
    return X_train, y_train, X_stop, y_stop


def train_torch_mlp(
    X: np.ndarray,
    y: np.ndarray,
    *,
    config: TrainingConfig,
    device: torch.device,
) -> TorchMLPArtifact:
    set_random_seed(config.random_seed)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32, copy=False)
    X_train, y_train, X_stop, y_stop = split_for_early_stopping(X_scaled, y, random_seed=config.random_seed)

    train_loader = make_tensor_loader(X_train, y_train, shuffle=True, seed=config.random_seed)
    stop_loader = (
        make_tensor_loader(X_stop, y_stop, shuffle=False, seed=config.random_seed)
        if X_stop is not None and y_stop is not None
        else None
    )

    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.alpha,
    )
    criterion = nn.BCEWithLogitsLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(config.max_epochs):
        model.train()
        for batch_inputs, batch_targets in train_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_inputs)
            loss = criterion(logits, batch_targets)
            loss.backward()
            optimizer.step()

        if stop_loader is None:
            best_state = copy.deepcopy(model.state_dict())
            continue

        stop_loss = evaluate_loss(model, stop_loader, device)
        if stop_loss + 1e-6 < best_loss:
            best_loss = stop_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= DEFAULT_PATIENCE:
                break

    model.load_state_dict(best_state)
    state_dict_arrays = {
        key: value.detach().cpu().numpy()
        for key, value in model.state_dict().items()
    }
    return TorchMLPArtifact(
        scaler=scaler,
        input_dim=config.input_dim,
        hidden_layers=config.hidden_layers,
        state_dict_arrays=state_dict_arrays,
    )


def summarize_cv_metrics(metrics_by_fold: list[FoldMetrics]) -> dict[str, dict[str, float]]:
    metrics_summary: dict[str, dict[str, float]] = {}
    for metric_name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        values = np.asarray([getattr(item, metric_name) for item in metrics_by_fold], dtype=np.float64)
        metrics_summary[metric_name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
    return metrics_summary


def choose_model_key(
    summary: dict[str, dict[str, float]],
    *,
    refit_metric: str,
) -> tuple[float, float, float, float]:
    return (
        float(summary[refit_metric]["mean"]),
        float(summary["roc_auc"]["mean"]),
        float(summary["f1"]["mean"]),
        float(summary["recall"]["mean"]),
    )


def tune_hyperparameters(
    train: SplitData,
    *,
    cv_folds: int,
    random_seed: int,
    max_iter: int,
    hidden_layer_configs: list[tuple[int, ...]],
    alpha_values: list[float],
    learning_rate_values: list[float],
    refit_metric: str,
) -> tuple[TorchMLPArtifact, dict[str, Any]]:
    min_class_count = min(class_count_payload(train.y).values())
    effective_folds = min(cv_folds, min_class_count)
    if effective_folds < 2:
        raise ValueError(
            f"Not enough samples per class for CV tuning: min_class_count={min_class_count}"
        )

    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)
    device = get_device()
    combinations = [
        (hidden_layers, alpha, learning_rate)
        for hidden_layers in hidden_layer_configs
        for alpha in alpha_values
        for learning_rate in learning_rate_values
    ]

    LOGGER.info(
        "Running %d-fold PyTorch MLP grid search over %d hyper-parameter combinations on %s",
        effective_folds,
        len(combinations),
        device,
    )

    best_model: TorchMLPArtifact | None = None
    best_summary: dict[str, Any] | None = None
    best_key: tuple[float, float, float, float] | None = None

    for combo_index, (hidden_layers, alpha, learning_rate) in enumerate(combinations, start=1):
        fold_metrics: list[FoldMetrics] = []
        LOGGER.info(
            "PyTorch MLP config %d/%d: hidden=%s alpha=%s lr=%s",
            combo_index,
            len(combinations),
            hidden_layers,
            alpha,
            learning_rate,
        )
        for fold_index, (train_idx, val_idx) in enumerate(cv.split(train.X, train.y), start=1):
            config = make_config(
                input_dim=train.X.shape[1],
                hidden_layers=hidden_layers,
                alpha=alpha,
                learning_rate=learning_rate,
                max_epochs=max_iter,
                random_seed=random_seed + combo_index * 100 + fold_index,
            )
            artifact = train_torch_mlp(
                train.X[train_idx],
                train.y[train_idx],
                config=config,
                device=device,
            )
            y_score = artifact.predict_proba(train.X[val_idx])[:, 1]
            fold_metrics.append(compute_binary_metrics(train.y[val_idx], y_score, threshold=0.5))

        cv_metrics = summarize_cv_metrics(fold_metrics)
        candidate_summary = {
            "used": True,
            "n_splits": int(effective_folds),
            "refit_metric": refit_metric,
            "best_params": {
                "mlp__hidden_layer_sizes": hidden_layers,
                "mlp__alpha": alpha,
                "mlp__learning_rate_init": learning_rate,
            },
            "best_score": float(cv_metrics[refit_metric]["mean"]),
            "best_cv_metrics": cv_metrics,
        }
        candidate_key = choose_model_key(cv_metrics, refit_metric=refit_metric)

        if best_key is None or candidate_key > best_key:
            final_config = make_config(
                input_dim=train.X.shape[1],
                hidden_layers=hidden_layers,
                alpha=alpha,
                learning_rate=learning_rate,
                max_epochs=max_iter,
                random_seed=random_seed,
            )
            best_model = train_torch_mlp(train.X, train.y, config=final_config, device=device)
            best_summary = candidate_summary
            best_key = candidate_key

    if best_model is None or best_summary is None:
        raise RuntimeError("PyTorch MLP tuning failed to produce a model")
    return best_model, best_summary


def print_summary(
    train: SplitData,
    val: SplitData | None,
    test: SplitData,
    *,
    tuning_summary: dict[str, Any],
    threshold_info: dict[str, Any],
    test_metrics: dict[str, Any],
) -> None:
    print("PyTorch MLP DNN model")
    print(
        f"train={train.X.shape}, "
        f"val={val.X.shape if val is not None else 'missing'}, "
        f"test={test.X.shape}"
    )
    best_params = tuning_summary["best_params"]
    print(
        "best CV params: "
        f"hidden={best_params['mlp__hidden_layer_sizes']}, "
        f"alpha={best_params['mlp__alpha']}, "
        f"lr={best_params['mlp__learning_rate_init']}"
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

    hidden_layer_configs = parse_hidden_layer_configs(args.hidden_layer_configs)
    alpha_values = parse_float_values(args.alpha_values, name="alpha")
    learning_rate_values = parse_float_values(args.learning_rate_values, name="learning-rate")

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
        max_iter=args.max_iter,
        hidden_layer_configs=hidden_layer_configs,
        alpha_values=alpha_values,
        learning_rate_values=learning_rate_values,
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
        "model": "mlp_dnn",
        "config": {
            "features_dir": str(features_dir),
            "output_dir": str(output_dir),
            "backend": "pytorch",
            "max_iter": int(args.max_iter),
            "cv_folds": int(args.cv_folds),
            "random_seed": int(args.random_seed),
            "hidden_layer_configs": hidden_layer_configs,
            "alpha_values": alpha_values,
            "learning_rate_values": learning_rate_values,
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
        model=artifact_to_payload(model),
        metrics_payload=metrics_payload,
        test_eval=test_eval,
        model_filename="mlp_pipeline.joblib",
    )
    print_summary(train, val, test, tuning_summary=tuning_summary, threshold_info=threshold_info, test_metrics=test_eval.metrics)
    LOGGER.info("Saved model artifacts to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Example:
# python src/train_mlp.py --features-dir outputs/mfcc_features --output-dir outputs/mlp_results --use-val-for-threshold-tuning --max-iter 500 --cv-folds 5 --random-seed 6140
