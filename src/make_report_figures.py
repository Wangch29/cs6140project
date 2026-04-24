"""Generate combined figures for the final report.

Produces three PNGs under report/figures/:
- combined_roc.png: overlaid ROC curves for LogReg / SVM / MLP on the test split
- confusion_matrices.png: 1x3 confusion-matrix heatmaps
- metric_barplot.png: grouped bar chart of test-set metrics

Inputs are the test_predictions.csv and metrics.json files in outputs/*_results/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from project_paths import (
    LOGREG_RESULTS_DIR,
    MLP_RESULTS_DIR,
    MPLCONFIG_DIR,
    REPO_ROOT,
    SVM_RESULTS_DIR,
)

MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

REPORT_FIG_DIR = REPO_ROOT / "report" / "figures"

MODELS = [
    ("Logistic Regression", LOGREG_RESULTS_DIR, "#1f77b4"),
    ("RBF-SVM", SVM_RESULTS_DIR, "#d62728"),
    ("MLP DNN (PyTorch)", MLP_RESULTS_DIR, "#2ca02c"),
]


def load_payload(result_dir: Path) -> tuple[pd.DataFrame, dict]:
    preds = pd.read_csv(result_dir / "test_predictions.csv")
    metrics = json.loads((result_dir / "metrics.json").read_text())
    return preds, metrics


def plot_combined_roc(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for name, result_dir, color in MODELS:
        preds, metrics = load_payload(result_dir)
        fpr, tpr, _ = roc_curve(preds["y_true"], preds["y_score"])
        auc = metrics["test_metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})", color=color, linewidth=2.0)
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.0, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Test-set ROC curves")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle=":", linewidth=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_confusion_matrices(output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    for ax, (name, result_dir, _) in zip(axes, MODELS):
        _, metrics = load_payload(result_dir)
        cm = np.asarray(metrics["test_metrics"]["confusion_matrix"], dtype=int)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred 0", "pred 1"])
        ax.set_yticklabels(["true 0", "true 1"])
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=14)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Test-set confusion matrices (threshold tuned on validation)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_metric_barplot(output_path: Path) -> None:
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows: list[dict] = []
    for name, result_dir, _ in MODELS:
        _, metrics = load_payload(result_dir)
        entry = {"model": name}
        for metric in metric_names:
            entry[metric] = metrics["test_metrics"][metric]
        rows.append(entry)
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(metric_names))
    width = 0.25
    for i, row in df.iterrows():
        values = [row[m] for m in metric_names]
        offset = (i - 1) * width
        ax.bar(x + offset, values, width=width, label=row["model"])
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "-") for m in metric_names])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Test-set metric comparison")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> int:
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_combined_roc(REPORT_FIG_DIR / "combined_roc.png")
    plot_confusion_matrices(REPORT_FIG_DIR / "confusion_matrices.png")
    plot_metric_barplot(REPORT_FIG_DIR / "metric_barplot.png")
    print(f"Saved report figures under {REPORT_FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
