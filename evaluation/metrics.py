"""Comprehensive classification metrics and diagnostic plot generators."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_prob: Optional[Iterable[float]] = None,
    *,
    average: str = "binary",
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, Specificity, F1, Confusion Matrix, and ROC-AUC."""
    yt = np.asarray(list(y_true), dtype=int)
    yp = np.asarray(list(y_pred), dtype=int)

    if len(yt) == 0 or len(yp) == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} vs len(y_pred)={len(yp)}.")

    unique_classes = sorted(np.unique(np.concatenate([yt, yp])).tolist())
    labels = [0, 1] if set(unique_classes).issubset({0, 1}) else unique_classes
    cm = confusion_matrix(yt, yp, labels=labels)

    specificity: Optional[float] = None
    if cm.shape == (2, 2):
        tn, fp, _fn, _tp = cm.ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc: Optional[float] = None
    if y_prob is not None:
        scores = np.asarray(list(y_prob), dtype=float)
        if len(scores) != len(yt):
            raise ValueError(
                f"Length mismatch: len(y_prob)={len(scores)} vs len(y_true)={len(yt)}."
            )
        if len(np.unique(yt)) > 1 and np.all(np.isfinite(scores)):
            try:
                roc_auc = float(roc_auc_score(yt, scores))
            except ValueError as exc:
                logger.warning("ROC-AUC unavailable: %s", exc)
        else:
            logger.info("ROC-AUC omitted (requires >=2 classes and finite probability scores).")

    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, average=average, zero_division=0)),
        "recall": float(recall_score(yt, yp, average=average, zero_division=0)),
        "specificity": specificity,
        "f1_score": float(f1_score(yt, yp, average=average, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(yt)),
    }


def plot_confusion_matrix_grid(
    model_results: Dict[str, Dict[str, Any]],
    output_path: str,
    *,
    class_names: tuple[str, str] = ("HC", "PD"),
) -> str:
    """Render a multi-panel confusion matrix figure across evaluated models."""
    if not model_results:
        raise ValueError("model_results cannot be empty.")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    n = len(model_results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.0 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, (name, metrics) in zip(axes_arr, model_results.items(), strict=False):
        cm = np.asarray(metrics["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=list(class_names),
            yticklabels=list(class_names),
            ax=ax,
        )
        ax.set_title(f"{name} (Acc={metrics.get('accuracy', 0.0):.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes_arr[n:]:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_curves(
    model_predictions: Dict[str, Dict[str, Any]],
    output_path: str,
) -> Optional[str]:
    """Plot overlaid ROC curves for models with valid probability scores."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    plotted = 0

    for name, pred in model_predictions.items():
        y_true = pred.get("y_true")
        y_prob = pred.get("y_prob")
        if y_true is None or y_prob is None:
            continue
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_prob, dtype=float)
        if len(np.unique(yt)) < 2 or not np.all(np.isfinite(yp)):
            continue
        fpr, tpr, _ = roc_curve(yt, yp)
        auc_val = roc_auc_score(yt, yp)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.3f})")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path
