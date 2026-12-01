"""Unified model evaluation metrics, diagnostic plots, and reporting."""

from evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix_grid,
    plot_roc_curves,
)
from evaluation.report import generate_evaluation_report

__all__ = [
    "compute_classification_metrics",
    "plot_confusion_matrix_grid",
    "plot_roc_curves",
    "generate_evaluation_report",
]
