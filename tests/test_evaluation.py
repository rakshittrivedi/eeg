"""Tests for unified evaluation metrics, confusion matrices, ROC curves, and report generation."""

from __future__ import annotations

import os
import sys

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, ROOT_DIR)

from evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix_grid,
    plot_roc_curves,
)
from evaluation.report import generate_evaluation_report


class TestEvaluationMetrics:
    """Metric calculations and edge-case validations."""

    def test_binary_metrics_and_roc_auc(self):
        y_true = [0, 0, 1, 1, 0, 1]
        y_pred = [0, 1, 1, 1, 0, 0]
        y_prob = [0.1, 0.7, 0.9, 0.85, 0.2, 0.4]

        m = compute_classification_metrics(y_true, y_pred, y_prob)
        assert m["accuracy"] == pytest.approx(4 / 6)
        assert m["precision"] == pytest.approx(2 / 3)
        assert m["recall"] == pytest.approx(2 / 3)
        assert m["specificity"] == pytest.approx(2 / 3)
        assert m["f1_score"] == pytest.approx(2 / 3)
        assert m["confusion_matrix"] == [[2, 1], [1, 2]]
        assert 0.0 <= m["roc_auc"] <= 1.0

    def test_roc_auc_omitted_when_single_class_or_no_probs(self):
        m_no_prob = compute_classification_metrics([0, 1, 0, 1], [0, 1, 0, 1])
        assert m_no_prob["roc_auc"] is None

        m_single = compute_classification_metrics([1, 1, 1], [1, 1, 0], [0.9, 0.8, 0.3])
        assert m_single["roc_auc"] is None

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError, match="non-empty"):
            compute_classification_metrics([], [])
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_classification_metrics([0, 1], [0])


class TestEvaluationReportsAndPlots:
    """Confusion matrix grid, ROC curves, and Markdown report generation."""

    def test_generate_evaluation_report(self, tmp_path):
        preds = {
            "EEGNet": {
                "y_true": [0, 0, 1, 1, 0, 1],
                "y_pred": [0, 0, 1, 1, 0, 1],
                "y_prob": [0.1, 0.2, 0.9, 0.85, 0.15, 0.95],
            },
            "DQN": {
                "y_true": [0, 0, 1, 1, 0, 1],
                "y_pred": [0, 1, 1, 1, 0, 0],
                "y_prob": [0.2, 0.6, 0.8, 0.75, 0.3, 0.4],
            },
        }
        df, report_path = generate_evaluation_report(
            preds, str(tmp_path), dataset_label="Synthetic Smoke Split", seed=42
        )
        assert len(df) == 2
        assert os.path.isfile(report_path)
        assert os.path.isfile(str(tmp_path / "evaluation_metrics.csv"))
        assert os.path.isfile(str(tmp_path / "evaluation_metrics.json"))
        assert os.path.isfile(str(tmp_path / "confusion_matrices.png"))
        assert os.path.isfile(str(tmp_path / "roc_curves.png"))

        text = open(report_path, encoding="utf-8").read()
        assert "EEGNet" in text
        assert "DQN" in text

    def test_plot_helpers_direct(self, tmp_path):
        cm_res = {"M1": {"accuracy": 0.9, "confusion_matrix": [[4, 1], [0, 5]]}}
        cm_path = plot_confusion_matrix_grid(cm_res, str(tmp_path / "cm.png"))
        assert os.path.isfile(cm_path)

        roc_none = plot_roc_curves({"M1": {"y_true": [0, 1]}}, str(tmp_path / "roc.png"))
        assert roc_none is None
