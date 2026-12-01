"""Evaluation report generator using EVALUATION_REPORT_TEMPLATE.md."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import pandas as pd

from evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix_grid,
    plot_roc_curves,
)

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "EVALUATION_REPORT_TEMPLATE.md")


def generate_evaluation_report(
    model_predictions: Dict[str, Dict[str, Any]],
    output_dir: str,
    *,
    dataset_label: str = "Held-Out Test Split",
    seed: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Compute all classification metrics, save plots/CSV/JSON, and render Markdown report.

    Parameters
    ----------
    model_predictions : dict
        Mapping ``model_name -> {"y_true": [...], "y_pred": [...], "y_prob": [...] (optional)}``.
    output_dir : str
        Destination directory for report artifacts.
    """
    if not model_predictions:
        raise ValueError("model_predictions cannot be empty.")

    os.makedirs(output_dir, exist_ok=True)
    computed: Dict[str, Dict[str, Any]] = {}
    rows = []

    for name, payload in model_predictions.items():
        m = compute_classification_metrics(
            payload["y_true"],
            payload["y_pred"],
            payload.get("y_prob"),
        )
        computed[name] = m
        rows.append(
            {
                "Model": name,
                "Accuracy": round(m["accuracy"], 4),
                "Balanced_Accuracy": round(m["balanced_accuracy"], 4),
                "Precision": round(m["precision"], 4),
                "Recall": round(m["recall"], 4),
                "Specificity": round(m["specificity"], 4) if m["specificity"] is not None else None,
                "F1_Score": round(m["f1_score"], 4),
                "ROC_AUC": round(m["roc_auc"], 4) if m["roc_auc"] is not None else None,
                "N_Samples": m["n_samples"],
            }
        )

    df = pd.DataFrame(rows).sort_values(["F1_Score", "Accuracy"], ascending=False)
    df.to_csv(os.path.join(output_dir, "evaluation_metrics.csv"), index=False)

    with open(os.path.join(output_dir, "evaluation_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(computed, fh, indent=2)

    cm_path = plot_confusion_matrix_grid(
        computed, os.path.join(output_dir, "confusion_matrices.png")
    )
    roc_path = plot_roc_curves(
        model_predictions, os.path.join(output_dir, "roc_curves.png")
    )

    # Render Markdown table
    table_lines = [
        "| Model | Accuracy | Balanced Acc | Precision | Recall | Specificity | F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in df.to_dict(orient="records"):
        spec_str = f"{r['Specificity']:.4f}" if pd.notna(r["Specificity"]) else "N/A"
        auc_str = f"{r['ROC_AUC']:.4f}" if pd.notna(r["ROC_AUC"]) else "N/A"
        table_lines.append(
            f"| {r['Model']} | {r['Accuracy']:.4f} | {r['Balanced_Accuracy']:.4f} | "
            f"{r['Precision']:.4f} | {r['Recall']:.4f} | {spec_str} | {r['F1_Score']:.4f} | {auc_str} |"
        )

    cm_lines = []
    for name, m in computed.items():
        cm_lines.append(f"- **{name}:** `{m['confusion_matrix']}`")

    with open(TEMPLATE_PATH, "r", encoding="utf-8") as fh:
        template = fh.read()

    rendered = (
        template.replace("{{TIMESTAMP}}", datetime.now(timezone.utc).isoformat())
        .replace("{{DATASET_LABEL}}", dataset_label)
        .replace("{{SEED}}", str(seed))
        .replace("{{METRICS_TABLE}}", "\n".join(table_lines))
        .replace("{{CONFUSION_MATRICES}}", "\n".join(cm_lines))
        .replace("{{CM_PLOT}}", os.path.basename(cm_path))
        .replace("{{ROC_PLOT}}", os.path.basename(roc_path) if roc_path else "N/A")
    )

    report_path = os.path.join(output_dir, "evaluation_report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(rendered)

    return df, report_path
