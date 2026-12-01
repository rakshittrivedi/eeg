"""Stratified Monte Carlo cross-validation and model health auditing."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

from config import FEATURES, FINAL_DATASET_PATH, MODELS_DIR, MONTE_CARLO_RUNS, SEED, TEST_SIZE
from train import build_supervised_models, resolve_label_column

logger = logging.getLogger(__name__)
OUTPUT_DIR = MODELS_DIR


def audit_model(
    train_acc: float,
    test_acc: float,
    std_acc: float,
    precision: float,
    recall: float,
    f1: float,
    auc: Optional[float] = None,
) -> Tuple[str, List[str]]:
    """Run rule-based diagnostic checks on model generalization and metrics."""
    warnings: List[str] = []
    gap = train_acc - test_acc

    if train_acc > 0.95 and gap > 0.10:
        warnings.append("SEVERE OVERFITTING")
    elif gap > 0.05:
        warnings.append("MODERATE OVERFITTING")

    if train_acc < 0.70 and test_acc < 0.70:
        warnings.append("UNDERFITTING")

    if std_acc > 0.08:
        warnings.append("HIGH VARIANCE")

    if precision < 0.70:
        warnings.append("LOW PRECISION")
    if recall < 0.70:
        warnings.append("LOW RECALL")
    if f1 < 0.70:
        warnings.append("LOW F1")

    if auc is not None:
        if auc < 0.60:
            warnings.append("VERY POOR AUC")
        elif auc < 0.75:
            warnings.append("WEAK AUC")

    if not warnings:
        verdict = "HEALTHY MODEL"
    elif len(warnings) <= 2:
        verdict = "ACCEPTABLE MODEL"
    else:
        verdict = "POOR MODEL"

    return verdict, warnings


def monte_carlo(
    models: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    runs: int = 20,
    output_dir: str = OUTPUT_DIR,
    seed: int = SEED,
) -> pd.DataFrame:
    """Evaluate models over reproducible stratified Monte Carlo splits."""
    os.makedirs(output_dir, exist_ok=True)
    splitter = StratifiedShuffleSplit(
        n_splits=runs, test_size=TEST_SIZE, random_state=seed
    )
    splits = list(splitter.split(X, y))
    results = []

    for name, model in models.items():
        logger.info("Evaluating %s (%d runs)", name, runs)
        train_scores, test_scores = [], []
        precision_scores, recall_scores, f1_scores, auc_scores = [], [], [], []

        for train_idx, test_idx in splits:
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            current_model = clone(model)
            current_model.fit(X_train, y_train)

            train_pred = current_model.predict(X_train)
            test_pred = current_model.predict(X_test)

            train_scores.append(accuracy_score(y_train, train_pred))
            test_scores.append(accuracy_score(y_test, test_pred))
            precision_scores.append(precision_score(y_test, test_pred, zero_division=0))
            recall_scores.append(recall_score(y_test, test_pred, zero_division=0))
            f1_scores.append(f1_score(y_test, test_pred, zero_division=0))

            if len(np.unique(y_test)) > 1:
                try:
                    if hasattr(current_model, "predict_proba"):
                        scores = current_model.predict_proba(X_test)[:, 1]
                    elif hasattr(current_model, "decision_function"):
                        scores = current_model.decision_function(X_test)
                    else:
                        scores = None
                    if scores is not None:
                        auc_scores.append(roc_auc_score(y_test, scores))
                except Exception:
                    pass

        train_mean = float(np.mean(train_scores))
        test_mean = float(np.mean(test_scores))
        train_std = float(np.std(train_scores))
        test_std = float(np.std(test_scores))
        precision = float(np.mean(precision_scores))
        recall = float(np.mean(recall_scores))
        f1 = float(np.mean(f1_scores))
        auc = float(np.mean(auc_scores)) if auc_scores else None

        verdict, warnings = audit_model(
            train_mean, test_mean, test_std, precision, recall, f1, auc
        )
        gap = train_mean - test_mean

        result = {
            "Model": name,
            "Train Accuracy": round(train_mean, 4),
            "Train Std": round(train_std, 4),
            "Test Accuracy": round(test_mean, 4),
            "Test Std": round(test_std, 4),
            "Gap": round(gap, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1": round(f1, 4),
            "ROC AUC": round(auc, 4) if auc is not None else None,
            "Verdict": verdict,
            "Warnings": "; ".join(warnings),
        }
        results.append(result)
        logger.info("%s | train=%.4f | test=%.4f | verdict=%s", name, train_mean, test_mean, verdict)

    results_df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "monte_carlo_results.csv")
    json_path = os.path.join(output_dir, "monte_carlo_results.json")

    results_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    logger.info("Saved Monte Carlo results to %s and %s", csv_path, json_path)
    return results_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = resolve_label_column(pd.read_csv(FINAL_DATASET_PATH))
    available = [c for c in FEATURES if c in df.columns]
    X = df[available].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)

    models = build_supervised_models(seed=SEED)
    monte_carlo(models, X, y, runs=MONTE_CARLO_RUNS, seed=SEED)
