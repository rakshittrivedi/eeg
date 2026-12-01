"""RL agent evaluation, convergence analysis, and model comparison."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from rl_agent import RLAgent
from rl_environment import EEGEnvironment

logger = logging.getLogger(__name__)


def evaluate_rl_agent(
    agent: RLAgent,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    scaler: Optional[StandardScaler] = None,
    medians: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate a trained RL agent on the test set in greedy mode.

    Uses `predict_proba(state)[1]` when available so ROC-AUC reflects
    continuous decision scores rather than hard binary predictions.
    """
    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Test set is empty. Provide at least one test sample.")

    env = EEGEnvironment(
        X_test,
        y_test,
        mode="test",
        scaler=scaler,
        medians=medians,
        shuffle=False,
    )
    predictions: List[int] = []
    prob_scores: List[float] = []
    true_labels: List[int] = []
    failed_predictions = 0

    state, _info = env.reset()
    done = False

    while not done:
        try:
            probs = agent.predict_proba(state)
            action = int(np.argmax(probs))
            prob_pos = float(probs[1]) if len(probs) > 1 else float(action)
        except Exception as exc:
            failed_predictions += 1
            logger.warning("Prediction failed at step %d: %s", len(predictions), exc)
            action = 0
            prob_pos = 0.5

        next_state, _reward, terminated, truncated, info = env.step(action)
        predictions.append(action)
        prob_scores.append(prob_pos)
        true_labels.append(int(info["true_label"]))
        state = next_state
        done = terminated or truncated

    if failed_predictions:
        logger.warning("Evaluation completed with %d failed predictions.", failed_predictions)

    y_true = np.array(true_labels)
    y_pred = np.array(predictions)
    y_prob = np.array(prob_scores, dtype=float)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "failed_predictions": failed_predictions,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist(),
    }

    try:
        if len(np.unique(y_true)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        else:
            metrics["roc_auc"] = float(metrics["accuracy"])
    except ValueError:
        metrics["roc_auc"] = float(metrics["accuracy"])

    return metrics


def analyze_convergence(
    history: Dict[str, List],
    algorithm: str,
) -> Dict[str, Any]:
    """Analyze training convergence from episode history."""
    rewards = np.array(history.get("episode_rewards", []), dtype=float)
    accuracies = history.get("episode_accuracies", [])

    if len(rewards) == 0:
        return {
            "convergence_episode": 0,
            "final_episode_reward": 0.0,
            "final_episode_accuracy": 0.0,
            "reward_stability": 0.0,
            "algorithm": algorithm,
        }

    window = min(50, len(rewards))
    if len(rewards) >= window:
        kernel = np.ones(window) / window
        ma_rewards = np.convolve(rewards, kernel, mode="valid")
    else:
        ma_rewards = rewards.copy()

    convergence_ep = len(rewards)
    stability_window = min(100, len(rewards))
    threshold = 0.02

    if len(ma_rewards) >= stability_window:
        for i in range(stability_window, len(ma_rewards)):
            segment = ma_rewards[i - stability_window : i]
            mean_val = np.mean(segment)
            rel_change = (
                np.std(segment) / abs(mean_val) if mean_val != 0 else np.std(segment)
            )
            if rel_change < threshold:
                convergence_ep = i + window
                break

    last_n = min(100, len(rewards))
    reward_stability = float(np.std(rewards[-last_n:]))

    return {
        "convergence_episode": int(convergence_ep),
        "final_episode_reward": float(rewards[-1]),
        "final_episode_accuracy": float(accuracies[-1] if accuracies else 0.0),
        "reward_stability": reward_stability,
        "algorithm": algorithm,
    }


def compare_models(
    supervised_results: pd.DataFrame,
    rl_results: Dict[str, Any],
) -> pd.DataFrame:
    """Build unified comparison table of supervised and RL models."""
    from config import OUTPUT_DIR

    rows: List[Dict[str, Any]] = []

    for _, row in supervised_results.iterrows():
        model_name = row.get("Model", "Unknown")
        rows.append(
            {
                "Model": model_name,
                "Model_Type": "Supervised",
                "Accuracy": float(row.get("Test Accuracy", row.get("Accuracy", 0.0))),
                "Precision": row.get("Precision", np.nan),
                "Recall": row.get("Recall", np.nan),
                "F1_Score": row.get("F1", row.get("F1_Score", np.nan)),
                "ROC_AUC": row.get("ROC AUC", row.get("ROC_AUC", np.nan)),
                "Training_Time": row.get("Training_Time", np.nan),
                "Convergence_Episode": "N/A",
            }
        )

    for algorithm, res in rl_results.items():
        metrics = res.get("test_metrics", {})
        rows.append(
            {
                "Model": algorithm,
                "Model_Type": "RL",
                "Accuracy": float(metrics.get("accuracy", 0.0)),
                "Precision": float(metrics.get("precision", 0.0)),
                "Recall": float(metrics.get("recall", 0.0)),
                "F1_Score": float(metrics.get("f1_score", 0.0)),
                "ROC_AUC": float(metrics.get("roc_auc", 0.0)),
                "Training_Time": float(res.get("training_time", 0.0)),
                "Convergence_Episode": res.get("convergence", {}).get(
                    "convergence_episode", "N/A"
                ),
            }
        )

    df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    save_path = os.path.join(OUTPUT_DIR, "models", "rl_vs_supervised_comparison.csv")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info("Comparison table saved to %s", save_path)
    return df
