"""Reproducible academic benchmark runner across Deep EEG, Classical ML, and RL models."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from benchmark.synthetic_eeg import generate_synthetic_eeg_cohort, subject_grouped_split
from config import EEG_FEATURES, RL_CONFIG
from models.eeg_baselines import (
    create_baseline_model,
    evaluate_pytorch_classifier,
    train_pytorch_classifier,
)
from rl_environment import EEGEnvironment
from rl_evaluation import evaluate_rl_agent
from rl_training import create_agent
from rl_utils import set_random_seeds
from train import build_supervised_models

logger = logging.getLogger(__name__)


def run_benchmark_suite(
    output_dir: str = os.path.join(ROOT_DIR, "baseline_results"),
    seed: int = 42,
    dl_epochs: int = 15,
    rl_episodes: int = 40,
    n_subjects: int = 24,
) -> pd.DataFrame:
    """Execute reproducible benchmark across Deep EEG, Classical ML, and RL agents."""
    os.makedirs(output_dir, exist_ok=True)
    set_random_seeds(seed)

    logger.info("Generating synthetic EEG benchmark cohort (n_subjects=%d, seed=%d)...", n_subjects, seed)
    dataset = generate_synthetic_eeg_cohort(
        n_subjects=n_subjects,
        epochs_per_subject=6,
        n_channels=16,
        epoch_sec=2.0,
        sfreq=128.0,
        seed=seed,
    )
    train_idx, test_idx = subject_grouped_split(dataset, test_size=0.25, seed=seed)

    X_ep_train, y_train = dataset.epochs[train_idx], dataset.labels[train_idx]
    X_ep_test, y_test = dataset.epochs[test_idx], dataset.labels[test_idx]
    X_tab_train = dataset.features_df.iloc[train_idx][EEG_FEATURES].to_numpy(dtype=np.float32)
    X_tab_test = dataset.features_df.iloc[test_idx][EEG_FEATURES].to_numpy(dtype=np.float32)

    records: List[Dict[str, Any]] = []
    n_channels = X_ep_train.shape[1]
    n_times = X_ep_train.shape[2]

    # 1. Deep Learning EEG Baselines
    for model_name in ("EEGNet", "DeepConvNet", "ShallowConvNet"):
        set_random_seeds(seed)
        model = create_baseline_model(model_name, n_channels=n_channels, n_times=n_times, n_classes=2)
        train_info = train_pytorch_classifier(
            model, X_ep_train, y_train, epochs=dl_epochs, batch_size=16, lr=1e-3, seed=seed
        )
        metrics = evaluate_pytorch_classifier(
            model,
            X_ep_test,
            y_test,
            norm_mean=train_info["norm_mean"],
            norm_std=train_info["norm_std"],
        )
        records.append(
            {
                "Model": model_name,
                "Family": "DeepEEG",
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1_Score": round(metrics["f1_score"], 4),
                "ROC_AUC": round(metrics["roc_auc"], 4),
                "Training_Time_Sec": round(train_info["training_time_sec"], 3),
                "Dataset": "Synthetic-SubjectGrouped",
                "Seed": seed,
            }
        )

    # 2. Classical Supervised Baselines
    for clf_name, pipeline in build_supervised_models(seed=seed).items():
        t0 = time.time()
        pipeline.fit(X_tab_train, y_train)
        elapsed = time.time() - t0
        y_pred = pipeline.predict(X_tab_test)
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_tab_test)[:, 1]
        elif hasattr(pipeline, "decision_function"):
            y_prob = pipeline.decision_function(X_tab_test)
        else:
            y_prob = y_pred
        auc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else float(accuracy_score(y_test, y_pred))
        records.append(
            {
                "Model": clf_name,
                "Family": "ClassicalML",
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "F1_Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "ROC_AUC": round(auc, 4),
                "Training_Time_Sec": round(elapsed, 3),
                "Dataset": "Synthetic-SubjectGrouped",
                "Seed": seed,
            }
        )

    # 3. Reinforcement Learning Agents (Contextual-Bandit Mode)
    for algo in ("DQN", "PPO", "A2C"):
        set_random_seeds(seed)
        env = EEGEnvironment(
            X_tab_train, y_train, mode="train", shuffle=True, seed=seed, bandit_mode=True
        )
        scaler, medians = env.get_normalization_state()
        cfg = dict(RL_CONFIG[algo])
        cfg["bandit_mode"] = True
        if algo == "DQN":
            cfg["buffer_size"] = 500
            cfg["batch_size"] = 16
        elif algo == "PPO":
            cfg["trajectory_length"] = len(X_tab_train)
            cfg["batch_size"] = 16
            cfg["num_epochs"] = 4

        agent = create_agent(algo, X_tab_train.shape[1], 2, cfg)
        t0 = time.time()
        agent.train(env, num_episodes=rl_episodes)
        elapsed = time.time() - t0
        metrics = evaluate_rl_agent(agent, X_tab_test, y_test, scaler=scaler, medians=medians)
        records.append(
            {
                "Model": algo,
                "Family": "RL",
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1_Score": round(metrics["f1_score"], 4),
                "ROC_AUC": round(metrics["roc_auc"], 4),
                "Training_Time_Sec": round(elapsed, 3),
                "Dataset": "Synthetic-SubjectGrouped",
                "Seed": seed,
            }
        )

    df = pd.DataFrame(records).sort_values(["F1_Score", "Accuracy"], ascending=False)
    csv_path = os.path.join(output_dir, "benchmark_metrics.csv")
    json_path = os.path.join(output_dir, "benchmark_summary.json")
    report_path = os.path.join(output_dir, "BENCHMARK_REPORT.md")

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": "Synthetic-SubjectGrouped",
                "note": "Generated from benchmark/synthetic_eeg.py because raw clinical .bdf data is not included in the repo.",
                "n_subjects": n_subjects,
                "train_epochs": int(len(train_idx)),
                "test_epochs": int(len(test_idx)),
                "seed": seed,
                "results": df.to_dict(orient="records"),
            },
            fh,
            indent=2,
        )

    table_lines = [
        "| Model | Family | Accuracy | Precision | Recall | F1 | ROC-AUC | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in df.to_dict(orient="records"):
        table_lines.append(
            f"| {row['Model']} | {row['Family']} | {row['Accuracy']:.4f} | "
            f"{row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1_Score']:.4f} | "
            f"{row['ROC_AUC']:.4f} | {row['Training_Time_Sec']:.3f} |"
        )

    report_md = "\n".join(
        [
            "# Baseline Benchmark Results",
            "",
            "> **Provenance Notice:** Executed on the deterministic synthetic EEG cohort (`benchmark/synthetic_eeg.py`) using a subject-grouped train/test split (`n_subjects=24`, `epochs_per_subject=6`, `16 channels`, `128 Hz`, `seed=42`). These numbers verify pipeline execution and relative baseline behavior; they are **not** clinical PD diagnostic results.",
            "",
            "## Observed Comparison Table",
            "",
            *table_lines,
            "",
        ]
    )
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report_md)

    logger.info("Benchmark complete. Saved results to %s", output_dir)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    results_df = run_benchmark_suite()
    print(results_df.to_string(index=False))
