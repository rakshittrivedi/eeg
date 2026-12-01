"""
Pipeline entry point for RL agent training.

Invoked from main.py when RL_ENABLED=True in config.
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import FINAL_DATASET_PATH, RL_CONFIG
from rl_training import train_rl_agents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

FEATURES = [
    "age",
    "gender",
    "hand",
    "MMSE",
    "NAART",
    "disease_duration",
    "rl_deficits",
    "season",
    "delta",
    "theta",
    "alpha",
    "beta",
    "delta_theta_ratio",
    "alpha_theta_ratio",
    "beta_alpha_ratio",
    "mean",
    "std",
    "variance",
    "max",
    "min",
]


def load_train_test_split():
    """Load dataset and return train/test feature matrices."""
    if not os.path.isfile(FINAL_DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {FINAL_DATASET_PATH}. "
            "Run dataset pipeline steps first."
        )

    df = pd.read_csv(FINAL_DATASET_PATH)

    if "label" not in df.columns:
        if "label_x" in df.columns:
            df["label"] = df["label_x"]
        elif "label_y" in df.columns:
            df["label"] = df["label_y"]
        else:
            raise ValueError(
                f"No label column found. Columns={df.columns.tolist()}"
            )

    available_features = [f for f in FEATURES if f in df.columns]
    X = df[available_features].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RL_CONFIG["random_seed"],
        stratify=y,
    )


def main() -> None:
    if not RL_CONFIG.get("RL_ENABLED", False):
        logger.info("RL_ENABLED=False; skipping RL training.")
        return

    logger.info("Starting RL training pipeline...")
    X_train, X_test, y_train, y_test = load_train_test_split()

    results = train_rl_agents(
        X_train,
        y_train,
        X_test,
        y_test,
        RL_CONFIG,
    )

    for algorithm, res in results.items():
        acc = res["test_metrics"].get("accuracy", 0.0)
        logger.info(
            "%s complete | test accuracy=%.4f | model=%s",
            algorithm,
            acc,
            res["model_path"],
        )

    print("\nRL Training Complete")
    print(f"Algorithms trained: {list(results.keys())}")


if __name__ == "__main__":
    main()
