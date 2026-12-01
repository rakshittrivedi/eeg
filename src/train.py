"""Leakage-free supervised baseline training for PD vs HC EEG classification."""

from __future__ import annotations

import logging
import os
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import FEATURES, FINAL_DATASET_PATH, MODELS_DIR, SEED, TEST_SIZE

logger = logging.getLogger(__name__)


def resolve_label_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a canonical `label` column exists in `df`."""
    if "label" in df.columns:
        return df
    df = df.copy()
    if "label_x" in df.columns:
        df["label"] = df["label_x"]
    elif "label_y" in df.columns:
        df["label"] = df["label_y"]
    else:
        raise ValueError(f"No label column found. Columns={df.columns.tolist()}")
    return df


def build_supervised_models(seed: int = SEED) -> Dict[str, Pipeline]:
    """Create leakage-free sklearn Pipelines (median imputer + standardizer + estimator)."""
    estimators = {
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=3, random_state=seed
        ),
        "SVM": SVC(kernel="linear", C=0.5, probability=True, random_state=seed),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "RidgeClassifier": RidgeClassifier(random_state=seed),
    }
    return {
        name: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", est),
            ]
        )
        for name, est in estimators.items()
    }


def train_models(
    X: np.ndarray,
    y: np.ndarray,
    models_dir: str = MODELS_DIR,
    seed: int = SEED,
) -> Dict[str, Pipeline]:
    """Train classical supervised pipelines without train/test leakage."""
    os.makedirs(models_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
    )

    models = build_supervised_models(seed=seed)
    results = []
    trained: Dict[str, Pipeline] = {}

    for name, pipeline in models.items():
        logger.info("Training %s", name)
        pipeline.fit(X_train, y_train)
        train_acc = float(pipeline.score(X_train, y_train))
        test_acc = float(pipeline.score(X_test, y_test))

        joblib.dump(pipeline, os.path.join(models_dir, f"{name}.pkl"))
        trained[name] = pipeline
        results.append(
            {
                "Model": name,
                "Train Accuracy": round(train_acc, 4),
                "Test Accuracy": round(test_acc, 4),
                "Gap": round(train_acc - test_acc, 4),
            }
        )
        logger.info("%s | train_acc=%.4f | test_acc=%.4f", name, train_acc, test_acc)

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(models_dir, "model_comparison.csv"), index=False)
    return trained


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = resolve_label_column(pd.read_csv(FINAL_DATASET_PATH))
    available = [c for c in FEATURES if c in df.columns]
    X = df[available].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)

    train_models(X, y)
    logger.info("Training complete.")
