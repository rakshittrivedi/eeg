"""Supervised baseline model training for PD vs HC EEG classification."""

from __future__ import annotations

import logging
import os
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import train_test_split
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


def train_models(
    X: np.ndarray,
    y: np.ndarray,
    models_dir: str = MODELS_DIR,
) -> Dict[str, object]:
    """Train classical supervised baselines and persist models and comparison CSV."""
    os.makedirs(models_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    models = {
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=3, random_state=SEED
        ),
        "SVM": SVC(kernel="linear", C=0.5, probability=True, random_state=SEED),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
        "RidgeClassifier": RidgeClassifier(random_state=SEED),
    }

    results = []
    trained: Dict[str, object] = {}

    for name, model in models.items():
        logger.info("Training %s", name)
        model.fit(X_train, y_train)
        train_acc = float(model.score(X_train, y_train))
        test_acc = float(model.score(X_test, y_test))

        joblib.dump(model, os.path.join(models_dir, f"{name}.pkl"))
        trained[name] = model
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
    X = df[available].fillna(0).values
    y = df["label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    train_models(X_scaled, y)
    logger.info("Training complete.")
