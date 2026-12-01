"""Explainability utilities: SHAP values, permutation feature importance, and EEG channel attribution."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

logger = logging.getLogger(__name__)


def _wrap_predict_positive_prob(model: Any) -> Callable[[np.ndarray], np.ndarray]:
    """Return a unified callable `f(X_2d) -> P(PD)` for sklearn, RLAgent, or callables."""
    if hasattr(model, "predict_proba"):
        # Check if RLAgent (expects 1-D state) vs sklearn (expects 2-D batch)
        def _fn(X: np.ndarray) -> np.ndarray:
            arr = np.asarray(X, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            try:
                out = model.predict_proba(arr)
                out_arr = np.asarray(out, dtype=float)
                if out_arr.ndim == 2:
                    return out_arr[:, 1] if out_arr.shape[1] > 1 else out_arr[:, 0]
            except Exception:
                pass
            return np.array([float(model.predict_proba(row)[1]) for row in arr], dtype=float)

        return _fn

    if callable(model):
        return model

    raise ValueError("Model must implement `predict_proba` or be callable.")


def compute_shap_importance(
    model: Any,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: List[str],
    *,
    nsamples: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute model-agnostic SHAP attributions using KernelExplainer.

    Returns a sorted importance DataFrame and raw `(n_samples, n_features)` SHAP values.
    """
    if len(X_background) == 0 or len(X_explain) == 0:
        raise ValueError("X_background and X_explain must be non-empty.")
    if X_explain.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: X has {X_explain.shape[1]} cols, "
            f"feature_names has {len(feature_names)}."
        )

    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X_background), size=min(25, len(X_background)), replace=False)
    bg = np.asarray(X_background[bg_idx], dtype=np.float64)
    eval_X = np.asarray(X_explain, dtype=np.float64)

    predict_fn = _wrap_predict_positive_prob(model)
    explainer = shap.KernelExplainer(predict_fn, bg)
    shap_values = np.asarray(explainer.shap_values(eval_X, nsamples=nsamples, silent=True), dtype=float)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)

    return df, shap_values


def compute_permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    *,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute seeded permutation feature importance (accuracy drop) for any classifier."""
    if len(X) == 0 or len(y) == 0:
        raise ValueError("X and y must be non-empty.")
    if X.shape[1] != len(feature_names):
        raise ValueError("Mismatch between X columns and feature_names.")

    predict_fn = _wrap_predict_positive_prob(model)
    base_probs = predict_fn(X)
    base_acc = float(accuracy_score(y, (base_probs >= 0.5).astype(int)))

    rng = np.random.default_rng(seed)
    rows = []

    for col_idx, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
            perm_probs = predict_fn(X_perm)
            perm_acc = float(accuracy_score(y, (perm_probs >= 0.5).astype(int)))
            drops.append(base_acc - perm_acc)

        rows.append(
            {
                "feature": name,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
            }
        )

    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False, ignore_index=True)


def compute_channel_importance(
    model: nn.Module,
    X_epochs: np.ndarray,
    y: np.ndarray,
    channel_names: Optional[List[str]] = None,
    *,
    method: str = "occlusion",
    norm_mean: Optional[np.ndarray] = None,
    norm_std: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Analyze EEG channel importance for PyTorch epoch models `(N, C, T)`.

    Parameters
    ----------
    method : {"occlusion", "saliency"}
        - ``"occlusion"``: measures probability/accuracy drop when zeroing channel `c`.
        - ``"saliency"``: mean absolute input gradient ``|d logit_1 / d X[:, c, :]|``.
    """
    if X_epochs.ndim != 3:
        raise ValueError(f"Expected 3-D epochs (N, C, T), got shape {X_epochs.shape}.")
    if method not in ("occlusion", "saliency"):
        raise ValueError(f"Unknown channel importance method {method!r}.")

    n_channels = X_epochs.shape[1]
    names = channel_names or [f"CH{i + 1:02d}" for i in range(n_channels)]
    if len(names) != n_channels:
        raise ValueError(f"channel_names length {len(names)} != n_channels {n_channels}.")

    device = next(model.parameters()).device
    X_proc = X_epochs.astype(np.float32)
    if norm_mean is not None and norm_std is not None:
        X_proc = ((X_proc - norm_mean) / norm_std).astype(np.float32)

    model.eval()

    if method == "saliency":
        x_t = torch.from_numpy(X_proc).to(device).requires_grad_(True)
        logits = model(x_t)
        target_logit = logits[:, 1].sum() if logits.shape[1] > 1 else logits[:, 0].sum()
        model.zero_grad()
        target_logit.backward()
        grads = x_t.grad.detach().abs().cpu().numpy()  # (N, C, T)
        scores = grads.mean(axis=(0, 2))
        return pd.DataFrame(
            {"channel": names, "importance": scores, "method": "saliency"}
        ).sort_values("importance", ascending=False, ignore_index=True)

    # Occlusion sensitivity
    with torch.no_grad():
        base_logits = model(torch.from_numpy(X_proc).to(device))
        base_probs = torch.softmax(base_logits, dim=-1).cpu().numpy()
        base_pred = base_probs.argmax(axis=1)
        base_acc = float(accuracy_score(y, base_pred))
        base_conf = np.mean(np.abs(base_probs[:, 1] - 0.5))

    rows = []
    with torch.no_grad():
        for ch_idx, ch_name in enumerate(names):
            X_occ = X_proc.copy()
            X_occ[:, ch_idx, :] = 0.0
            occ_logits = model(torch.from_numpy(X_occ).to(device))
            occ_probs = torch.softmax(occ_logits, dim=-1).cpu().numpy()
            occ_acc = float(accuracy_score(y, occ_probs.argmax(axis=1)))
            occ_conf = float(np.mean(np.abs(occ_probs[:, 1] - 0.5)))
            prob_shift = float(np.mean(np.abs(base_probs[:, 1] - occ_probs[:, 1])))
            rows.append(
                {
                    "channel": ch_name,
                    "importance": prob_shift,
                    "accuracy_drop": base_acc - occ_acc,
                    "confidence_drop": float(base_conf - occ_conf),
                    "method": "occlusion",
                }
            )

    return pd.DataFrame(rows).sort_values("importance", ascending=False, ignore_index=True)


def plot_importance_bar(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    output_path: str,
    *,
    top_k: int = 15,
    color: str = "steelblue",
) -> str:
    """Save a horizontal bar chart of ranked feature or channel importances."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    subset = df.head(top_k).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.38 * len(subset))))
    ax.barh(subset[label_col], subset[value_col], color=color, alpha=0.88)
    ax.set_xlabel(value_col.replace("_", " ").title())
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_explainability_analysis(
    output_dir: str = os.path.join(ROOT_DIR, "outputs", "plots", "explainability"),
    seed: int = 42,
) -> Dict[str, str]:
    """Generate SHAP, permutation importance, and EEGNet channel importance visuals."""
    from benchmark.synthetic_eeg import generate_synthetic_eeg_cohort, subject_grouped_split

    from config import EEG_FEATURES
    from models.eeg_baselines import create_baseline_model, train_pytorch_classifier
    from rl_utils import set_random_seeds
    from train import build_supervised_models

    os.makedirs(output_dir, exist_ok=True)
    set_random_seeds(seed)

    ds = generate_synthetic_eeg_cohort(
        n_subjects=20, epochs_per_subject=5, n_channels=16, epoch_sec=2.0, sfreq=128.0, seed=seed
    )
    train_idx, test_idx = subject_grouped_split(ds, test_size=0.25, seed=seed)

    X_tab_train = ds.features_df.iloc[train_idx][EEG_FEATURES].to_numpy(dtype=np.float32)
    X_tab_test = ds.features_df.iloc[test_idx][EEG_FEATURES].to_numpy(dtype=np.float32)
    y_train, y_test = ds.labels[train_idx], ds.labels[test_idx]

    clf = build_supervised_models(seed=seed)["LogisticRegression"]
    clf.fit(X_tab_train, y_train)

    shap_df, _ = compute_shap_importance(
        clf, X_tab_train, X_tab_test, EEG_FEATURES, nsamples=60, seed=seed
    )
    perm_df = compute_permutation_importance(
        clf, X_tab_test, y_test, EEG_FEATURES, n_repeats=10, seed=seed
    )

    eegnet = create_baseline_model("EEGNet", n_channels=16, n_times=256, n_classes=2)
    info = train_pytorch_classifier(
        eegnet, ds.epochs[train_idx], y_train, epochs=10, batch_size=16, seed=seed
    )
    ch_df = compute_channel_importance(
        eegnet,
        ds.epochs[test_idx],
        y_test,
        channel_names=ds.channel_names,
        method="saliency",
        norm_mean=info["norm_mean"],
        norm_std=info["norm_std"],
    )

    shap_df.to_csv(os.path.join(output_dir, "shap_importance.csv"), index=False)
    perm_df.to_csv(os.path.join(output_dir, "permutation_importance.csv"), index=False)
    ch_df.to_csv(os.path.join(output_dir, "channel_importance.csv"), index=False)

    paths = {
        "shap_plot": plot_importance_bar(
            shap_df,
            "feature",
            "mean_abs_shap",
            "SHAP Feature Importance (LogisticRegression, Synthetic Cohort)",
            os.path.join(output_dir, "shap_feature_importance.png"),
            color="#2A9D8F",
        ),
        "permutation_plot": plot_importance_bar(
            perm_df,
            "feature",
            "importance_mean",
            "Permutation Feature Importance (Accuracy Drop, Synthetic Cohort)",
            os.path.join(output_dir, "permutation_feature_importance.png"),
            color="#E76F51",
        ),
        "channel_plot": plot_importance_bar(
            ch_df,
            "channel",
            "importance",
            "EEGNet Channel Gradient Saliency Importance (Synthetic Cohort)",
            os.path.join(output_dir, "channel_importance.png"),
            top_k=16,
            color="#457B9D",
        ),
    }
    logger.info("Explainability artifacts saved to %s", output_dir)
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_explainability_analysis()
