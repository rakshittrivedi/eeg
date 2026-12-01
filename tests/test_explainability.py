"""Tests for SHAP attribution, permutation importance, and EEG channel importance."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, ROOT_DIR)

from config import RL_CONFIG
from explainability import (
    compute_channel_importance,
    compute_permutation_importance,
    compute_shap_importance,
    plot_importance_bar,
)
from models.eeg_baselines import create_baseline_model
from rl_agents.a2c_agent import A2CAgent
from train import build_supervised_models


class TestTabularExplainability:
    """SHAP and permutation feature importance tests on sklearn and RL agents."""

    def test_shap_and_permutation_on_sklearn(self, toy_train_test):
        X_train, y_train, X_test, y_test = toy_train_test
        feature_names = [f"f{i}" for i in range(X_train.shape[1])]
        clf = build_supervised_models(seed=42)["LogisticRegression"]
        clf.fit(X_train, y_train)

        shap_df, shap_vals = compute_shap_importance(
            clf, X_train, X_test, feature_names, nsamples=30, seed=42
        )
        assert len(shap_df) == 12
        assert shap_vals.shape == X_test.shape
        assert np.all(np.isfinite(shap_vals))

        perm_df = compute_permutation_importance(
            clf, X_test, y_test, feature_names, n_repeats=3, seed=42
        )
        assert len(perm_df) == 12
        assert "importance_mean" in perm_df.columns

    def test_shap_on_rl_agent(self, toy_train_test):
        X_train, _y_train, X_test, _y_test = toy_train_test
        feature_names = [f"f{i}" for i in range(X_train.shape[1])]
        agent = A2CAgent(X_train.shape[1], 2, dict(RL_CONFIG["A2C"]))
        shap_df, shap_vals = compute_shap_importance(
            agent, X_train, X_test[:3], feature_names, nsamples=20, seed=42
        )
        assert len(shap_df) == 12
        assert shap_vals.shape == (3, 12)


class TestChannelImportance:
    """Channel occlusion and gradient saliency tests on EEGNet."""

    @pytest.mark.parametrize("method", ["saliency", "occlusion"])
    def test_channel_importance_methods(self, method, tmp_path):
        rng = np.random.default_rng(7)
        X_ep = rng.normal(size=(6, 8, 128)).astype(np.float32)
        y = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
        ch_names = [f"C{i}" for i in range(8)]

        model = create_baseline_model("EEGNet", n_channels=8, n_times=128, n_classes=2)
        df = compute_channel_importance(model, X_ep, y, channel_names=ch_names, method=method)
        assert len(df) == 8
        assert set(df["channel"]) == set(ch_names)
        assert (df["importance"] >= 0).all()

        plot_path = plot_importance_bar(
            df, "channel", "importance", "Test Plot", str(tmp_path / f"{method}.png")
        )
        assert os.path.isfile(plot_path)

    def test_invalid_inputs_raise(self):
        model = create_baseline_model("EEGNet", n_channels=4, n_times=64, n_classes=2)
        with pytest.raises(ValueError, match="3-D"):
            compute_channel_importance(model, np.zeros((2, 4)), np.zeros(2))
        with pytest.raises(ValueError, match="Unknown"):
            compute_channel_importance(model, np.zeros((2, 4, 64)), np.zeros(2), method="bad")
