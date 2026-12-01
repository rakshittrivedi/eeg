"""Tests for EEG RL environment."""

import os
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rl_environment import _EPSILON, EEGEnvironment
from rl_utils import compute_band_ratios


class TestBandRatios:
    """Property 2: State space band ratio computation."""

    @given(
        st.floats(min_value=0.01, max_value=100),
        st.floats(min_value=0.01, max_value=100),
        st.floats(min_value=0.01, max_value=100),
        st.floats(min_value=0.01, max_value=100),
    )
    @settings(max_examples=100)
    def test_band_ratios_match_manual(self, delta, theta, alpha, beta):
        dt, at, ba = compute_band_ratios(delta, theta, alpha, beta)
        assert abs(dt - delta / (theta + _EPSILON)) < 1e-6
        assert abs(at - alpha / (theta + _EPSILON)) < 1e-6
        assert abs(ba - beta / (alpha + _EPSILON)) < 1e-6


class TestEnvironmentProcessing:
    """Properties 3-5, 7, 9, 10."""

    def test_imputation_replaces_nan_only(self, toy_dataset):
        X, y = toy_dataset
        X_with_nan = X.copy()
        X_with_nan[0, 0] = np.nan
        X_with_nan[0, 1] = np.nan
        env = EEGEnvironment(X_with_nan, y)
        raw = X_with_nan[0].copy()
        imputed = env._impute_missing_values(raw)
        assert not np.isnan(imputed).any()
        assert imputed[2] == pytest.approx(X_with_nan[0, 2])

    def test_normalization_zero_mean_unit_variance(self, toy_dataset):
        X, y = toy_dataset
        env = EEGEnvironment(X, y)
        normalized_batch = np.array(
            [env._normalize_state(env._impute_missing_values(row)) for row in X]
        )
        means = normalized_batch.mean(axis=0)
        variances = normalized_batch.var(axis=0)
        assert np.all(np.abs(means) < 0.01)
        assert np.all(np.abs(variances - 1.0) < 0.01)

    @given(st.integers(min_value=0, max_value=1), st.integers(min_value=0, max_value=1))
    @settings(max_examples=100)
    def test_reward_determinism(self, action, label):
        X = np.random.randn(5, 8).astype(np.float32)
        y = np.zeros(5, dtype=np.int64)
        env = EEGEnvironment(X, y)
        r1 = env._compute_reward(action, label)
        r2 = env._compute_reward(action, label)
        assert r1 == r2
        assert r1 in (1.0, -1.0)

    def test_reset_idempotence(self, toy_dataset):
        X, y = toy_dataset
        env = EEGEnvironment(X, y)
        s1, _ = env.reset()
        s2, _ = env.reset()
        np.testing.assert_array_equal(s1, s2)
        assert env.current_step == 0
        assert env.cumulative_reward == 0.0

    def test_sequential_iteration(self, toy_dataset):
        X, y = toy_dataset
        env = EEGEnvironment(X, y)
        env.reset()
        steps = 0
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(0)
            steps += 1
            done = terminated or truncated
        assert steps == len(X)

    def test_invalid_dimensions_raise(self):
        with pytest.raises(ValueError, match="2-D"):
            EEGEnvironment(np.zeros(5), np.zeros(5))

    def test_empty_test_set_evaluation_error(self):
        from config import RL_CONFIG
        from rl_agents.dqn_agent import DQNAgent
        from rl_evaluation import evaluate_rl_agent

        agent = DQNAgent(12, 2, RL_CONFIG["DQN"])
        with pytest.raises(ValueError, match="empty"):
            evaluate_rl_agent(agent, np.zeros((0, 12)), np.zeros(0))

    def test_clinical_and_balanced_reward_shaping(self):
        X = np.ones((4, 4), dtype=np.float32)
        y = np.array([0, 0, 0, 1], dtype=np.int64)

        clin_env = EEGEnvironment(
            X, y, reward_config={"mode": "clinical", "fn_penalty": -3.0, "fp_penalty": -1.0}
        )
        assert clin_env._compute_reward(0, 1) == -3.0
        assert clin_env._compute_reward(1, 0) == -1.0
        assert clin_env._compute_reward(1, 1) == 1.0

        bal_env = EEGEnvironment(X, y, reward_config={"mode": "balanced"})
        # Minority class (1) has higher weight than majority class (0)
        assert bal_env._compute_reward(1, 1) > bal_env._compute_reward(0, 0)

    def test_shared_normalization_prevents_test_leakage(self, toy_dataset):
        X, y = toy_dataset
        train_env = EEGEnvironment(X[:15], y[:15], mode="train", shuffle=True, seed=7)
        scaler, medians = train_env.get_normalization_state()
        test_env = EEGEnvironment(X[15:], y[15:], mode="test", scaler=scaler, medians=medians)
        assert test_env.scaler is train_env.scaler
        np.testing.assert_array_equal(test_env.medians, train_env.medians)

    def test_evaluate_rl_agent_handles_agent_failure_without_hanging(self, toy_dataset):
        from config import RL_CONFIG
        from rl_agents.dqn_agent import DQNAgent
        from rl_evaluation import evaluate_rl_agent

        X, y = toy_dataset
        agent = DQNAgent(X.shape[1], 2, RL_CONFIG["DQN"])

        def _fail(_state):
            raise RuntimeError("boom")

        agent.predict_proba = _fail  # type: ignore[method-assign]
        metrics = evaluate_rl_agent(agent, X[:5], y[:5])
        assert metrics["failed_predictions"] == 5
