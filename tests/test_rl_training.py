"""Integration tests for RL training and evaluation pipeline."""

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from config import RL_CONFIG
from rl_agents.dqn_agent import DQNAgent
from rl_environment import EEGEnvironment
from rl_evaluation import analyze_convergence, compare_models, evaluate_rl_agent
from rl_training import create_agent, train_rl_agents
from rl_visualization import (
    plot_confusion_matrices,
    plot_convergence_analysis,
    plot_model_comparison,
    plot_training_curves,
)


@pytest.fixture
def fast_rl_config():
    cfg = {
        "RL_ENABLED": True,
        "num_episodes": 5,
        "checkpoint_freq": 2,
        "random_seed": 42,
        "DQN": dict(RL_CONFIG["DQN"], buffer_size=100, batch_size=8),
        "PPO": dict(
            RL_CONFIG["PPO"],
            trajectory_length=8,
            batch_size=4,
            num_epochs=2,
        ),
        "A3C": dict(
            RL_CONFIG["A3C"],
            num_workers=2,
            n_step=5,
        ),
    }
    return cfg


def test_create_agent_factory():
    cfg = RL_CONFIG["DQN"]
    agent = create_agent("DQN", 12, 2, cfg)
    assert isinstance(agent, DQNAgent)

    with pytest.raises(ValueError, match="Unknown"):
        create_agent("INVALID", 12, 2, cfg)


def test_evaluate_rl_agent(toy_train_test):
    X_train, y_train, X_test, y_test = toy_train_test
    cfg = dict(RL_CONFIG["DQN"])
    agent = DQNAgent(X_train.shape[1], 2, cfg)
    env = EEGEnvironment(X_train, y_train)
    agent.train(env, num_episodes=10)

    metrics = evaluate_rl_agent(agent, X_test, y_test)
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0


def test_compare_models():
    supervised = pd.DataFrame(
        {
            "Model": ["GradientBoosting", "SVM", "LogisticRegression", "RidgeClassifier"],
            "Test Accuracy": [0.85, 0.83, 0.81, 0.80],
        }
    )
    rl_results = {
        "DQN": {
            "test_metrics": {
                "accuracy": 0.75,
                "precision": 0.7,
                "recall": 0.72,
                "f1_score": 0.71,
                "roc_auc": 0.78,
            },
            "training_time": 100.0,
            "convergence": {"convergence_episode": 50},
        },
        "PPO": {
            "test_metrics": {
                "accuracy": 0.73,
                "precision": 0.68,
                "recall": 0.70,
                "f1_score": 0.69,
                "roc_auc": 0.76,
            },
            "training_time": 120.0,
            "convergence": {"convergence_episode": 60},
        },
        "A3C": {
            "test_metrics": {
                "accuracy": 0.71,
                "precision": 0.66,
                "recall": 0.68,
                "f1_score": 0.67,
                "roc_auc": 0.74,
            },
            "training_time": 110.0,
            "convergence": {"convergence_episode": 55},
        },
    }

    with tempfile.TemporaryDirectory() as tmp:
        import config

        orig = config.OUTPUT_DIR
        config.OUTPUT_DIR = tmp
        try:
            df = compare_models(supervised, rl_results)
            assert len(df) == 7
            assert "Model_Type" in df.columns
            assert df.iloc[0]["Accuracy"] >= df.iloc[-1]["Accuracy"]
        finally:
            config.OUTPUT_DIR = orig


def test_analyze_convergence():
    history = {
        "episode_rewards": list(np.linspace(-5, 5, 200)),
        "episode_accuracies": list(np.linspace(0.5, 0.9, 200)),
    }
    result = analyze_convergence(history, "DQN")
    assert "convergence_episode" in result
    assert "reward_stability" in result


def test_visualization_outputs(tmp_path):
    history = {
        "episode_rewards": [1.0, 2.0, 3.0],
        "episode_accuracies": [0.5, 0.6, 0.7],
        "losses": [0.5, 0.4, 0.3],
    }
    path = plot_training_curves(history, "DQN", str(tmp_path))
    assert os.path.isfile(path)

    df = pd.DataFrame(
        {
            "Model": ["DQN", "SVM"],
            "Model_Type": ["RL", "Supervised"],
            "Accuracy": [0.8, 0.85],
        }
    )
    cmp_path = os.path.join(str(tmp_path), "comparison.png")
    plot_model_comparison(df, cmp_path)
    assert os.path.isfile(cmp_path)

    plot_convergence_analysis({"DQN": history}, str(tmp_path / "conv.png"))

    rl_results = {
        "DQN": {
            "test_metrics": {
                "confusion_matrix": [[5, 1], [2, 4]],
            }
        }
    }
    paths = plot_confusion_matrices(rl_results, str(tmp_path))
    assert len(paths) == 1


@pytest.mark.slow
def test_train_rl_agents_integration(toy_train_test, fast_rl_config):
    X_train, y_train, X_test, y_test = toy_train_test
    with tempfile.TemporaryDirectory() as tmp:
        import config

        orig = config.OUTPUT_DIR
        config.OUTPUT_DIR = tmp
        try:
            results = train_rl_agents(
                X_train, y_train, X_test, y_test, fast_rl_config
            )
            assert set(results.keys()) == {"DQN", "PPO", "A3C"}
            for _algo, res in results.items():
                assert os.path.isfile(res["model_path"])
                assert "test_metrics" in res
        finally:
            config.OUTPUT_DIR = orig
