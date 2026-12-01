"""Tests for YAML experiment management, CSV/TensorBoard tracking, and determinism."""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, ROOT_DIR)

from experiment_manager import (
    ExperimentTracker,
    load_experiment_config,
    run_experiment,
    validate_experiment_config,
)


class TestExperimentConfig:
    """YAML loading and schema validation tests."""

    def test_load_default_and_smoke_configs(self):
        for name in ("default_experiment.yaml", "rl_clinical_reward.yaml", "smoke_test.yaml"):
            cfg = load_experiment_config(os.path.join(ROOT_DIR, "configs", name))
            assert "experiment_name" in cfg
            assert "seed" in cfg

    def test_missing_or_invalid_config_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_experiment_config(str(tmp_path / "missing.yaml"))

        with pytest.raises(KeyError):
            validate_experiment_config({"experiment_name": "x"})

        with pytest.raises(ValueError, match="source"):
            validate_experiment_config(
                {
                    "experiment_name": "x",
                    "seed": 1,
                    "dataset": {"source": "invalid"},
                    "models": {},
                }
            )


class TestExperimentTrackerAndRunner:
    """Tracker artifact persistence and deterministic end-to-end smoke execution."""

    def test_tracker_writes_csv_tb_and_summary(self, tmp_path):
        cfg = {"experiment_name": "unit", "seed": 42}
        with ExperimentTracker("unit", str(tmp_path), cfg, run_id="r1") as tracker:
            tracker.log_scalar("DQN", "reward", 1.5, step=1)
            tracker.save_torch_checkpoint("m", {}, {"epoch": 1})
            tracker.save_summary({"ok": True})
            run_dir = tracker.run_dir

        assert os.path.isfile(os.path.join(run_dir, "config_snapshot.yaml"))
        assert os.path.isfile(os.path.join(run_dir, "metrics.csv"))
        assert os.path.isfile(os.path.join(run_dir, "summary.json"))
        assert os.path.isfile(os.path.join(run_dir, "checkpoints", "m.pth"))
        assert os.path.isdir(os.path.join(run_dir, "tensorboard"))
        df = pd.read_csv(os.path.join(run_dir, "metrics.csv"))
        assert len(df) == 1
        assert df.iloc[0]["metric"] == "reward"

    def test_run_experiment_smoke_is_deterministic(self, tmp_path):
        smoke_cfg = os.path.join(ROOT_DIR, "configs", "smoke_test.yaml")
        s1 = run_experiment(smoke_cfg, output_root=str(tmp_path), run_id="run_a")
        s2 = run_experiment(smoke_cfg, output_root=str(tmp_path), run_id="run_b")

        assert len(s1["results"]) == 4  # LogisticRegression, EEGNet, DQN, A2C
        for r1, r2 in zip(s1["results"], s2["results"], strict=True):
            assert r1["model"] == r2["model"]
            assert r1["accuracy"] == pytest.approx(r2["accuracy"])
            assert r1["f1_score"] == pytest.approx(r2["f1_score"])
