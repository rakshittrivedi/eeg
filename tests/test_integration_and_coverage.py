"""Integration, smoke, and edge-case tests across pipeline, benchmark, EDA, and RL utilities."""

from __future__ import annotations

import os
import sys

import mne
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, ROOT_DIR)

from benchmark.run_benchmarks import run_benchmark_suite

from config import RL_CONFIG
from dataset_builder import build_metadata, encode_rl_deficits
from eda import run_eda
from evaluate import audit_model
from explainability import run_explainability_analysis
from feature_builder import build_dataset, compute_welch_psd
from merge_dataset import merge_datasets
from rl_agents.a2c_agent import A2CAgent
from rl_agents.ppo_agent import PPOAgent
from rl_benchmarking import format_training_time_comparison, log_gpu_utilization
from rl_environment import EEGEnvironment
from rl_utils import (
    check_numerical_instability,
    handle_training_error,
    load_model_checkpoint,
    save_model_checkpoint,
    validate_rl_config,
)
from train import resolve_label_column
from validation import (
    validate_eeg_features_df,
    validate_eeg_raw,
    validate_merged_dataset,
    validate_metadata_df,
)
from visualization import dataset_visualizations, model_visualizations


class TestEDAAndVisualizations:
    """Integration tests for EDA and visualization pipelines."""

    def test_eda_and_visualizations_end_to_end(self, tmp_path):
        rng = np.random.default_rng(42)
        n = 20
        df = pd.DataFrame(
            {
                "participant_id": [f"sub-{'pd' if i >= 10 else 'hc'}{i:02d}" for i in range(n)],
                "age": rng.integers(50, 80, size=n),
                "gender": rng.integers(0, 2, size=n),
                "hand": rng.integers(0, 2, size=n),
                "MMSE": rng.integers(22, 30, size=n),
                "NAART": rng.integers(20, 40, size=n),
                "disease_duration": rng.uniform(0, 10, size=n),
                "season": np.arange(n) % 4,
                "delta": rng.uniform(0.1, 1.0, size=n),
                "theta": rng.uniform(0.1, 1.0, size=n),
                "alpha": rng.uniform(0.1, 1.0, size=n),
                "beta": rng.uniform(0.1, 1.0, size=n),
                "delta_theta_ratio": rng.uniform(0.5, 2.0, size=n),
                "alpha_theta_ratio": rng.uniform(0.5, 2.0, size=n),
                "beta_alpha_ratio": rng.uniform(0.5, 2.0, size=n),
                "label": [0] * 10 + [1] * 10,
            }
        )
        meta_csv = tmp_path / "metadata.csv"
        df.to_csv(meta_csv, index=False)

        plots_dir = tmp_path / "plots"
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        run_eda(str(meta_csv), str(plots_dir))
        assert (plots_dir / "label_distribution.png").is_file()
        assert (plots_dir / "age_vs_mmse.png").is_file()
        assert (plots_dir / "correlation_heatmap.png").is_file()

        pd.DataFrame(
            {
                "Model": ["SVM", "LogReg"],
                "Train Accuracy": [0.9, 0.85],
                "Test Accuracy": [0.85, 0.82],
                "Gap": [0.05, 0.03],
            }
        ).to_csv(models_dir / "model_comparison.csv", index=False)
        pd.DataFrame(
            {"Model": ["SVM", "LogReg"], "Test Accuracy": [0.84, 0.81]}
        ).to_csv(models_dir / "monte_carlo_results.csv", index=False)

        dataset_visualizations(df, plots_dir=str(plots_dir))
        model_visualizations(models_dir=str(models_dir), plots_dir=str(plots_dir))
        assert (plots_dir / "pca_2d.png").is_file()
        assert (plots_dir / "monte_carlo_accuracy.png").is_file()


class TestValidationAndBuilderEdgeCases:
    """Tests covering validation error branches, metadata encoding, and merge paths."""

    def test_encode_rl_deficits_and_metadata_options(self, tmp_path):
        assert encode_rl_deficits("unknown") == 0
        assert encode_rl_deficits("left dominant") == 1
        assert encode_rl_deficits("right tremor") == 2
        assert encode_rl_deficits("bilateral") == 3

        with pytest.raises(FileNotFoundError):
            build_metadata(str(tmp_path), str(tmp_path / "m.csv"))

        tsv = tmp_path / "participants.tsv"
        tsv.write_text(
            "participant_id\tage\tgender\thand\tMMSE\tNAART\tdisease_duration\trl_deficits\n"
            "sub-pd01\t65\tm\tr\t27\t30\t4\tleft\n"
            "sub-hc01\tn/a\tf\tl\t29\t32\tn/a\tn/a\n",
            encoding="utf-8",
        )
        df = build_metadata(
            str(tmp_path),
            str(tmp_path / "meta.csv"),
            impute=True,
            include_season_proxy=True,
        )
        assert "season" in df.columns
        assert not df["age"].isna().any()

    def test_merge_happy_path_and_missing_files(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            merge_datasets(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), str(tmp_path / "out.csv"))

        meta = tmp_path / "meta.csv"
        eeg = tmp_path / "eeg.csv"
        pd.DataFrame({"participant_id": ["sub-pd01", "sub-hc01"], "label": [1, 0]}).to_csv(meta, index=False)
        pd.DataFrame(
            [
                {
                    "file": "sub-pd01_eeg.bdf", "delta": 1.0, "theta": 1.0, "alpha": 1.0, "beta": 1.0,
                    "delta_theta_ratio": 1.0, "alpha_theta_ratio": 1.0, "beta_alpha_ratio": 1.0,
                    "mean": 1.0, "std": 0.0, "variance": 0.0, "max": 1.0, "min": 1.0, "label": 1,
                },
                {
                    "file": "sub-hc01_eeg.bdf", "delta": 1.0, "theta": 1.0, "alpha": 1.0, "beta": 1.0,
                    "delta_theta_ratio": 1.0, "alpha_theta_ratio": 1.0, "beta_alpha_ratio": 1.0,
                    "mean": 1.0, "std": 0.0, "variance": 0.0, "max": 1.0, "min": 1.0, "label": 0,
                },
            ]
        ).to_csv(eeg, index=False)
        merged = merge_datasets(str(meta), str(eeg), str(tmp_path / "final.csv"))
        assert "label" in merged.columns and "label_x" not in merged.columns

    def test_validation_error_branches(self, tmp_path):
        with pytest.raises(ValueError, match="None"):
            validate_eeg_raw(None)  # type: ignore[arg-type]

        info = mne.create_info(["EEG1"], sfreq=256.0, ch_types=["eeg"])
        short_raw = mne.io.RawArray(np.zeros((1, 10)), info, verbose=False)
        with pytest.raises(ValueError, match="shorter"):
            validate_eeg_raw(short_raw, min_duration_sec=1.0)

        nan_raw = mne.io.RawArray(np.full((1, 256), np.nan), info, verbose=False)
        with pytest.raises(ValueError, match="NaN"):
            validate_eeg_raw(nan_raw)

        with pytest.raises(ValueError, match="empty"):
            validate_eeg_features_df(pd.DataFrame())
        with pytest.raises(ValueError, match="missing required"):
            validate_eeg_features_df(pd.DataFrame({"delta": [1.0]}))
        with pytest.raises(ValueError, match="empty"):
            validate_metadata_df(pd.DataFrame())
        with pytest.raises(ValueError, match="MMSE"):
            validate_metadata_df(pd.DataFrame({"participant_id": ["sub-hc01"], "label": [0], "MMSE": [45]}))
        with pytest.raises(ValueError, match="no label"):
            validate_merged_dataset(pd.DataFrame({"participant_id": ["sub-hc01"]}))

        with pytest.raises(ValueError):
            compute_welch_psd(np.array([]), 256.0)
        with pytest.raises(FileNotFoundError):
            build_dataset(str(tmp_path / "missing_raw"))

        df_lbl = resolve_label_column(pd.DataFrame({"label_x": [0, 1]}))
        assert list(df_lbl["label"]) == [0, 1]


class TestAuditAndRLUtilsEdgeCases:
    """Tests for model health auditing, RL utilities, PPO/A2C modes, and benchmarking helpers."""

    def test_audit_model_verdicts(self):
        verdict_bad, warnings_bad = audit_model(0.98, 0.65, 0.12, 0.5, 0.5, 0.5, auc=0.55)
        assert verdict_bad == "POOR MODEL"
        assert "SEVERE OVERFITTING" in warnings_bad
        assert "VERY POOR AUC" in warnings_bad

        verdict_acc, _ = audit_model(0.88, 0.80, 0.04, 0.80, 0.80, 0.80, auc=0.72)
        assert verdict_acc == "ACCEPTABLE MODEL"

        verdict_ok, warnings_ok = audit_model(0.90, 0.88, 0.02, 0.88, 0.87, 0.875, auc=0.91)
        assert verdict_ok == "HEALTHY MODEL"
        assert warnings_ok == []

    def test_rl_utils_checkpoints_and_errors(self, tmp_path):
        bad_cfg = dict(RL_CONFIG, RL_ENABLED="yes")
        with pytest.raises(ValueError, match="bool"):
            validate_rl_config(bad_cfg)

        with pytest.raises(ValueError, match="Numerical instability"):
            check_numerical_instability({"loss": float("nan")})

        bad_pth = tmp_path / "corrupt.pth"
        bad_pth.write_bytes(b"not a torch file")
        with pytest.raises(ValueError, match="corrupted"):
            load_model_checkpoint(str(bad_pth))

        out_path = save_model_checkpoint(
            str(tmp_path / "model.pth"), {"w": [1]}, {}, {"algorithm": "DQN"}
        )
        assert os.path.isfile(out_path)

        a2c = A2CAgent(4, 2, dict(RL_CONFIG["A2C"], bandit_mode=False))
        handle_training_error(a2c, 3, RuntimeError("test"), str(tmp_path / "emerg.pth"))
        assert (tmp_path / "emerg.pth").is_file()

        # Test sequential A2C non-bandit update and PPO save/load
        X = np.random.default_rng(1).normal(size=(8, 4)).astype(np.float32)
        y = np.array([0, 1] * 4, dtype=np.int64)
        hist = a2c.train(EEGEnvironment(X, y), num_episodes=3)
        assert len(hist["episode_rewards"]) == 3

        ppo = PPOAgent(4, 2, dict(RL_CONFIG["PPO"], trajectory_length=4, batch_size=4, num_epochs=2))
        ppo.train(EEGEnvironment(X, y), num_episodes=2)
        ppo_path = str(tmp_path / "ppo.pth")
        ppo.save_model(ppo_path)
        ppo2 = PPOAgent(4, 2, dict(RL_CONFIG["PPO"], trajectory_length=4, batch_size=4))
        ppo2.load_model(ppo_path)
        assert ppo2.select_action(X[0], explore=False) in (0, 1)

        gpu_info = log_gpu_utilization()
        assert "gpu_available" in gpu_info
        assert "Ratio:" in format_training_time_comparison(10.0, 2.0)


class TestSmokeRunnersIntegration:
    """Fast smoke tests for benchmark suite, explainability pipeline, and rl_train."""

    def test_benchmark_and_explainability_smoke(self, tmp_path):
        bench_df = run_benchmark_suite(
            output_dir=str(tmp_path / "bench"),
            seed=42,
            dl_epochs=2,
            rl_episodes=3,
            n_subjects=8,
        )
        assert len(bench_df) == 10
        assert (tmp_path / "bench" / "BENCHMARK_REPORT.md").is_file()

        exp_paths = run_explainability_analysis(output_dir=str(tmp_path / "exp"), seed=42)
        for p in exp_paths.values():
            assert os.path.isfile(p)

    def test_rl_train_entry_point_disabled_and_enabled(self, tmp_path, monkeypatch):
        import rl_train

        monkeypatch.setitem(rl_train.RL_CONFIG, "RL_ENABLED", False)
        rl_train.main()  # Should return early cleanly

        # Build tiny synthetic processed dataset and run enabled path with 2 episodes
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "age": rng.integers(50, 80, size=20),
                "delta": rng.uniform(0.1, 1.0, size=20),
                "theta": rng.uniform(0.1, 1.0, size=20),
                "alpha": rng.uniform(0.1, 1.0, size=20),
                "beta": rng.uniform(0.1, 1.0, size=20),
                "label": [0] * 10 + [1] * 10,
            }
        )
        csv_path = tmp_path / "final_dataset.csv"
        df.to_csv(csv_path, index=False)

        import config

        monkeypatch.setattr(rl_train, "FINAL_DATASET_PATH", str(csv_path))
        monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "out"))
        monkeypatch.setitem(rl_train.RL_CONFIG, "RL_ENABLED", True)
        monkeypatch.setitem(rl_train.RL_CONFIG, "num_episodes", 2)
        monkeypatch.setitem(rl_train.RL_CONFIG, "checkpoint_freq", 1)
        monkeypatch.setitem(rl_train.RL_CONFIG, "algorithms", ["A2C"])
        rl_train.main()
        assert (tmp_path / "out" / "models" / "rl" / "A2C_final.pth").is_file()
