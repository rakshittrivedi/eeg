"""Config-driven experiment management, deterministic seeding, CSV & TensorBoard logging."""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import EEG_FEATURES, FEATURES, RL_CONFIG
from models.eeg_baselines import (
    create_baseline_model,
    evaluate_pytorch_classifier,
    train_pytorch_classifier,
)
from rl_environment import EEGEnvironment
from rl_evaluation import evaluate_rl_agent
from rl_training import create_agent
from rl_utils import set_random_seeds
from train import build_supervised_models, resolve_label_column

logger = logging.getLogger(__name__)


def load_experiment_config(config_path: str) -> Dict[str, Any]:
    """Load and validate a YAML experiment configuration file."""
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Experiment config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {config_path} must deserialize to a mapping.")

    validate_experiment_config(cfg)
    return cfg


def validate_experiment_config(cfg: Dict[str, Any]) -> None:
    """Validate required fields and value ranges in an experiment config."""
    for key in ("experiment_name", "seed", "dataset", "models"):
        if key not in cfg:
            raise KeyError(f"Experiment config missing required key '{key}'.")

    if not isinstance(cfg["seed"], int) or cfg["seed"] < 0:
        raise ValueError(f"seed must be a non-negative integer, got {cfg['seed']!r}.")

    ds_cfg = cfg["dataset"]
    if ds_cfg.get("source") not in ("synthetic", "processed_csv"):
        raise ValueError(
            f"dataset.source must be 'synthetic' or 'processed_csv', got {ds_cfg.get('source')!r}."
        )
    test_size = float(ds_cfg.get("test_size", 0.2))
    if not (0.05 <= test_size <= 0.5):
        raise ValueError(f"dataset.test_size must be in [0.05, 0.5], got {test_size}.")


class ExperimentTracker:
    """Manages run directory, config snapshot, CSV metrics, TensorBoard, and checkpoints."""

    def __init__(
        self,
        experiment_name: str,
        output_root: str,
        config: Dict[str, Any],
        *,
        run_id: Optional[str] = None,
        enable_tensorboard: bool = True,
        enable_csv: bool = True,
    ) -> None:
        self.experiment_name = experiment_name
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(output_root, f"{experiment_name}_{self.run_id}")
        self.checkpoints_dir = os.path.join(self.run_dir, "checkpoints")
        self.tb_dir = os.path.join(self.run_dir, "tensorboard")

        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)

        # Save frozen config snapshot
        with open(os.path.join(self.run_dir, "config_snapshot.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(config, fh, sort_keys=False)

        self._file_handler: Optional[logging.FileHandler] = None
        self._setup_logger()

        self._csv_path = os.path.join(self.run_dir, "metrics.csv")
        self._csv_file = None
        self._csv_writer = None
        if enable_csv:
            self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(
                self._csv_file, fieldnames=["step", "model", "metric", "value"]
            )
            self._csv_writer.writeheader()

        self._tb_writer = None
        if enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                os.makedirs(self.tb_dir, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=self.tb_dir)
            except ImportError:
                logger.warning("TensorBoard unavailable; continuing with CSV logging only.")

    def _setup_logger(self) -> None:
        log_path = os.path.join(self.run_dir, "run.log")
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logging.getLogger().addHandler(fh)
        self._file_handler = fh

    def log_scalar(self, model: str, metric: str, value: float, step: int) -> None:
        """Log scalar metric to CSV and TensorBoard."""
        if self._csv_writer is not None:
            self._csv_writer.writerow(
                {"step": int(step), "model": model, "metric": metric, "value": float(value)}
            )
        if self._tb_writer is not None:
            self._tb_writer.add_scalar(f"{model}/{metric}", float(value), int(step))

    def save_torch_checkpoint(self, name: str, state_dict: Dict[str, Any], metadata: Dict[str, Any]) -> str:
        """Persist PyTorch state dictionary + metadata into run checkpoints directory."""
        path = os.path.join(self.checkpoints_dir, f"{name}.pth")
        torch.save({"state_dict": state_dict, "metadata": metadata}, path)
        return path

    def save_sklearn_checkpoint(self, name: str, estimator: Any) -> str:
        """Persist scikit-learn estimator/pipeline via joblib."""
        path = os.path.join(self.checkpoints_dir, f"{name}.pkl")
        joblib.dump(estimator, path)
        return path

    def save_summary(self, summary: Dict[str, Any]) -> str:
        """Persist JSON experiment summary."""
        path = os.path.join(self.run_dir, "summary.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return path

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
            self._tb_writer = None
        if self._file_handler is not None:
            logging.getLogger().removeHandler(self._file_handler)
            self._file_handler.close()
            self._file_handler = None

    def __enter__(self) -> "ExperimentTracker":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def run_experiment(
    config_path: str,
    *,
    output_root: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a complete config-driven experiment with logging and checkpointing."""
    cfg = load_experiment_config(config_path)
    seed = int(cfg["seed"])
    set_random_seeds(seed)

    resolved_root = output_root or cfg.get("output_dir", "experiments/runs")
    log_cfg = cfg.get("logging", {})

    with ExperimentTracker(
        cfg["experiment_name"],
        resolved_root,
        cfg,
        run_id=run_id,
        enable_tensorboard=bool(log_cfg.get("tensorboard", True)),
        enable_csv=bool(log_cfg.get("csv", True)),
    ) as tracker:
        ds_cfg = cfg["dataset"]
        test_size = float(ds_cfg.get("test_size", 0.25))
        results: List[Dict[str, Any]] = []

        X_ep_train = X_ep_test = None
        if ds_cfg["source"] == "synthetic":
            from benchmark.synthetic_eeg import generate_synthetic_eeg_cohort, subject_grouped_split

            ds = generate_synthetic_eeg_cohort(
                n_subjects=int(ds_cfg.get("n_subjects", 24)),
                epochs_per_subject=int(ds_cfg.get("epochs_per_subject", 6)),
                n_channels=int(ds_cfg.get("n_channels", 16)),
                epoch_sec=float(ds_cfg.get("epoch_sec", 2.0)),
                sfreq=float(ds_cfg.get("sfreq", 128.0)),
                seed=seed,
            )
            train_idx, test_idx = subject_grouped_split(ds, test_size=test_size, seed=seed)
            X_ep_train, X_ep_test = ds.epochs[train_idx], ds.epochs[test_idx]
            y_train, y_test = ds.labels[train_idx], ds.labels[test_idx]
            X_tab_train = ds.features_df.iloc[train_idx][EEG_FEATURES].to_numpy(dtype=np.float32)
            X_tab_test = ds.features_df.iloc[test_idx][EEG_FEATURES].to_numpy(dtype=np.float32)
        else:
            csv_path = ds_cfg["csv_path"]
            df = resolve_label_column(pd.read_csv(csv_path))
            cols = [c for c in FEATURES if c in df.columns]
            X_all = df[cols].to_numpy(dtype=np.float32)
            y_all = df["label"].to_numpy(dtype=np.int64)
            X_tab_train, X_tab_test, y_train, y_test = train_test_split(
                X_all, y_all, test_size=test_size, random_state=seed, stratify=y_all
            )

        models_cfg = cfg["models"]

        # 1. Classical ML
        classical_names = models_cfg.get("classical", [])
        if classical_names:
            all_classical = build_supervised_models(seed=seed)
            for name in classical_names:
                if name not in all_classical:
                    raise ValueError(f"Unknown classical model: {name!r}")
                pipe = all_classical[name]
                t0 = time.time()
                pipe.fit(X_tab_train, y_train)
                elapsed = time.time() - t0
                y_pred = pipe.predict(X_tab_test)
                y_prob = (
                    pipe.predict_proba(X_tab_test)[:, 1]
                    if hasattr(pipe, "predict_proba")
                    else pipe.decision_function(X_tab_test)
                )
                acc = float(accuracy_score(y_test, y_pred))
                f1 = float(f1_score(y_test, y_pred, zero_division=0))
                auc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else acc
                tracker.log_scalar(name, "test_accuracy", acc, 1)
                tracker.log_scalar(name, "test_f1", f1, 1)
                tracker.log_scalar(name, "test_roc_auc", auc, 1)
                tracker.save_sklearn_checkpoint(name, pipe)
                results.append(
                    {
                        "model": name,
                        "family": "ClassicalML",
                        "accuracy": acc,
                        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                        "f1_score": f1,
                        "roc_auc": auc,
                        "training_time_sec": round(elapsed, 4),
                    }
                )

        # 2. Deep EEG Baselines
        deep_cfg = models_cfg.get("deep_eeg", {})
        if deep_cfg.get("enabled", False) and X_ep_train is not None and X_ep_test is not None:
            epochs = int(deep_cfg.get("epochs", 10))
            batch_size = int(deep_cfg.get("batch_size", 16))
            lr = float(deep_cfg.get("learning_rate", 1e-3))
            for arch in deep_cfg.get("architectures", []):
                set_random_seeds(seed)
                model = create_baseline_model(
                    arch,
                    n_channels=X_ep_train.shape[1],
                    n_times=X_ep_train.shape[2],
                    n_classes=2,
                )
                info = train_pytorch_classifier(
                    model, X_ep_train, y_train, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed
                )
                for ep_idx, (loss_v, acc_v) in enumerate(
                    zip(info["train_losses"], info["train_accuracies"], strict=True), start=1
                ):
                    tracker.log_scalar(arch, "train_loss", loss_v, ep_idx)
                    tracker.log_scalar(arch, "train_accuracy", acc_v, ep_idx)

                eval_m = evaluate_pytorch_classifier(
                    model,
                    X_ep_test,
                    y_test,
                    norm_mean=info["norm_mean"],
                    norm_std=info["norm_std"],
                )
                tracker.log_scalar(arch, "test_accuracy", eval_m["accuracy"], epochs)
                tracker.log_scalar(arch, "test_f1", eval_m["f1_score"], epochs)
                tracker.save_torch_checkpoint(arch, model.state_dict(), {"seed": seed, "epochs": epochs})
                results.append(
                    {
                        "model": arch,
                        "family": "DeepEEG",
                        "accuracy": eval_m["accuracy"],
                        "precision": eval_m["precision"],
                        "recall": eval_m["recall"],
                        "f1_score": eval_m["f1_score"],
                        "roc_auc": eval_m["roc_auc"],
                        "training_time_sec": round(info["training_time_sec"], 4),
                    }
                )

        # 3. Reinforcement Learning Agents
        rl_cfg = models_cfg.get("rl", {})
        if rl_cfg.get("enabled", False):
            num_episodes = int(rl_cfg.get("num_episodes", 20))
            bandit_mode = bool(rl_cfg.get("bandit_mode", True))
            reward_config = rl_cfg.get("reward_config")
            ckpt_freq = int(log_cfg.get("checkpoint_freq", 10))

            for algo in rl_cfg.get("algorithms", []):
                set_random_seeds(seed)
                env = EEGEnvironment(
                    X_tab_train,
                    y_train,
                    mode="train",
                    shuffle=True,
                    seed=seed,
                    reward_config=reward_config,
                    bandit_mode=bandit_mode,
                )
                scaler, medians = env.get_normalization_state()
                algo_params = dict(RL_CONFIG[algo])
                algo_params["bandit_mode"] = bandit_mode
                if algo == "DQN":
                    algo_params["buffer_size"] = min(algo_params["buffer_size"], 500)
                    algo_params["batch_size"] = min(algo_params["batch_size"], len(X_tab_train))
                elif algo == "PPO":
                    algo_params["trajectory_length"] = min(
                        algo_params["trajectory_length"], len(X_tab_train)
                    )
                    algo_params["batch_size"] = min(algo_params["batch_size"], len(X_tab_train))

                agent = create_agent(algo, X_tab_train.shape[1], 2, algo_params)
                t0 = time.time()
                for ep in range(1, num_episodes + 1):
                    state, _ = env.reset()
                    ep_reward = 0.0
                    ep_losses: List[float] = []
                    done = False
                    step_info: Dict[str, Any] = {}
                    while not done:
                        action = agent.select_action(state, explore=True)
                        next_state, reward, terminated, truncated, step_info = env.step(action)
                        done = terminated or truncated
                        m = agent.update((state, action, reward, next_state, done))
                        if m and "loss" in m:
                            ep_losses.append(float(m["loss"]))
                        ep_reward += reward
                        state = next_state

                    ep_acc = float(step_info.get("episode_accuracy", 0.0))
                    tracker.log_scalar(algo, "episode_reward", ep_reward, ep)
                    tracker.log_scalar(algo, "episode_accuracy", ep_acc, ep)
                    if ep_losses:
                        tracker.log_scalar(algo, "episode_loss", float(np.mean(ep_losses)), ep)
                    if ckpt_freq > 0 and ep % ckpt_freq == 0:
                        agent.save_model(os.path.join(tracker.checkpoints_dir, f"{algo}_ep{ep}.pth"))

                elapsed = time.time() - t0
                agent.save_model(os.path.join(tracker.checkpoints_dir, f"{algo}_final.pth"))
                eval_m = evaluate_rl_agent(agent, X_tab_test, y_test, scaler=scaler, medians=medians)
                tracker.log_scalar(algo, "test_accuracy", eval_m["accuracy"], num_episodes)
                tracker.log_scalar(algo, "test_f1", eval_m["f1_score"], num_episodes)
                results.append(
                    {
                        "model": algo,
                        "family": "RL",
                        "accuracy": eval_m["accuracy"],
                        "precision": eval_m["precision"],
                        "recall": eval_m["recall"],
                        "f1_score": eval_m["f1_score"],
                        "roc_auc": eval_m["roc_auc"],
                        "training_time_sec": round(elapsed, 4),
                    }
                )

        summary = {
            "experiment_name": cfg["experiment_name"],
            "run_id": tracker.run_id,
            "run_dir": tracker.run_dir,
            "seed": seed,
            "results": results,
        }
        tracker.save_summary(summary)
        return summary
