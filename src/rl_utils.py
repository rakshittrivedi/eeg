"""
Shared utilities for RL integration: configuration validation, model I/O,
reward helpers, logging, and error handling.

Requirements: 12.1–12.6, Configuration Errors, Model Persistence Errors
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

_EPSILON = 1e-8

# Required top-level keys in RL_CONFIG
_REQUIRED_RL_KEYS = (
    "RL_ENABLED",
    "num_episodes",
    "checkpoint_freq",
    "random_seed",
    "DQN",
    "PPO",
    "A3C",
)

_ALGORITHM_KEYS = ("DQN", "PPO", "A3C")


def validate_gamma(gamma: Any, name: str = "gamma") -> float:
    """Validate discount factor is strictly in (0, 1)."""
    if not isinstance(gamma, (int, float)):
        raise ValueError(
            f"{name} must be a numeric value in (0, 1), got {gamma!r}."
        )
    gamma_f = float(gamma)
    if not (0.0 < gamma_f < 1.0):
        raise ValueError(
            f"{name} must satisfy 0 < {name} < 1, got {gamma_f}."
        )
    return gamma_f


def validate_rl_config(config: Dict[str, Any]) -> None:
    """
    Validate RL_CONFIG structure, types, and hyperparameter ranges.

    Raises
    ------
    KeyError
        If required keys are missing.
    ValueError
        If hyperparameters have invalid types or ranges.
    """
    for key in _REQUIRED_RL_KEYS:
        if key not in config:
            raise KeyError(
                f"RL_CONFIG missing required key '{key}'."
            )

    if not isinstance(config["RL_ENABLED"], bool):
        raise ValueError(
            f"RL_ENABLED must be bool, got {type(config['RL_ENABLED']).__name__}."
        )

    for int_key in ("num_episodes", "checkpoint_freq", "random_seed"):
        val = config[int_key]
        if not isinstance(val, int) or val <= 0:
            raise ValueError(
                f"{int_key} must be a positive integer, got {val!r}."
            )

    for algo in _ALGORITHM_KEYS:
        algo_cfg = config[algo]
        if not isinstance(algo_cfg, dict):
            raise ValueError(
                f"RL_CONFIG['{algo}'] must be a dict."
            )
        validate_gamma(algo_cfg.get("gamma"), f"{algo}.gamma")

        if algo == "DQN":
            lr = algo_cfg.get("learning_rate")
            if not isinstance(lr, (int, float)) or lr <= 0:
                raise ValueError(
                    f"DQN.learning_rate must be > 0, got {lr!r}."
                )
        elif algo == "PPO":
            for lr_key in ("actor_lr", "critic_lr"):
                lr = algo_cfg.get(lr_key)
                if not isinstance(lr, (int, float)) or lr <= 0:
                    raise ValueError(
                        f"PPO.{lr_key} must be > 0, got {lr!r}."
                    )
        elif algo == "A3C":
            lr = algo_cfg.get("learning_rate")
            if not isinstance(lr, (int, float)) or lr <= 0:
                raise ValueError(
                    f"A3C.learning_rate must be > 0, got {lr!r}."
                )

    if "A2C" in config:
        a2c_cfg = config["A2C"]
        if not isinstance(a2c_cfg, dict):
            raise ValueError("RL_CONFIG['A2C'] must be a dict.")
        validate_gamma(a2c_cfg.get("gamma"), "A2C.gamma")
        lr = a2c_cfg.get("learning_rate")
        if not isinstance(lr, (int, float)) or lr <= 0:
            raise ValueError(f"A2C.learning_rate must be > 0, got {lr!r}.")


def compute_band_ratios(
    delta: float,
    theta: float,
    alpha: float,
    beta: float,
    epsilon: float = _EPSILON,
) -> Tuple[float, float, float]:
    """Compute EEG band ratios with epsilon guard (Requirement 2.2)."""
    delta_theta = delta / (theta + epsilon)
    alpha_theta = alpha / (theta + epsilon)
    beta_alpha = beta / (alpha + epsilon)
    return delta_theta, alpha_theta, beta_alpha


def compute_f1_episode_reward(
    actions: List[int],
    true_labels: List[int],
) -> float:
    """
    Normalise per-episode F1 score to [-1, +1] (Requirement 4.3).

    Mapping: F1=1.0 -> +1.0, F1=0.0 -> -1.0.
    """
    if not actions or not true_labels:
        return -1.0

    y_true = np.asarray(true_labels, dtype=int)
    y_pred = np.asarray(actions, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    return 2.0 * f1 - 1.0


def moving_average(values: List[float], window: int = 50) -> np.ndarray:
    """Compute simple moving average; returns empty array if insufficient data."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr.copy()
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def save_model_checkpoint(
    path: str,
    model_state: Dict[str, Any],
    optimizer_states: Dict[str, Any],
    metadata: Dict[str, Any],
) -> str:
    """
    Save model checkpoint with retry to alternate location on failure.

    Returns the path where the file was successfully written.
    """
    payload = {
        "metadata": metadata,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer_states,
    }

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    try:
        torch.save(payload, path)
        logger.info("Model saved to %s", path)
        return path
    except OSError as exc:
        alt_path = path.replace(".pth", "_backup.pth")
        logger.warning(
            "Failed to save model to %s (%s). Retrying at %s.",
            path,
            exc,
            alt_path,
        )
        try:
            torch.save(payload, alt_path)
            logger.info("Model saved to alternate path %s", alt_path)
            return alt_path
        except OSError as alt_exc:
            raise OSError(
                f"Failed to save model to {path} ({exc}) "
                f"and alternate {alt_path} ({alt_exc})."
            ) from alt_exc


def load_model_checkpoint(path: str) -> Dict[str, Any]:
    """
    Load a .pth checkpoint with format detection and diagnostic errors.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file format is invalid or corrupted.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        raise ValueError(
            f"File {path} appears to be JSON but PyTorch models use .pth format. "
            "Re-save the model using agent.save_model()."
        )

    if ext != ".pth":
        raise ValueError(
            f"Unsupported model file extension '{ext}'. Expected '.pth'."
        )

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(
            f"Failed to load model from {path}. The file may be corrupted. "
            f"Diagnostic: {exc}. Consider re-training the agent."
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Invalid checkpoint format in {path}: expected dict, "
            f"got {type(checkpoint).__name__}."
        )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Checkpoint {path} missing 'model_state_dict'. "
            "The file may be incomplete or from an incompatible version."
        )

    return checkpoint


def save_training_history(
    history: Dict[str, Any],
    algorithm: str,
    save_dir: str,
    convergence_analysis: Optional[Dict[str, Any]] = None,
) -> str:
    """Persist training history to JSON (Requirement 12.2)."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{algorithm}_history.json")

    payload = {
        "algorithm": algorithm,
        **history,
    }
    if convergence_analysis is not None:
        payload["convergence_analysis"] = convergence_analysis

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    logger.info("Training history saved to %s", path)
    return path


def build_metadata(
    algorithm: str,
    state_dim: int,
    action_dim: int,
    hyperparameters: Dict[str, Any],
    final_test_accuracy: Optional[float] = None,
    convergence_episode: Optional[int] = None,
) -> Dict[str, Any]:
    """Build standard metadata dict for model checkpoints."""
    return {
        "algorithm": algorithm,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "hyperparameters": hyperparameters,
        "final_test_accuracy": final_test_accuracy,
        "convergence_episode": convergence_episode,
    }


def setup_rl_file_logger(log_path: str) -> Optional[logging.FileHandler]:
    """Configure file handler for RL training logs and return it if newly attached."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    root = logging.getLogger()
    abs_path = os.path.abspath(log_path)
    if not any(
        isinstance(h, logging.FileHandler)
        and getattr(h, "baseFilename", "") == abs_path
        for h in root.handlers
    ):
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
            )
        )
        root.addHandler(fh)
        return fh
    return None


def check_numerical_instability(metrics: Dict[str, float]) -> None:
    """Raise ValueError if loss or Q-values contain NaN/Inf."""
    for key, val in metrics.items():
        if val is None:
            continue
        if isinstance(val, (int, float)):
            if not np.isfinite(val):
                raise ValueError(
                    f"Numerical instability detected: {key}={val}"
                )


def handle_training_error(
    agent: Any,
    episode: int,
    exc: Exception,
    emergency_path: str,
) -> None:
    """Log stack trace and save emergency checkpoint (Requirements 13.5–13.6)."""
    logger.error(
        "Training error at episode %d: %s\n%s",
        episode,
        exc,
        traceback.format_exc(),
    )
    try:
        agent.save_model(emergency_path)
        logger.info("Emergency checkpoint saved to %s", emergency_path)
    except Exception as save_exc:
        logger.error(
            "Failed to save emergency checkpoint: %s", save_exc
        )


def ensure_rl_output_dirs(base_output_dir: str) -> Dict[str, str]:
    """Create RL output directory structure."""
    dirs = {
        "models": os.path.join(base_output_dir, "models", "rl"),
        "plots": os.path.join(base_output_dir, "plots", "rl"),
        "logs": os.path.join(base_output_dir, "logs"),
        "tensorboard": os.path.join(base_output_dir, "tensorboard", "rl"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    return dirs


def save_episode_metrics_csv(
    history: Dict[str, Any],
    algorithm: str,
    save_dir: str,
) -> str:
    """Persist per-episode RL scalar metrics to CSV for experiment tracking."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{algorithm}_episodes.csv")
    rewards = history.get("episode_rewards", [])
    accs = history.get("episode_accuracies", [])
    losses = history.get("losses", [])
    lengths = history.get("episode_lengths", [])

    n = len(rewards)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["episode", "reward", "accuracy", "loss", "length"],
        )
        writer.writeheader()
        for idx in range(n):
            writer.writerow(
                {
                    "episode": idx + 1,
                    "reward": rewards[idx],
                    "accuracy": accs[idx] if idx < len(accs) else "",
                    "loss": losses[idx] if idx < len(losses) else "",
                    "length": lengths[idx] if idx < len(lengths) else "",
                }
            )
    logger.info("Episode metrics CSV saved to %s", path)
    return path


def set_random_seeds(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
