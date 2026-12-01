"""EEG Environment Wrapper for Reinforcement Learning.

Implements a Gymnasium-compatible environment presenting normalized EEG feature
vectors as states and providing configurable symmetric, clinical-asymmetric, or
class-balanced rewards for PD vs HC classification.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

_EPSILON = 1e-8
_VALID_REWARD_MODES = ("symmetric", "clinical", "balanced")


class EEGEnvironment(gym.Env):
    """Gymnasium-compatible environment for EEG-based PD vs HC classification.

    Note on MDP vs Contextual Bandit Structure
    ------------------------------------------
    When each row in ``X`` represents an independent subject recording, there is
    no causal state transition from subject ``t`` to subject ``t+1``. Presenting
    subjects in shuffled episode order (``shuffle=True`` during training) prevents
    agents from memorizing dataset index ordering, and setting
    ``bandit_mode=True`` instructs agents not to bootstrap TD/GAE targets across
    unrelated subjects.
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mode: str = "train",
        *,
        scaler: Optional[StandardScaler] = None,
        medians: Optional[np.ndarray] = None,
        shuffle: bool = False,
        seed: Optional[int] = None,
        reward_config: Optional[Dict[str, Any]] = None,
        bandit_mode: bool = False,
    ) -> None:
        super().__init__()

        if X.ndim != 2:
            raise ValueError(f"X must be a 2-D array, got shape {X.shape}.")
        if y.ndim != 1:
            raise ValueError(f"y must be a 1-D array, got shape {y.shape}.")
        if len(X) != len(y):
            raise ValueError(
                f"X and y must have the same number of samples (got {len(X)} vs {len(y)})."
            )
        if len(X) == 0:
            raise ValueError("X and y must contain at least one sample.")
        if mode not in ("train", "test"):
            raise ValueError(f"mode must be 'train' or 'test', got '{mode}'.")

        self.X: np.ndarray = X.astype(np.float32)
        self.y: np.ndarray = y.astype(np.int64)
        self.mode: str = mode
        self.n_samples: int = len(X)
        self.n_features: int = X.shape[1]
        self.shuffle: bool = shuffle
        self.bandit_mode: bool = bandit_mode
        self._rng: np.random.Generator = np.random.default_rng(seed)

        # Configure reward shaping
        rcfg = dict(reward_config or {})
        self.reward_mode: str = str(rcfg.get("mode", "symmetric")).lower()
        if self.reward_mode not in _VALID_REWARD_MODES:
            raise ValueError(
                f"reward_mode must be one of {_VALID_REWARD_MODES}, got '{self.reward_mode}'."
            )
        self.tp_reward: float = float(rcfg.get("tp_reward", 1.0))
        self.tn_reward: float = float(rcfg.get("tn_reward", 1.0))
        self.fp_penalty: float = float(rcfg.get("fp_penalty", -1.0))
        self.fn_penalty: float = float(rcfg.get("fn_penalty", -2.0))

        # Inverse-class-frequency weights for balanced mode
        n_pos = max(1, int(np.sum(self.y == 1)))
        n_neg = max(1, int(np.sum(self.y == 0)))
        self._pos_weight: float = self.n_samples / (2.0 * n_pos)
        self._neg_weight: float = self.n_samples / (2.0 * n_neg)

        # Fit or reuse normalization parameters (medians + StandardScaler)
        if medians is not None:
            self.medians = np.asarray(medians, dtype=np.float32)
        else:
            self.medians = np.where(
                np.all(np.isnan(self.X), axis=0),
                0.0,
                np.nanmedian(self.X, axis=0),
            ).astype(np.float32)

        if scaler is not None:
            self.scaler = scaler
        else:
            self.scaler = StandardScaler()
            X_for_fit = np.where(
                np.isnan(self.X),
                self.medians,
                self.X,
            )
            self.scaler.fit(X_for_fit)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(X.shape[1],),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)

        self._order: np.ndarray = np.arange(self.n_samples)
        self.current_step: int = 0
        self.cumulative_reward: float = 0.0
        self.correct_predictions: int = 0
        self.total_predictions: int = 0

        logger.debug(
            "EEGEnvironment initialised: %d samples, %d features, mode=%s, reward=%s",
            self.n_samples,
            self.n_features,
            self.mode,
            self.reward_mode,
        )

    def get_normalization_state(self) -> Tuple[StandardScaler, np.ndarray]:
        """Return fitted (scaler, medians) so test environments share training stats."""
        return self.scaler, self.medians

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset episode counters and optional sample permutation."""
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self.shuffle:
            self._order = self._rng.permutation(self.n_samples)
        else:
            self._order = np.arange(self.n_samples)

        self.current_step = 0
        self.cumulative_reward = 0.0
        self.correct_predictions = 0
        self.total_predictions = 0

        initial_state = self._normalize_state(self.X[self._order[0]])
        return initial_state, {}

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one classification step."""
        if self.current_step >= self.n_samples:
            raise RuntimeError(
                "step() called after episode has terminated. "
                "Call reset() to begin a new episode."
            )
        if int(action) not in (0, 1):
            raise ValueError(f"Invalid action {action}; expected 0 or 1.")

        sample_idx = int(self._order[self.current_step])
        true_label = int(self.y[sample_idx])
        reward = self._compute_reward(int(action), true_label)

        self.cumulative_reward += reward
        self.total_predictions += 1
        self.correct_predictions += int(int(action) == true_label)

        self.current_step += 1
        terminated = self.current_step >= self.n_samples
        truncated = False

        if terminated:
            next_state = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            next_idx = int(self._order[self.current_step])
            next_state = self._normalize_state(self.X[next_idx])

        episode_accuracy = (
            self.correct_predictions / self.total_predictions
            if self.total_predictions > 0
            else 0.0
        )

        info: Dict[str, Any] = {
            "true_label": true_label,
            "sample_index": sample_idx,
            "episode_accuracy": episode_accuracy,
            "cumulative_reward": self.cumulative_reward,
            "is_bandit_step": self.bandit_mode,
        }
        if terminated:
            info["episode_length"] = self.total_predictions

        return next_state, reward, terminated, truncated, info

    def _impute_missing_values(self, state: np.ndarray) -> np.ndarray:
        """Replace NaN entries with training medians."""
        result = state.astype(np.float32).copy()
        nan_mask = np.isnan(result)
        if nan_mask.any():
            result[nan_mask] = self.medians[nan_mask]
        return result

    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Impute missing values and standardize with epsilon variance guard."""
        imputed = self._impute_missing_values(state)
        state_2d = imputed.reshape(1, -1).astype(np.float32)
        mean_ = self.scaler.mean_.astype(np.float32)

        if self.scaler.scale_ is not None:
            std_ = self.scaler.scale_.astype(np.float32)
        else:
            std_ = np.ones(self.n_features, dtype=np.float32)

        safe_std = std_ + _EPSILON
        normalized = (state_2d - mean_) / safe_std
        return normalized.reshape(-1).astype(np.float32)

    def _compute_reward(self, action: int, true_label: int) -> float:
        """Compute deterministic reward under the configured reward mode."""
        if self.reward_mode == "symmetric":
            return 1.0 if action == true_label else -1.0

        if self.reward_mode == "clinical":
            if true_label == 1 and action == 1:
                return self.tp_reward
            if true_label == 0 and action == 0:
                return self.tn_reward
            if true_label == 0 and action == 1:
                return self.fp_penalty
            return self.fn_penalty

        # balanced inverse-class-frequency mode
        weight = self._pos_weight if true_label == 1 else self._neg_weight
        return weight if action == true_label else -weight

    def render(self) -> None:  # type: ignore[override]
        """Rendering is not supported for this environment."""

    def close(self) -> None:
        """Clean up resources."""
