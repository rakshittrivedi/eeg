"""
EEG Environment Wrapper for Reinforcement Learning.

Implements a Gymnasium-compatible environment that presents EEG feature
vectors as states and provides rewards based on binary classification
decisions (HC vs PD).

Requirements: 2.1–2.6, 3.1–3.2, 4.1–4.2, 4.6, 8.1–8.7
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Epsilon used to guard against division-by-zero in band ratio computations
# and in normalization when a feature has zero (constant) variance.
_EPSILON = 1e-8


class EEGEnvironment(gym.Env):
    """
    Gymnasium-compatible environment for EEG-based Parkinson's Disease
    classification using reinforcement learning.

    State Space
    -----------
    Normalized EEG feature vector (float32, 1-D numpy array).
    Minimum 12 base features; up to 19 when metadata is available:
      - Base (12): delta, theta, alpha, beta (mean band powers),
        delta/theta ratio, alpha/theta ratio, beta/alpha ratio,
        plus cross-band statistics (mean, std, variance, max, min).
      - Metadata (<=7, optional): age, gender, hand, MMSE, NAART,
        disease_duration, season.

    Action Space
    ------------
    Discrete(2): {0: Healthy Control (HC), 1: Parkinson's Disease (PD)}.

    Reward Function
    ---------------
    +1.0 for correct classification, -1.0 for incorrect classification.

    Episode Termination
    -------------------
    An episode ends when all samples in the dataset have been visited once.
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mode: str = "train",
    ) -> None:
        """
        Initialise the EEG environment.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Feature matrix.  May contain NaN values for missing metadata.
        y : np.ndarray, shape (n_samples,)
            Binary labels (0 = HC, 1 = PD).
        mode : str, optional
            "train" or "test" – stored for external inspection; does not
            alter environment logic but can be used by training loops to
            switch data loaders.

        Requirements: 8.1, 2.1, 2.2, 2.3, 2.6, 3.1, 3.2
        """
        super().__init__()

        if X.ndim != 2:
            raise ValueError(
                f"X must be a 2-D array, got shape {X.shape}."
            )
        if y.ndim != 1:
            raise ValueError(
                f"y must be a 1-D array, got shape {y.shape}."
            )
        if len(X) != len(y):
            raise ValueError(
                f"X and y must have the same number of samples "
                f"(got {len(X)} vs {len(y)})."
            )
        if mode not in ("train", "test"):
            raise ValueError(
                f"mode must be 'train' or 'test', got '{mode}'."
            )

        # Store X as float32 and y; keep mode (Requirement 8.1)
        self.X: np.ndarray = X.astype(np.float32)
        self.y: np.ndarray = y
        self.mode: str = mode
        self.n_samples: int = len(X)
        self.n_features: int = X.shape[1]

        # ----------------------------------------------------------------
        # Fit StandardScaler for normalisation (Requirement 2.4)
        # We fit on non-NaN values column-wise so that missing metadata
        # columns do not corrupt the scaler fit.
        # ----------------------------------------------------------------
        self.scaler: StandardScaler = StandardScaler()
        # Replace NaN with column means before fitting so sklearn does not
        # raise; the actual imputation at inference time uses medians.
        X_for_fit = np.where(
            np.isnan(self.X),
            np.nanmean(self.X, axis=0),
            self.X,
        )
        self.scaler.fit(X_for_fit)

        # ----------------------------------------------------------------
        # Compute per-column medians for missing-value imputation
        # (Requirement 2.5).
        # medians[j] = median of column j computed over non-NaN values.
        # Falls back to 0.0 for columns that are entirely NaN.
        # ----------------------------------------------------------------
        self.medians: np.ndarray = np.where(
            np.all(np.isnan(self.X), axis=0),
            0.0,
            np.nanmedian(self.X, axis=0),
        ).astype(np.float32)

        # ----------------------------------------------------------------
        # Gymnasium spaces (Requirements 2.6, 3.1, 3.2)
        # ----------------------------------------------------------------
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(X.shape[1],),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)

        # ----------------------------------------------------------------
        # Episode state counters — public attributes (initialised here
        # and properly reset in reset()).
        # ----------------------------------------------------------------
        self.current_step: int = 0
        self.cumulative_reward: float = 0.0
        self.correct_predictions: int = 0
        self.total_predictions: int = 0

        logger.debug(
            "EEGEnvironment initialised: %d samples, %d features, mode=%s",
            self.n_samples,
            self.n_features,
            self.mode,
        )

    # ------------------------------------------------------------------
    # Core Gymnasium interface
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to the first sample.

        Resets self.current_step=0, self.cumulative_reward=0.0,
        self.correct_predictions=0, self.total_predictions=0.

        Returns
        -------
        observation : np.ndarray
            Normalised first feature vector (_normalize_state(self.X[0])).
        info : dict
            Empty dictionary (initial step has no episode statistics).

        Requirements: 8.2
        """
        super().reset(seed=seed)

        self.current_step = 0
        self.cumulative_reward = 0.0
        self.correct_predictions = 0
        self.total_predictions = 0

        initial_state = self._normalize_state(self.X[0])
        info: Dict[str, Any] = {}

        logger.debug("Environment reset. Initial step index: 0.")
        return initial_state, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one classification step.

        Parameters
        ----------
        action : int
            0 (HC) or 1 (PD).

        Returns
        -------
        next_state : np.ndarray
            Normalised feature vector for the next sample (or a zeros
            vector of shape observation_space.shape when terminated).
        reward : float
            +1.0 for correct classification, -1.0 for incorrect.
        terminated : bool
            True when all samples have been processed.
        truncated : bool
            Always False (no time-based truncation).
        info : dict
            {"true_label": int, "episode_accuracy": float,
             "cumulative_reward": float}

        Requirements: 8.3, 8.4, 8.5, 4.1, 4.2
        """
        if self.current_step >= self.n_samples:
            raise RuntimeError(
                "step() called after episode has terminated. "
                "Call reset() to begin a new episode."
            )

        true_label = int(self.y[self.current_step])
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
            next_state = self._normalize_state(self.X[self.current_step])

        episode_accuracy = (
            self.correct_predictions / self.total_predictions
            if self.total_predictions > 0
            else 0.0
        )

        info: Dict[str, Any] = {
            "true_label": true_label,
            "episode_accuracy": episode_accuracy,
            "cumulative_reward": self.cumulative_reward,
        }

        if terminated:
            info["episode_length"] = self.total_predictions
            logger.debug(
                "Episode complete. Accuracy=%.4f, Cumulative reward=%.2f",
                episode_accuracy,
                self.cumulative_reward,
            )

        return next_state, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Task 3.2 — Missing value imputation (Requirement 2.5)
    # ------------------------------------------------------------------

    def _impute_missing_values(self, state: np.ndarray) -> np.ndarray:
        """
        Replace NaN entries in *state* with the corresponding per-column
        median computed from the training data.

        Non-NaN values are left completely unchanged.

        Parameters
        ----------
        state : np.ndarray, shape (n_features,)
            Feature vector potentially containing NaN for missing metadata.

        Returns
        -------
        np.ndarray, shape (n_features,), dtype float32
            Feature vector with no NaN values.

        Requirements: 2.5
        """
        result = state.astype(np.float32).copy()
        nan_mask = np.isnan(result)
        if nan_mask.any():
            result[nan_mask] = self.medians[nan_mask]
        return result

    # ------------------------------------------------------------------
    # Task 3.2 — State normalization (Requirement 2.4)
    # ------------------------------------------------------------------

    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        """
        Impute missing values then normalise a feature vector to zero
        mean and unit variance using the fitted StandardScaler.

        Steps:
        1. Call _impute_missing_values(state) to replace any NaN.
        2. Apply self.scaler.transform to normalize (zero mean, unit variance).
        3. Return float32 1-D array (reshaped back from (1, n) to (n,)).

        To avoid division-by-zero for constant features (zero standard
        deviation), an epsilon of 1e-8 is added to the per-feature
        standard deviation before dividing.

        Parameters
        ----------
        state : np.ndarray, shape (n_features,)
            Raw feature vector (may contain NaN).

        Returns
        -------
        np.ndarray, shape (n_features,), dtype float32
            Normalised feature vector with no NaN values.

        Requirements: 2.4, 2.5
        """
        # Step 1: impute NaN values with column medians
        imputed = self._impute_missing_values(state)

        # Step 2: normalize using scaler with epsilon guard for zero-variance features
        state_2d = imputed.reshape(1, -1).astype(np.float32)
        mean_ = self.scaler.mean_.astype(np.float32)

        if self.scaler.scale_ is not None:
            std_ = self.scaler.scale_.astype(np.float32)
        else:
            std_ = np.ones(self.n_features, dtype=np.float32)

        # Add epsilon to guard against zero-variance (constant) features
        safe_std = std_ + _EPSILON

        normalized = (state_2d - mean_) / safe_std

        # Step 3: reshape back from (1, n) to (n,) as float32
        return normalized.reshape(-1).astype(np.float32)

    # ------------------------------------------------------------------
    # Task 3.2 — Reward function (Requirements 4.1, 4.2, 4.6)
    # ------------------------------------------------------------------

    def _compute_reward(self, action: int, true_label: int) -> float:
        """
        Compute the classification reward.

        Stateless and deterministic given the same (action, true_label).

        Parameters
        ----------
        action : int
            Agent's predicted class (0 or 1).
        true_label : int
            Ground-truth class (0 or 1).

        Returns
        -------
        float
            +1.0 if action == true_label, else -1.0.

        Requirements: 4.1, 4.2, 4.6
        """
        return 1.0 if action == true_label else -1.0

    # ------------------------------------------------------------------
    # Optional Gymnasium interface
    # ------------------------------------------------------------------

    def render(self) -> None:  # type: ignore[override]
        """Rendering is not supported for this environment."""

    def close(self) -> None:
        """Clean up resources (no-op for this environment)."""
