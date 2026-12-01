"""
Abstract RL Agent base class and shared utility functions.

Defines the uniform interface that DQN, PPO, and A3C agents must implement,
plus module-level helpers for building MLP networks and performing Polyak
(soft) target-network updates.

Requirements: 1.3, 1.4, 1.6, 5.1, 5.4, 6.1
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level utility functions
# ---------------------------------------------------------------------------


def build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: List[int],
) -> nn.Sequential:
    """
    Construct a multi-layer perceptron with ReLU activations.

    Architecture
    ------------
    Linear(input_dim → hidden_dims[0]) → ReLU
    Linear(hidden_dims[0] → hidden_dims[1]) → ReLU
    ...
    Linear(hidden_dims[-1] → output_dim)   ← no activation on the final layer

    Parameters
    ----------
    input_dim : int
        Dimensionality of the input feature vector.
    output_dim : int
        Dimensionality of the output (e.g. number of actions or 1 for value).
    hidden_dims : list of int
        Sizes of the hidden layers.  At least one element is expected; an
        empty list creates a single linear layer (linear model).

    Returns
    -------
    torch.nn.Sequential
        Ready-to-use PyTorch network module.

    Requirements: 5.1, 6.1
    """
    layers: List[nn.Module] = []
    prev_dim = input_dim

    for h_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, h_dim))
        layers.append(nn.ReLU())
        prev_dim = h_dim

    # Final output layer — no activation so the caller can apply whatever
    # is appropriate (argmax for Q-values, softmax for policies, etc.)
    layers.append(nn.Linear(prev_dim, output_dim))

    return nn.Sequential(*layers)


def polyak_update(
    target_net: nn.Module,
    source_net: nn.Module,
    tau: float,
) -> None:
    """
    Perform a Polyak (soft) update of *target_net* parameters towards
    *source_net* parameters.

    Update rule (applied parameter-wise, in-place):
        θ_target ← τ · θ_source + (1 − τ) · θ_target

    Parameters
    ----------
    target_net : nn.Module
        Network whose parameters are updated in-place.
    source_net : nn.Module
        Network whose parameters provide the update direction.
    tau : float
        Interpolation coefficient in [0, 1].
        - tau = 1.0  →  hard copy (target becomes identical to source)
        - tau ≈ 0.005 →  very slow, stable soft update (common DQN choice)

    Requirements: 5.4
    """
    if not isinstance(tau, (int, float)) or not (0.0 <= float(tau) <= 1.0):
        raise ValueError(f"tau must be in [0, 1], got {tau!r}.")

    with torch.no_grad():
        for target_param, source_param in zip(
            target_net.parameters(), source_net.parameters(), strict=True
        ):
            target_param.data.copy_(
                tau * source_param.data + (1.0 - tau) * target_param.data
            )


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


class RLAgent(ABC):
    """
    Abstract base class for reinforcement learning agents.

    All concrete agents (DQNAgent, PPOAgent, A3CAgent) must inherit from
    this class and implement every abstract method.  The :meth:`train` method
    provides a generic episode loop that concrete agents may override for
    algorithm-specific behaviour (e.g. A3C's multiprocessing loop).

    Parameters
    ----------
    state_dim : int
        Dimensionality of the observation / state vector.
    action_dim : int
        Number of discrete actions available to the agent.
    config : dict
        Hyperparameter dictionary, typically a sub-dict of ``RL_CONFIG``
        from ``src/config.py``.  Must contain a ``"gamma"`` key whose value
        is the discount factor with 0 < gamma < 1.

    Raises
    ------
    ValueError
        If ``config["gamma"]`` is not strictly in (0, 1).

    Requirements: 1.3, 1.4, 1.6
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
    ) -> None:
        self.state_dim: int = state_dim
        self.action_dim: int = action_dim
        self.config: Dict[str, Any] = config

        # Validate discount factor (Requirement 1.3)
        gamma = config.get("gamma")
        if gamma is None:
            raise ValueError(
                "config must contain a 'gamma' key (discount factor)."
            )
        if not (isinstance(gamma, (int, float)) and 0.0 < float(gamma) < 1.0):
            raise ValueError(
                f"gamma must satisfy 0 < gamma < 1, got {gamma!r}."
            )
        self.gamma: float = float(gamma)

        logger.debug(
            "%s initialised: state_dim=%d, action_dim=%d, gamma=%.4f",
            self.__class__.__name__,
            state_dim,
            action_dim,
            self.gamma,
        )

    # ------------------------------------------------------------------
    # Abstract interface — subclasses must implement all four methods
    # ------------------------------------------------------------------

    @abstractmethod
    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """
        Select an action given the current state.

        Parameters
        ----------
        state : np.ndarray
            Current environment observation.
        explore : bool, optional
            If True the agent may use exploration (e.g. ε-greedy, sampling).
            If False the agent acts greedily (evaluation mode).

        Returns
        -------
        int
            Selected action index (0 or 1 for binary classification).
        """

    def predict_proba(self, state: np.ndarray) -> np.ndarray:
        """Return probability distribution over discrete actions for `state`.

        Subclasses should override with policy probabilities or softmax Q-values
        so ROC-AUC and calibration metrics use continuous scores rather than
        hard binary predictions.
        """
        action = self.select_action(state, explore=False)
        probs = np.zeros(self.action_dim, dtype=np.float32)
        probs[int(action)] = 1.0
        return probs

    @abstractmethod
    def update(self, transition: Tuple) -> Dict[str, float]:
        """
        Update agent parameters given a single experience transition.

        Parameters
        ----------
        transition : tuple
            ``(state, action, reward, next_state, done)`` where:
            - state      : np.ndarray
            - action     : int
            - reward     : float
            - next_state : np.ndarray
            - done       : bool

        Returns
        -------
        dict
            Scalar training metrics (e.g. ``{"loss": 0.42, "q_mean": 1.1}``).
            May be empty if an update was not performed this step.
        """

    @abstractmethod
    def save_model(self, path: str) -> None:
        """
        Persist model weights and metadata to *path*.

        Parameters
        ----------
        path : str
            File path for the saved model (typically ``.pth`` for PyTorch).
        """

    @abstractmethod
    def load_model(self, path: str) -> None:
        """
        Restore model weights from *path*.

        Parameters
        ----------
        path : str
            File path of a previously saved model checkpoint.
        """

    # ------------------------------------------------------------------
    # Generic training loop (can be overridden by subclasses)
    # ------------------------------------------------------------------

    def train(
        self,
        env: Any,
        num_episodes: int,
    ) -> Dict[str, List]:
        """
        Run the agent through *num_episodes* episodes on *env*.

        This generic loop works for single-threaded agents (DQN, PPO).
        The A3CAgent overrides this method to launch parallel worker
        processes instead.

        Episode flow
        ------------
        1. ``env.reset()``  →  initial state
        2. Loop:
              a. ``select_action(state, explore=True)``
              b. ``env.step(action)``  →  (next_state, reward, terminated,
                                           truncated, info)
              c. ``update((state, action, reward, next_state, done))``
              d. Accumulate metrics from the info dict and update() return
        3. Log episode summary and append to history

        Parameters
        ----------
        env : EEGEnvironment (or any Gymnasium-compatible env)
            The training environment.
        num_episodes : int
            Number of full episodes to run.

        Returns
        -------
        dict with keys:
            - ``"episode_rewards"``   : list of float — cumulative reward
            - ``"episode_accuracies"``: list of float — accuracy per episode
            - ``"losses"``            : list of float — mean loss per episode
                                        (only episodes that produced at
                                        least one loss value are counted)

        Requirements: 1.4
        """
        history: Dict[str, List] = {
            "episode_rewards": [],
            "episode_accuracies": [],
            "losses": [],
        }

        for episode in range(1, num_episodes + 1):
            state, _info = env.reset()

            episode_reward: float = 0.0
            episode_losses: List[float] = []
            done: bool = False

            while not done:
                action = self.select_action(state, explore=True)
                next_state, reward, terminated, truncated, step_info = env.step(action)
                done = terminated or truncated

                transition = (state, action, reward, next_state, done)
                metrics = self.update(transition)

                episode_reward += reward
                if "loss" in metrics and metrics["loss"] is not None:
                    episode_losses.append(float(metrics["loss"]))

                state = next_state

            # Retrieve accuracy from the final step's info dict
            episode_accuracy: float = float(
                step_info.get("episode_accuracy", 0.0)
            )

            history["episode_rewards"].append(episode_reward)
            history["episode_accuracies"].append(episode_accuracy)
            if episode_losses:
                history["losses"].append(
                    float(np.mean(episode_losses))
                )

            logger.info(
                "Episode %d/%d | reward=%.2f | accuracy=%.4f | "
                "mean_loss=%s",
                episode,
                num_episodes,
                episode_reward,
                episode_accuracy,
                f"{np.mean(episode_losses):.6f}" if episode_losses else "N/A",
            )

        return history
