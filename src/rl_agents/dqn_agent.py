"""Deep Q-Network (DQN) agent with O(1) ring replay buffer and target network."""

from __future__ import annotations

import copy
import logging
import random
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl_agent import RLAgent, build_mlp, polyak_update
from rl_utils import (
    build_metadata,
    load_model_checkpoint,
    save_model_checkpoint,
)

logger = logging.getLogger(__name__)


class ReplayBuffer:
    """Fixed-capacity O(1) circular ring buffer storing (s, a, r, s', done) transitions."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"ReplayBuffer capacity must be > 0, got {capacity}.")
        self.capacity = int(capacity)
        self.buffer: List[Tuple] = []
        self._pos: int = 0

    def add(self, transition: Tuple) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self._pos] = transition
        self._pos = (self._pos + 1) % self.capacity

    def sample(self, batch_size: int) -> List[Tuple]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent(RLAgent):
    """DQN agent with epsilon-greedy exploration, target updates, and bandit option."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
    ) -> None:
        super().__init__(state_dim, action_dim, config)

        self.learning_rate: float = float(config["learning_rate"])
        self.epsilon: float = float(config["epsilon_start"])
        self.epsilon_end: float = float(config["epsilon_end"])
        self.epsilon_decay: float = float(config["epsilon_decay"])
        self.buffer_size: int = int(config["buffer_size"])
        self.batch_size: int = int(config["batch_size"])
        self.target_update_freq: int = int(config["target_update_freq"])
        self.tau: float = float(config.get("tau", 1.0))
        self.bandit_mode: bool = bool(config.get("bandit_mode", False))
        hidden_dims: List[int] = list(config["hidden_dims"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q_network = build_mlp(state_dim, action_dim, hidden_dims).to(self.device)
        self.target_network = copy.deepcopy(self.q_network).to(self.device)
        self.target_network.eval()

        self.replay_buffer = ReplayBuffer(self.buffer_size)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)

        self._update_steps: int = 0
        self._metadata: Dict[str, Any] = {}

    def _state_tensor(self, state: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    def predict_proba(self, state: np.ndarray) -> np.ndarray:
        """Return softmax action probabilities derived from Q-values."""
        with torch.no_grad():
            q_values = self.q_network(self._state_tensor(state))
            probs = torch.softmax(q_values, dim=-1).squeeze(0).cpu().numpy()
            return probs.astype(np.float32)

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            q_values = self.q_network(self._state_tensor(state))
            return int(q_values.argmax(dim=1).item())

    def update(self, transition: Tuple) -> Dict[str, float]:
        self.replay_buffer.add(transition)

        if len(self.replay_buffer) < self.batch_size:
            return {}

        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch, strict=True)

        states_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        q_values = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.bandit_mode:
                targets = rewards_t
            else:
                next_q = self.target_network(next_states_t).max(dim=1)[0]
                targets = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = nn.functional.mse_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._update_steps += 1
        if self.tau < 1.0:
            polyak_update(self.target_network, self.q_network, self.tau)
        elif self._update_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        q_mean = float(q_values.mean().item())
        return {"loss": float(loss.item()), "q_mean": q_mean}

    def save_model(self, path: str) -> None:
        metadata = build_metadata(
            algorithm="DQN",
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hyperparameters=dict(self.config),
            final_test_accuracy=self._metadata.get("final_test_accuracy"),
            convergence_episode=self._metadata.get("convergence_episode"),
        )
        save_model_checkpoint(
            path,
            self.q_network.state_dict(),
            {"optimizer": self.optimizer.state_dict()},
            metadata,
        )

    def load_model(self, path: str) -> None:
        checkpoint = load_model_checkpoint(path)
        self.q_network.load_state_dict(checkpoint["model_state_dict"])
        self.target_network.load_state_dict(checkpoint["model_state_dict"])
        opt_state = checkpoint.get("optimizer_state_dict", {})
        if "optimizer" in opt_state:
            self.optimizer.load_state_dict(opt_state["optimizer"])
        self._metadata = checkpoint.get("metadata", {})

    def set_metadata(self, **kwargs: Any) -> None:
        self._metadata.update(kwargs)
