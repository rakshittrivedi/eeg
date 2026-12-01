"""
Deep Q-Network (DQN) agent with experience replay and target network.

Requirements: 5.1–5.7
"""

from __future__ import annotations

import copy
import logging
import random
from collections import deque
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl_agent import RLAgent, build_mlp
from rl_utils import (
    build_metadata,
    load_model_checkpoint,
    save_model_checkpoint,
)

logger = logging.getLogger(__name__)


class ReplayBuffer:
    """Circular buffer storing (s, a, r, s', done) transitions."""

    def __init__(self, capacity: int) -> None:
        self.buffer: Deque[Tuple] = deque(maxlen=capacity)

    def add(self, transition: Tuple) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> List[Tuple]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent(RLAgent):
    """DQN agent with epsilon-greedy exploration and hard target updates."""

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
        hidden_dims: List[int] = list(config["hidden_dims"])

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.q_network = build_mlp(
            state_dim, action_dim, hidden_dims
        ).to(self.device)
        self.target_network = copy.deepcopy(self.q_network).to(self.device)
        self.target_network.eval()

        self.replay_buffer = ReplayBuffer(self.buffer_size)
        self.optimizer = optim.Adam(
            self.q_network.parameters(), lr=self.learning_rate
        )

        self._update_steps: int = 0
        self._metadata: Dict[str, Any] = {}

    def _state_tensor(self, state: np.ndarray) -> torch.Tensor:
        return torch.FloatTensor(state).unsqueeze(0).to(self.device)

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

        states_t = torch.FloatTensor(np.array(states)).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        q_values = self.q_network(states_t).gather(1, actions_t.unsqueeze(1))

        with torch.no_grad():
            next_q = self.target_network(next_states_t).max(dim=1)[0]
            targets = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = nn.functional.mse_loss(q_values.squeeze(), targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._update_steps += 1
        if self._update_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(
                self.q_network.state_dict()
            )

        self.epsilon = max(
            self.epsilon_end,
            self.epsilon * self.epsilon_decay,
        )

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
