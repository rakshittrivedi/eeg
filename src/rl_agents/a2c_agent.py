"""Synchronous Advantage Actor-Critic (A2C) agent for EEG classification."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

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


class A2CAgent(RLAgent):
    """Deterministic synchronous A2C agent with entropy regularization."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
    ) -> None:
        super().__init__(state_dim, action_dim, config)

        self.learning_rate: float = float(config["learning_rate"])
        self.entropy_coef: float = float(config.get("entropy_coef", 0.01))
        self.value_loss_coef: float = float(config.get("value_loss_coef", 0.5))
        self.max_grad_norm: float = float(config.get("max_grad_norm", 0.5))
        self.bandit_mode: bool = bool(config.get("bandit_mode", True))
        hidden_dims: List[int] = list(config["hidden_dims"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if hidden_dims:
            self.shared = (
                build_mlp(state_dim, hidden_dims[-1], hidden_dims[:-1])
                if len(hidden_dims) > 1
                else build_mlp(state_dim, hidden_dims[0], [])
            ).to(self.device)
            feat_dim = hidden_dims[-1]
        else:
            self.shared = nn.Identity().to(self.device)
            feat_dim = state_dim

        self.actor_head = nn.Linear(feat_dim, action_dim).to(self.device)
        self.critic_head = nn.Linear(feat_dim, 1).to(self.device)

        params = (
            list(self.shared.parameters())
            + list(self.actor_head.parameters())
            + list(self.critic_head.parameters())
        )
        self.optimizer = optim.Adam(params, lr=self.learning_rate)
        self._rollout: List[Tuple[np.ndarray, int, float, np.ndarray, bool]] = []
        self._metadata: Dict[str, Any] = {}

    def _forward(self, state_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.shared(state_t)
        logits = self.actor_head(feat)
        value = self.critic_head(feat).squeeze(-1)
        return logits, value

    def _state_tensor(self, state: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    def predict_proba(self, state: np.ndarray) -> np.ndarray:
        """Return actor softmax probabilities for `state`."""
        with torch.no_grad():
            logits, _ = self._forward(self._state_tensor(state))
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            return probs.astype(np.float32)

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        with torch.no_grad():
            logits, _ = self._forward(self._state_tensor(state))
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            if explore:
                dist = torch.distributions.Categorical(probs=probs)
                return int(dist.sample().item())
            return int(probs.argmax().item())

    def update(self, transition: Tuple) -> Dict[str, float]:
        state, action, reward, next_state, done = transition
        self._rollout.append(
            (
                np.array(state, dtype=np.float32),
                int(action),
                float(reward),
                np.array(next_state, dtype=np.float32),
                bool(done),
            )
        )
        if not done:
            return {}

        states, actions, rewards, next_states, dones = zip(*self._rollout, strict=True)
        self._rollout.clear()

        states_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)

        logits, values = self._forward(states_t)
        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions_t)
        entropy = dist.entropy().mean()

        if self.bandit_mode:
            returns_t = rewards_t
        else:
            returns_list: List[float] = []
            with torch.no_grad():
                last_done = dones[-1]
                if last_done:
                    R = 0.0
                else:
                    _, next_v = self._forward(self._state_tensor(next_states[-1]))
                    R = float(next_v.item())
                for r, d in zip(reversed(rewards), reversed(dones), strict=True):
                    R = float(r) + self.gamma * R * (0.0 if d else 1.0)
                    returns_list.insert(0, R)
            returns_t = torch.as_tensor(returns_list, dtype=torch.float32, device=self.device)

        advantages = returns_t - values.detach()
        if len(advantages) > 1 and advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        policy_loss = -(log_probs * advantages).mean()
        value_loss = nn.functional.mse_loss(values, returns_t)
        loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.shared.parameters())
            + list(self.actor_head.parameters())
            + list(self.critic_head.parameters()),
            max_norm=self.max_grad_norm,
        )
        self.optimizer.step()

        return {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
        }

    def save_model(self, path: str) -> None:
        metadata = build_metadata(
            algorithm="A2C",
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hyperparameters=dict(self.config),
            final_test_accuracy=self._metadata.get("final_test_accuracy"),
            convergence_episode=self._metadata.get("convergence_episode"),
        )
        save_model_checkpoint(
            path,
            {
                "shared": self.shared.state_dict(),
                "actor_head": self.actor_head.state_dict(),
                "critic_head": self.critic_head.state_dict(),
            },
            {"optimizer": self.optimizer.state_dict()},
            metadata,
        )

    def load_model(self, path: str) -> None:
        checkpoint = load_model_checkpoint(path)
        state = checkpoint["model_state_dict"]
        self.shared.load_state_dict(state["shared"])
        self.actor_head.load_state_dict(state["actor_head"])
        self.critic_head.load_state_dict(state["critic_head"])
        opt_state = checkpoint.get("optimizer_state_dict", {})
        if "optimizer" in opt_state:
            self.optimizer.load_state_dict(opt_state["optimizer"])
        self._metadata = checkpoint.get("metadata", {})

    def set_metadata(self, **kwargs: Any) -> None:
        self._metadata.update(kwargs)
