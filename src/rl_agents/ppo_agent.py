"""Proximal Policy Optimization (PPO) agent with GAE / contextual-bandit advantage."""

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


class PPOAgent(RLAgent):
    """PPO agent with clipped surrogate objective and separate actor/critic."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
    ) -> None:
        super().__init__(state_dim, action_dim, config)

        self.actor_lr: float = float(config["actor_lr"])
        self.critic_lr: float = float(config["critic_lr"])
        self.clip_epsilon: float = float(config["clip_epsilon"])
        self.gae_lambda: float = float(config["gae_lambda"])
        self.trajectory_length: int = int(config["trajectory_length"])
        self.num_epochs: int = int(config["num_epochs"])
        self.batch_size: int = int(config["batch_size"])
        self.entropy_coef: float = float(config["entropy_coef"])
        self.bandit_mode: bool = bool(config.get("bandit_mode", False))
        hidden_dims: List[int] = list(config["hidden_dims"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor = build_mlp(state_dim, action_dim, hidden_dims).to(self.device)
        self.critic = build_mlp(state_dim, 1, hidden_dims).to(self.device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_lr)

        self.trajectory_buffer: List[Dict[str, Any]] = []
        self._metadata: Dict[str, Any] = {}

    def _state_tensor(self, state: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    def predict_proba(self, state: np.ndarray) -> np.ndarray:
        """Return actor softmax probabilities for `state`."""
        with torch.no_grad():
            logits = self.actor(self._state_tensor(state))
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            return probs.astype(np.float32)

    def _get_action_and_log_prob(
        self,
        state: np.ndarray,
        explore: bool,
    ) -> Tuple[int, float, float]:
        with torch.no_grad():
            state_t = self._state_tensor(state)
            logits = self.actor(state_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            dist = torch.distributions.Categorical(probs=probs)
            action_t = dist.sample() if explore else probs.argmax()
            log_prob = float(dist.log_prob(action_t).item())
            value = float(self.critic(state_t).item())
            return int(action_t.item()), log_prob, value

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        action, log_prob, value = self._get_action_and_log_prob(state, explore)
        self._last_log_prob = log_prob
        self._last_value = value
        return action

    def update(self, transition: Tuple) -> Dict[str, float]:
        state, action, reward, next_state, done = transition

        log_prob = getattr(self, "_last_log_prob", 0.0)
        value = getattr(self, "_last_value", 0.0)

        with torch.no_grad():
            if done or self.bandit_mode:
                next_value = 0.0
            else:
                next_value = float(self.critic(self._state_tensor(next_state)).item())

        self.trajectory_buffer.append(
            {
                "state": np.array(state, dtype=np.float32),
                "action": int(action),
                "log_prob": log_prob,
                "reward": float(reward),
                "value": value,
                "next_value": next_value,
                "done": bool(done or self.bandit_mode),
            }
        )

        if len(self.trajectory_buffer) < self.trajectory_length:
            return {}

        return self._perform_ppo_update()

    def _compute_gae(self) -> Tuple[np.ndarray, np.ndarray]:
        rewards = [t["reward"] for t in self.trajectory_buffer]
        values = [t["value"] for t in self.trajectory_buffer]
        dones = [t["done"] for t in self.trajectory_buffer]
        next_values = [t["next_value"] for t in self.trajectory_buffer]

        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)

        gae = 0.0
        for t in reversed(range(n)):
            if dones[t]:
                delta = rewards[t] - values[t]
                gae = delta
            else:
                delta = rewards[t] + self.gamma * next_values[t] - values[t]
                gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        adv_std = advantages.std()
        if adv_std > 1e-8:
            advantages = (advantages - advantages.mean()) / adv_std

        return advantages, returns

    def _perform_ppo_update(self) -> Dict[str, float]:
        advantages, returns = self._compute_gae()

        states = np.array([t["state"] for t in self.trajectory_buffer])
        actions = np.array([t["action"] for t in self.trajectory_buffer])
        old_log_probs = np.array([t["log_prob"] for t in self.trajectory_buffer])

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        old_log_probs_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        n_updates = 0

        n_samples = len(states)
        indices = np.arange(n_samples)

        for _ in range(self.num_epochs):
            np.random.shuffle(indices)
            for start in range(0, n_samples, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]

                batch_states = states_t[batch_idx]
                batch_actions = actions_t[batch_idx]
                batch_old_log_probs = old_log_probs_t[batch_idx]
                batch_advantages = advantages_t[batch_idx]
                batch_returns = returns_t[batch_idx]

                logits = self.actor(batch_states)
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs=probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                log_ratio = new_log_probs - batch_old_log_probs
                ratio = torch.exp(log_ratio)
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * batch_advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                values = self.critic(batch_states).squeeze(-1)
                critic_loss = nn.functional.mse_loss(values, batch_returns)

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
                self.critic_optimizer.step()

                with torch.no_grad():
                    # Schulman unbiased non-negative KL estimator: (r - 1) - log(r)
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()

                total_actor_loss += float(actor_loss.item())
                total_critic_loss += float(critic_loss.item())
                total_entropy += float(entropy.item())
                total_kl += approx_kl
                n_updates += 1

        self.trajectory_buffer.clear()

        mean_entropy = total_entropy / max(n_updates, 1)
        mean_kl = total_kl / max(n_updates, 1)

        if mean_entropy == 0.0:
            logger.warning("PPO policy entropy is zero — check exploration.")

        return {
            "loss": total_actor_loss / max(n_updates, 1),
            "policy_loss": total_actor_loss / max(n_updates, 1),
            "value_loss": total_critic_loss / max(n_updates, 1),
            "entropy": mean_entropy,
            "kl_div": mean_kl,
        }

    def save_model(self, path: str) -> None:
        metadata = build_metadata(
            algorithm="PPO",
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hyperparameters=dict(self.config),
            final_test_accuracy=self._metadata.get("final_test_accuracy"),
            convergence_episode=self._metadata.get("convergence_episode"),
        )
        save_model_checkpoint(
            path,
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
            },
            {
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            metadata,
        )

    def load_model(self, path: str) -> None:
        checkpoint = load_model_checkpoint(path)
        model_state = checkpoint["model_state_dict"]
        self.actor.load_state_dict(model_state["actor"])
        self.critic.load_state_dict(model_state["critic"])
        opt_state = checkpoint.get("optimizer_state_dict", {})
        if "actor_optimizer" in opt_state:
            self.actor_optimizer.load_state_dict(opt_state["actor_optimizer"])
        if "critic_optimizer" in opt_state:
            self.critic_optimizer.load_state_dict(opt_state["critic_optimizer"])
        self._metadata = checkpoint.get("metadata", {})

    def set_metadata(self, **kwargs: Any) -> None:
        self._metadata.update(kwargs)
