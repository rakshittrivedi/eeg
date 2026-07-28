"""
Asynchronous Advantage Actor-Critic (A3C) agent with parallel workers.

Requirements: 7.1–7.7
"""

from __future__ import annotations

import copy
import logging
import multiprocessing as mp
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl_agent import RLAgent, build_mlp
from rl_utils import (
    build_metadata,
    load_model_checkpoint,
    save_model_checkpoint,
    set_random_seeds,
)

logger = logging.getLogger(__name__)


class SharedAdam(optim.Adam):
    """Adam optimizer with shared state for multiprocessing."""

    def __init__(self, params, lr: float = 1e-3, **kwargs: Any) -> None:
        super().__init__(params, lr=lr, **kwargs)
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                state["step"] = torch.zeros(1)
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)
                state["step"].share_memory_()
                state["exp_avg"].share_memory_()
                state["exp_avg_sq"].share_memory_()


class ActorCriticNetwork(nn.Module):
    """Shared actor-critic network with common hidden layers."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int],
    ) -> None:
        super().__init__()
        if hidden_dims:
            if len(hidden_dims) > 1:
                self.shared = build_mlp(
                    state_dim, hidden_dims[-1], hidden_dims[:-1]
                )
            else:
                self.shared = build_mlp(
                    state_dim, hidden_dims[0], []
                )
            feat_dim = hidden_dims[-1]
        else:
            self.shared = nn.Identity()
            feat_dim = state_dim
        self.actor_head = nn.Linear(feat_dim, action_dim)
        self.critic_head = nn.Linear(feat_dim, 1)

    def forward(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(state)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value


def _state_dict_to_numpy(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v.cpu().numpy() for k, v in state_dict.items()}


def _load_numpy_state(
    network: ActorCriticNetwork, numpy_state: Dict[str, Any]
) -> None:
    state = {
        k: torch.from_numpy(np.array(v))
        for k, v in numpy_state.items()
    }
    network.load_state_dict(state)


def _a3c_worker(
    worker_id: int,
    global_state_dict: Any,
    lock: Any,
    config: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    num_episodes: int,
    seed: int,
    result_queue: Any,
) -> None:
    """Module-level worker entry point for multiprocessing."""
    set_random_seeds(seed + worker_id)

    from rl_environment import EEGEnvironment

    state_dim = X.shape[1]
    action_dim = 2
    hidden_dims = list(config["hidden_dims"])
    gamma = float(config["gamma"])
    n_step = int(config["n_step"])
    entropy_coef = float(config["entropy_coef"])
    value_loss_coef = float(config["value_loss_coef"])
    lr = float(config["learning_rate"])

    env = EEGEnvironment(X, y, mode="train")
    local_net = ActorCriticNetwork(state_dim, action_dim, hidden_dims)
    _load_numpy_state(local_net, dict(global_state_dict))

    device = torch.device("cpu")
    local_net.to(device)

    worker_rewards: List[float] = []
    worker_accuracies: List[float] = []
    worker_losses: List[float] = []

    for _episode in range(num_episodes):
        with lock:
            _load_numpy_state(local_net, dict(global_state_dict))

        state, _ = env.reset()
        done = False
        episode_reward = 0.0
        step_info: Dict[str, Any] = {}

        states_buf: List[np.ndarray] = []
        actions_buf: List[int] = []
        rewards_buf: List[float] = []
        values_buf: List[float] = []

        while not done:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            logits, value = local_net(state_t)
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs=probs.squeeze(0))
            action = int(dist.sample().item())

            next_state, reward, terminated, truncated, step_info = env.step(
                action
            )
            done = terminated or truncated

            states_buf.append(np.array(state, dtype=np.float32))
            actions_buf.append(action)
            rewards_buf.append(float(reward))
            values_buf.append(float(value.item()))
            episode_reward += reward
            state = next_state

            if len(states_buf) >= n_step or done:
                loss = _compute_a3c_loss(
                    local_net,
                    states_buf,
                    actions_buf,
                    rewards_buf,
                    values_buf,
                    done,
                    next_state,
                    gamma,
                    n_step,
                    entropy_coef,
                    value_loss_coef,
                    device,
                )

                local_net.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    local_net.parameters(), max_norm=0.5
                )

                with lock:
                    _apply_gradients_to_global(
                        global_state_dict, local_net, lr
                    )
                    _load_numpy_state(local_net, dict(global_state_dict))

                worker_losses.append(float(loss.item()))
                states_buf.clear()
                actions_buf.clear()
                rewards_buf.clear()
                values_buf.clear()

        worker_rewards.append(episode_reward)
        worker_accuracies.append(
            float(step_info.get("episode_accuracy", 0.0))
        )

    result_queue.put(
        {
            "worker_id": worker_id,
            "episode_rewards": worker_rewards,
            "episode_accuracies": worker_accuracies,
            "losses": worker_losses,
        }
    )


def _compute_a3c_loss(
    network: ActorCriticNetwork,
    states: List[np.ndarray],
    actions: List[int],
    rewards: List[float],
    values: List[float],
    done: bool,
    next_state: np.ndarray,
    gamma: float,
    n_step: int,
    entropy_coef: float,
    value_loss_coef: float,
    device: torch.device,
) -> torch.Tensor:
    """Compute n-step returns and A3C loss."""
    n = len(states)
    if n == 0:
        return torch.tensor(0.0, requires_grad=True)

    with torch.no_grad():
        if done:
            bootstrap = 0.0
        else:
            ns_t = torch.FloatTensor(next_state).unsqueeze(0).to(device)
            _, bootstrap_v = network(ns_t)
            bootstrap = float(bootstrap_v.item())

        R = bootstrap
        returns: List[float] = []
        for r in reversed(rewards):
            R = r + gamma * R
            returns.insert(0, R)

    states_t = torch.FloatTensor(np.array(states)).to(device)
    actions_t = torch.LongTensor(actions).to(device)
    returns_t = torch.FloatTensor(returns).to(device)

    logits, pred_values = network(states_t)
    probs = torch.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs=probs)
    log_probs = dist.log_prob(actions_t)
    entropy = dist.entropy().mean()

    advantages = returns_t - pred_values.detach()
    policy_loss = -(log_probs * advantages).mean()
    value_loss = nn.functional.mse_loss(pred_values, returns_t)

    return (
        policy_loss
        + value_loss_coef * value_loss
        - entropy_coef * entropy
    )


def _apply_gradients_to_global(
    global_state_dict: Any,
    local_net: ActorCriticNetwork,
    lr: float,
) -> None:
    """Simple SGD-style update applied directly to global weights."""
    with torch.no_grad():
        for name, param in local_net.named_parameters():
            if param.grad is not None and name in global_state_dict:
                updated = (
                    np.array(global_state_dict[name])
                    - lr * param.grad.cpu().numpy()
                )
                global_state_dict[name] = updated
                param.data.copy_(torch.from_numpy(updated))


class A3CAgent(RLAgent):
    """A3C coordinator launching parallel worker processes."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
    ) -> None:
        super().__init__(state_dim, action_dim, config)

        self.learning_rate: float = float(config["learning_rate"])
        self.num_workers: int = int(config["num_workers"])
        self.n_step: int = int(config["n_step"])
        self.entropy_coef: float = float(config["entropy_coef"])
        self.value_loss_coef: float = float(config["value_loss_coef"])
        hidden_dims: List[int] = list(config["hidden_dims"])

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.global_network = ActorCriticNetwork(
            state_dim, action_dim, hidden_dims
        ).to(self.device)
        self.global_network.share_memory()

        self.lock = mp.Lock()
        self._metadata: Dict[str, Any] = {}
        self._train_data: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._random_seed: int = 42

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            logits, _ = self.global_network(state_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            if explore:
                dist = torch.distributions.Categorical(probs=probs)
                return int(dist.sample().item())
            return int(probs.argmax().item())

    def update(self, transition: Tuple) -> Dict[str, float]:
        return {}

    def set_training_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seed: int = 42,
    ) -> None:
        self._train_data = (X, y)
        self._random_seed = seed

    def train(
        self,
        env: Any,
        num_episodes: int,
    ) -> Dict[str, List]:
        if self._train_data is None:
            self._train_data = (env.X, env.y)

        X, y = self._train_data
        episodes_per_worker = max(1, num_episodes // self.num_workers)

        global_state = _state_dict_to_numpy(
            self.global_network.state_dict()
        )

        manager = mp.Manager()
        shared_state = manager.dict(global_state)
        lock = manager.Lock()
        result_queue = manager.Queue()

        processes: List[mp.Process] = []
        ctx = mp.get_context("spawn")

        for worker_id in range(self.num_workers):
            p = ctx.Process(
                target=_a3c_worker,
                args=(
                    worker_id,
                    shared_state,
                    lock,
                    dict(self.config),
                    X,
                    y,
                    episodes_per_worker,
                    self._random_seed,
                    result_queue,
                ),
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        _load_numpy_state(
            self.global_network, dict(shared_state)
        )

        history: Dict[str, List] = {
            "episode_rewards": [],
            "episode_accuracies": [],
            "losses": [],
        }

        while not result_queue.empty():
            worker_result = result_queue.get()
            history["episode_rewards"].extend(
                worker_result["episode_rewards"]
            )
            history["episode_accuracies"].extend(
                worker_result["episode_accuracies"]
            )
            if worker_result["losses"]:
                history["losses"].append(
                    float(np.mean(worker_result["losses"]))
                )

        for episode_idx, reward in enumerate(
            history["episode_rewards"], start=1
        ):
            acc = (
                history["episode_accuracies"][episode_idx - 1]
                if episode_idx <= len(history["episode_accuracies"])
                else 0.0
            )
            logger.info(
                "Episode %d | reward=%.2f | accuracy=%.4f",
                episode_idx,
                reward,
                acc,
            )

        return history

    def save_model(self, path: str) -> None:
        metadata = build_metadata(
            algorithm="A3C",
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hyperparameters=dict(self.config),
            final_test_accuracy=self._metadata.get("final_test_accuracy"),
            convergence_episode=self._metadata.get("convergence_episode"),
        )
        save_model_checkpoint(
            path,
            self.global_network.state_dict(),
            {},
            metadata,
        )

    def load_model(self, path: str) -> None:
        checkpoint = load_model_checkpoint(path)
        self.global_network.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self._metadata = checkpoint.get("metadata", {})

    def set_metadata(self, **kwargs: Any) -> None:
        self._metadata.update(kwargs)
