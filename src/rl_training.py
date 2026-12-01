"""
RL training orchestration: agent factory, checkpointing, and pipeline entry.

Requirements: 9.1–9.5, 13.1–13.7
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from rl_agents.a3c_agent import A3CAgent
from rl_agents.dqn_agent import DQNAgent
from rl_agents.ppo_agent import PPOAgent
from rl_agent import RLAgent
from rl_environment import EEGEnvironment
from rl_utils import (
    check_numerical_instability,
    ensure_rl_output_dirs,
    handle_training_error,
    save_training_history,
    set_random_seeds,
    setup_rl_file_logger,
    validate_rl_config,
)

logger = logging.getLogger(__name__)

_ALGORITHMS = ("DQN", "PPO", "A3C")


def create_agent(
    algorithm: str,
    state_dim: int,
    action_dim: int,
    config: Dict[str, Any],
) -> RLAgent:
    """Factory function returning the requested RL agent."""
    algo = algorithm.upper()
    if algo == "DQN":
        return DQNAgent(state_dim, action_dim, config)
    if algo == "PPO":
        return PPOAgent(state_dim, action_dim, config)
    if algo == "A3C":
        return A3CAgent(state_dim, action_dim, config)
    raise ValueError(
        f"Unknown algorithm: {algorithm!r}. "
        f"Expected one of {_ALGORITHMS}."
    )


def checkpoint_callback(
    agent: RLAgent,
    algorithm: str,
    episode: int,
    checkpoint_freq: int,
    models_dir: str,
) -> None:
    """Save model checkpoint every checkpoint_freq episodes."""
    if checkpoint_freq <= 0 or episode % checkpoint_freq != 0:
        return
    path = os.path.join(
        models_dir, f"{algorithm}_ep{episode}.pth"
    )
    agent.save_model(path)
    logger.info("Checkpoint saved: %s", path)


def _train_single_agent(
    algorithm: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
    output_dirs: Dict[str, str],
    writer: Any = None,
) -> Dict[str, Any]:
    """Train one RL agent with checkpointing and evaluation."""
    from rl_benchmarking import log_gpu_utilization, measure_training_time
    from rl_evaluation import analyze_convergence, evaluate_rl_agent

    algo_config = dict(config[algorithm])
    num_episodes = int(config["num_episodes"])
    checkpoint_freq = int(config["checkpoint_freq"])
    seed = int(config["random_seed"])

    set_random_seeds(seed)
    env = EEGEnvironment(X_train, y_train, mode="train")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = create_agent(algorithm, state_dim, action_dim, algo_config)

    if isinstance(agent, A3CAgent):
        agent.set_training_data(X_train, y_train, seed=seed)

    if algorithm == "PPO" and len(X_train) < algo_config.get(
        "trajectory_length", 2048
    ):
        algo_config["trajectory_length"] = max(len(X_train), 8)
        agent = create_agent(
            algorithm, state_dim, action_dim, algo_config
        )

    models_dir = output_dirs["models"]
    start_time = time.time()
    history: Dict[str, List] = {
        "episode_rewards": [],
        "episode_accuracies": [],
        "episode_lengths": [],
        "losses": [],
    }

    current_episode = 0

    try:
        if algorithm == "A3C":
            raw_history = agent.train(env, num_episodes)
            history.update(raw_history)
        else:
            for episode in range(1, num_episodes + 1):
                current_episode = episode
                state, _ = env.reset()
                episode_reward = 0.0
                episode_losses: List[float] = []
                done = False
                step_info: Dict[str, Any] = {}

                while not done:
                    action = agent.select_action(state, explore=True)
                    next_state, reward, terminated, truncated, step_info = (
                        env.step(action)
                    )
                    done = terminated or truncated

                    metrics = agent.update(
                        (state, action, reward, next_state, done)
                    )
                    if metrics:
                        check_numerical_instability(metrics)
                        if "loss" in metrics:
                            episode_losses.append(metrics["loss"])

                    episode_reward += reward
                    state = next_state

                episode_accuracy = float(
                    step_info.get("episode_accuracy", 0.0)
                )
                history["episode_rewards"].append(episode_reward)
                history["episode_accuracies"].append(episode_accuracy)
                history["episode_lengths"].append(
                    int(step_info.get("episode_length", len(X_train)))
                )
                if episode_losses:
                    mean_loss = float(np.mean(episode_losses))
                    history["losses"].append(mean_loss)
                else:
                    history["losses"].append(0.0)

                if writer is not None:
                    writer.add_scalar(
                        "episode/reward", episode_reward, episode
                    )
                    writer.add_scalar(
                        "episode/accuracy", episode_accuracy, episode
                    )
                    writer.add_scalar(
                        "episode/loss",
                        history["losses"][-1],
                        episode,
                    )
                    if algorithm == "DQN" and hasattr(agent, "epsilon"):
                        writer.add_scalar(
                            "train/epsilon", agent.epsilon, episode
                        )

                logger.info(
                    "Episode %d/%d | reward=%.2f | accuracy=%.4f",
                    episode,
                    num_episodes,
                    episode_reward,
                    episode_accuracy,
                )

                checkpoint_callback(
                    agent,
                    algorithm,
                    episode,
                    checkpoint_freq,
                    models_dir,
                )

                if (
                    episode > 500
                    and len(history["episode_rewards"]) >= 100
                ):
                    recent = history["episode_rewards"][-100:]
                    if np.std(recent) < 0.01 and np.mean(recent) < 0:
                        logger.warning(
                            "%s: no improvement after %d episodes.",
                            algorithm,
                            episode,
                        )

    except Exception as exc:
        emergency_path = os.path.join(
            models_dir, f"{algorithm}_emergency.pth"
        )
        handle_training_error(
            agent, current_episode, exc, emergency_path
        )
        raise

    training_time = measure_training_time(start_time, num_episodes)
    log_gpu_utilization()

    convergence = analyze_convergence(history, algorithm)
    test_metrics = evaluate_rl_agent(agent, X_test, y_test)

    if hasattr(agent, "set_metadata"):
        agent.set_metadata(
            final_test_accuracy=test_metrics.get("accuracy"),
            convergence_episode=convergence.get("convergence_episode"),
        )

    model_path = os.path.join(models_dir, f"{algorithm}_final.pth")
    agent.save_model(model_path)

    save_training_history(
        history,
        algorithm,
        models_dir,
        convergence_analysis=convergence,
    )

    return {
        "history": history,
        "test_metrics": test_metrics,
        "model_path": model_path,
        "training_time": training_time,
        "convergence": convergence,
    }


def train_rl_agents(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Train DQN, PPO, and A3C agents and return results per algorithm.
    """
    validate_rl_config(config)

    from config import OUTPUT_DIR

    output_dirs = ensure_rl_output_dirs(OUTPUT_DIR)
    log_path = os.path.join(output_dirs["logs"], "rl_training.log")
    setup_rl_file_logger(log_path)

    logger.info(
        "Starting RL training | seed=%d | episodes=%d",
        config["random_seed"],
        config["num_episodes"],
    )

    results: Dict[str, Any] = {}

    for algorithm in _ALGORITHMS:
        logger.info("Training %s agent...", algorithm)

        writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = os.path.join(
                output_dirs["tensorboard"], algorithm
            )
            writer = SummaryWriter(log_dir=tb_dir)
        except ImportError:
            logger.warning("TensorBoard unavailable; skipping TB logging.")

        try:
            algo_config = dict(config[algorithm])
            if algorithm == "PPO" and len(X_train) < algo_config.get(
                "trajectory_length", 2048
            ):
                algo_config["trajectory_length"] = max(len(X_train), 8)
                config = dict(config)
                config["PPO"] = algo_config

            results[algorithm] = _train_single_agent(
                algorithm,
                X_train,
                y_train,
                X_test,
                y_test,
                config,
                output_dirs,
                writer=writer,
            )
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                "%s OOM on GPU; falling back to CPU.", algorithm
            )
            torch.cuda.empty_cache()
            results[algorithm] = _train_single_agent(
                algorithm,
                X_train,
                y_train,
                X_test,
                y_test,
                config,
                output_dirs,
                writer=writer,
            )
        finally:
            if writer is not None:
                writer.close()

    from rl_evaluation import compare_models
    from rl_visualization import (
        plot_confusion_matrices,
        plot_convergence_analysis,
        plot_model_comparison,
        plot_training_curves,
    )

    supervised_path = os.path.join(
        OUTPUT_DIR, "models", "model_comparison.csv"
    )
    supervised_results = None
    if os.path.isfile(supervised_path):
        import pandas as pd

        supervised_results = pd.read_csv(supervised_path)

    if supervised_results is not None:
        comparison_df = compare_models(supervised_results, results)
        plot_model_comparison(
            comparison_df,
            os.path.join(output_dirs["plots"], "model_comparison.png"),
        )

    all_histories = {
        algo: res["history"] for algo, res in results.items()
    }
    plot_convergence_analysis(
        all_histories,
        os.path.join(
            output_dirs["plots"], "convergence_comparison.png"
        ),
    )

    for algorithm, res in results.items():
        plot_training_curves(
            res["history"],
            algorithm,
            output_dirs["plots"],
        )

    plot_confusion_matrices(results, output_dirs["plots"])

    return results
