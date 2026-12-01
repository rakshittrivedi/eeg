"""
RL-specific visualization functions.

Requirements: 9.6, 10.6
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from rl_utils import moving_average

logger = logging.getLogger(__name__)

_DPI = 300
_RL_COLOR = "#FF6B6B"
_SUPERVISED_COLOR = "#4ECDC4"


def plot_training_curves(
    history: Dict[str, List],
    algorithm: str,
    save_dir: str,
) -> str:
    """Create 3-panel training curves figure."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(
        save_dir, f"{algorithm}_training_curves.png"
    )

    rewards = history.get("episode_rewards", [])
    accuracies = history.get("episode_accuracies", [])
    losses = history.get("losses", [])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    if rewards:
        axes[0].plot(rewards, alpha=0.3, label="Raw")
        ma = moving_average(rewards, window=min(50, len(rewards)))
        axes[0].plot(
            range(len(ma)),
            ma,
            label=f"MA({min(50, len(rewards))})",
        )
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Cumulative Reward")
    axes[0].set_title(f"{algorithm} - Episode Rewards")
    axes[0].legend()

    if accuracies:
        axes[1].plot(accuracies)
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{algorithm} - Episode Accuracy")

    if losses:
        axes[2].plot(losses)
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Loss")
    axes[2].set_title(f"{algorithm} - Training Loss")

    plt.tight_layout()
    fig.savefig(save_path, dpi=_DPI)
    plt.close(fig)

    logger.info("Training curves saved to %s", save_path)
    return save_path


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: str,
) -> str:
    """Bar chart comparing test accuracy across all models."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    colors = [
        _RL_COLOR if mt == "RL" else _SUPERVISED_COLOR
        for mt in comparison_df["Model_Type"]
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(comparison_df["Model"], comparison_df["Accuracy"], color=colors)
    mean_acc = comparison_df["Accuracy"].mean()
    ax.axhline(
        y=mean_acc,
        color="gray",
        linestyle="--",
        label=f"Mean: {mean_acc:.3f}",
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("RL vs Supervised Learning - Test Accuracy Comparison")
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=_DPI)
    plt.close(fig)

    logger.info("Model comparison plot saved to %s", save_path)
    return save_path


def plot_convergence_analysis(
    all_histories: Dict[str, Dict[str, List]],
    save_path: str,
) -> str:
    """Plot moving-average rewards for all RL algorithms."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    for algorithm, history in all_histories.items():
        rewards = history.get("episode_rewards", [])
        if rewards:
            ma = moving_average(rewards, window=min(50, len(rewards)))
            ax.plot(ma, label=algorithm)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Average Reward (MA-50)")
    ax.set_title("RL Algorithm Convergence Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=_DPI)
    plt.close(fig)

    logger.info("Convergence plot saved to %s", save_path)
    return save_path


def plot_confusion_matrices(
    rl_results: Dict[str, Any],
    save_dir: str,
) -> List[str]:
    """Generate confusion matrix heatmap for each RL agent."""
    os.makedirs(save_dir, exist_ok=True)
    paths: List[str] = []

    for algorithm, res in rl_results.items():
        cm = res.get("test_metrics", {}).get("confusion_matrix")
        if cm is None:
            continue

        save_path = os.path.join(
            save_dir, f"{algorithm}_confusion_matrix.png"
        )
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            np.array(cm),
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["HC", "PD"],
            yticklabels=["HC", "PD"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{algorithm} Confusion Matrix")
        plt.tight_layout()
        fig.savefig(save_path, dpi=_DPI)
        plt.close(fig)
        paths.append(save_path)
        logger.info("Confusion matrix saved to %s", save_path)

    return paths
