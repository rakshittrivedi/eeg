"""
Performance benchmarking utilities for RL training.

Requirements: 18.1–18.6
"""

from __future__ import annotations

import logging
import time
from typing import Dict

import torch

logger = logging.getLogger(__name__)


def measure_training_time(
    start_time: float,
    num_episodes: int,
) -> float:
    """
    Measure wall-clock training time and log per-episode average.

    Returns total elapsed seconds.
    """
    elapsed = time.time() - start_time
    avg_per_episode = elapsed / max(num_episodes, 1)

    logger.info(
        "Training completed in %.2f s (avg %.3f s/episode)",
        elapsed,
        avg_per_episode,
    )

    return elapsed


def log_gpu_utilization() -> Dict[str, float]:
    """Log GPU memory usage if CUDA is available."""
    info: Dict[str, float] = {"gpu_available": 0.0}

    if not torch.cuda.is_available():
        logger.info("GPU not available; training on CPU.")
        return info

    info["gpu_available"] = 1.0
    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.memory_reserved() / (1024 ** 2)
    info["memory_allocated_mb"] = allocated
    info["memory_reserved_mb"] = reserved

    logger.info(
        "GPU memory: allocated=%.1f MB, reserved=%.1f MB",
        allocated,
        reserved,
    )

    try:
        util = torch.cuda.utilization()
        info["utilization_pct"] = float(util)
        logger.info("GPU utilization: %d%%", util)
    except Exception:
        logger.debug("GPU utilization metric unavailable on this platform.")

    return info


def format_training_time_comparison(
    rl_time: float,
    supervised_time: float,
) -> str:
    """Format RL vs supervised training time comparison."""
    ratio = rl_time / supervised_time if supervised_time > 0 else float("inf")
    return (
        f"RL training: {rl_time:.1f}s | "
        f"Supervised: {supervised_time:.1f}s | "
        f"Ratio: {ratio:.1f}x"
    )
