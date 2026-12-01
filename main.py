"""Parkinson's Disease EEG + RL Research Pipeline — Main Runner."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import List, Tuple

from src import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_script(script_path: str, description: str) -> bool:
    """Execute a pipeline stage script as a subprocess."""
    logger.info("Running: %s (%s)", description, script_path)
    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        if result.stdout:
            print(result.stdout)
        logger.info("[SUCCESS] %s", description)
        return True

    logger.error("[FAILED] %s", description)
    if result.stderr:
        logger.error("Error details:\n%s", result.stderr)
    return False


def create_dirs() -> None:
    """Ensure required processed data and output directories exist."""
    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)


def get_pipeline() -> List[Tuple[str, str]]:
    """Build ordered list of pipeline stages."""
    stages: List[Tuple[str, str]] = [
        ("src/dataset_builder.py", "Metadata Builder"),
        ("src/feature_builder.py", "EEG Feature Builder"),
        ("src/merge_dataset.py", "Merged Dataset Builder"),
        ("src/eda.py", "EDA"),
        ("src/visualization.py", "Advanced Visualization"),
        ("src/train.py", "Training"),
        ("src/evaluate.py", "Evaluation"),
    ]
    if config.RL_CONFIG.get("RL_ENABLED", False):
        stages.append(("src/rl_train.py", "RL Agent Training"))
    return stages


if __name__ == "__main__":
    logger.info("Parkinson EEG Research Pipeline starting (Python: %s)", sys.executable)
    create_dirs()

    for script, description in get_pipeline():
        if not run_script(script, description):
            logger.error("Pipeline stopped due to error in %s.", description)
            sys.exit(1)

    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("Plots: %s | Models: %s", config.PLOTS_DIR, config.MODELS_DIR)
