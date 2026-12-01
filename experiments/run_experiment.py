"""CLI runner for YAML config-driven EEG + RL experiments."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiment_manager import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a config-driven EEG + RL experiment.")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(ROOT_DIR, "configs", "default_experiment.yaml"),
        help="Path to YAML experiment config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for experiment output directory.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional deterministic run identifier.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    summary = run_experiment(args.config, output_root=args.output_dir, run_id=args.run_id)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
