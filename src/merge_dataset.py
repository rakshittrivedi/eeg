"""Merge participant metadata and extracted EEG features by participant ID."""

from __future__ import annotations

import logging
import os

import pandas as pd

from config import EEG_FEATURES_PATH, FINAL_DATASET_PATH, METADATA_PATH

logger = logging.getLogger(__name__)


def merge_datasets(
    metadata_path: str = METADATA_PATH,
    eeg_features_path: str = EEG_FEATURES_PATH,
    output_path: str = FINAL_DATASET_PATH,
) -> pd.DataFrame:
    """Inner-join participant metadata and EEG spectral features."""
    metadata = pd.read_csv(metadata_path)
    eeg = pd.read_csv(eeg_features_path)

    eeg["participant_id"] = eeg["file"].str.split("_").str[0]

    merged = pd.merge(metadata, eeg, on="participant_id", how="inner")
    if "label_x" in merged.columns and "label" not in merged.columns:
        merged["label"] = merged["label_x"]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    merged.to_csv(output_path, index=False)
    logger.info("Merged dataset saved to %s (shape=%s)", output_path, merged.shape)
    return merged


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    merge_datasets()
