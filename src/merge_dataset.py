"""Merge participant metadata and extracted EEG features with label consistency checks."""

from __future__ import annotations

import logging
import os

import pandas as pd

from config import EEG_FEATURES_PATH, FINAL_DATASET_PATH, METADATA_PATH
from validation import validate_merged_dataset

logger = logging.getLogger(__name__)


def merge_datasets(
    metadata_path: str = METADATA_PATH,
    eeg_features_path: str = EEG_FEATURES_PATH,
    output_path: str = FINAL_DATASET_PATH,
) -> pd.DataFrame:
    """Inner-join participant metadata and EEG spectral features, verifying label agreement."""
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    if not os.path.isfile(eeg_features_path):
        raise FileNotFoundError(f"EEG features CSV not found: {eeg_features_path}")

    metadata = pd.read_csv(metadata_path)
    eeg = pd.read_csv(eeg_features_path)

    if "file" not in eeg.columns:
        raise ValueError("EEG features CSV missing 'file' column.")

    eeg = eeg.copy()
    eeg["participant_id"] = eeg["file"].astype(str).str.split("_").str[0]

    merged = pd.merge(metadata, eeg, on="participant_id", how="inner")
    validate_merged_dataset(merged, check_label_agreement=True)

    if "label_x" in merged.columns:
        merged["label"] = merged["label_x"]
        merged = merged.drop(columns=[c for c in ("label_x", "label_y") if c in merged.columns])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    merged.to_csv(output_path, index=False)
    logger.info("Merged dataset saved to %s (shape=%s)", output_path, merged.shape)
    return merged


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    merge_datasets()
