"""Data integrity, signal sanity, and label consistency validation utilities."""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional

import mne
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_EEG_FEATURE_COLS = (
    "delta",
    "theta",
    "alpha",
    "beta",
    "delta_theta_ratio",
    "alpha_theta_ratio",
    "beta_alpha_ratio",
    "mean",
    "std",
    "variance",
    "max",
    "min",
    "label",
)


def validate_eeg_raw(raw: mne.io.BaseRaw, min_duration_sec: float = 0.5) -> None:
    """Validate an MNE Raw object before preprocessing or feature extraction."""
    if raw is None:
        raise ValueError("Raw EEG object is None.")

    sfreq = float(raw.info.get("sfreq", 0.0))
    if not np.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError(f"Invalid sampling frequency: {sfreq}")

    if raw.n_times <= 0:
        raise ValueError("EEG recording contains zero time samples.")

    duration = raw.n_times / sfreq
    if duration < min_duration_sec:
        raise ValueError(
            f"Recording duration {duration:.3f}s is shorter than minimum {min_duration_sec:.3f}s."
        )

    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(eeg_picks) == 0:
        raise ValueError("No EEG channels found in recording.")

    data = raw.get_data(picks=eeg_picks)
    if not np.all(np.isfinite(data)):
        raise ValueError("EEG signal contains NaN or Inf values.")


def validate_eeg_features_df(
    df: pd.DataFrame,
    required_cols: Iterable[str] = REQUIRED_EEG_FEATURE_COLS,
) -> None:
    """Validate extracted EEG feature table for completeness, finiteness, and bounds."""
    if df.empty:
        raise ValueError("EEG features DataFrame is empty.")

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"EEG features DataFrame missing required columns: {missing}")

    numeric_cols = [c for c in required_cols if c != "label"]
    numeric_vals = df[numeric_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric_vals)):
        raise ValueError("EEG features contain NaN or Inf values.")

    for band in ("delta", "theta", "alpha", "beta"):
        if (df[band] < 0).any():
            raise ValueError(f"Band power '{band}' contains negative values.")

    invalid_labels = set(df["label"].dropna().unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"EEG features contain non-binary labels: {invalid_labels}")


def validate_metadata_df(df: pd.DataFrame) -> None:
    """Validate participant metadata schema, IDs, labels, and physiological bounds."""
    if df.empty:
        raise ValueError("Metadata DataFrame is empty.")

    for col in ("participant_id", "label"):
        if col not in df.columns:
            raise ValueError(f"Metadata missing required column '{col}'.")

    if df["participant_id"].duplicated().any():
        dupes = df.loc[df["participant_id"].duplicated(), "participant_id"].tolist()
        raise ValueError(f"Duplicate participant_id entries found: {dupes}")

    invalid_labels = set(df["label"].dropna().unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Metadata contains non-binary labels: {invalid_labels}")

    if "age" in df.columns:
        ages = df["age"].dropna()
        if ((ages < 0) | (ages > 120)).any():
            raise ValueError("Metadata contains out-of-range age values (<0 or >120).")

    if "MMSE" in df.columns:
        mmse = df["MMSE"].dropna()
        if ((mmse < 0) | (mmse > 30)).any():
            raise ValueError("Metadata contains out-of-range MMSE scores (<0 or >30).")


def validate_merged_dataset(
    merged: pd.DataFrame,
    check_label_agreement: bool = True,
    expected_features: Optional[List[str]] = None,
) -> None:
    """Validate merged participant + EEG feature dataset and label consistency."""
    if merged.empty:
        raise ValueError("Merged dataset is empty.")

    if check_label_agreement and "label_x" in merged.columns and "label_y" in merged.columns:
        mismatches = merged[merged["label_x"] != merged["label_y"]]
        if not mismatches.empty:
            bad_ids = mismatches.get("participant_id", mismatches.index).tolist()
            raise ValueError(
                f"Label mismatch between metadata and EEG filenames for participants: {bad_ids}"
            )

    label_col = "label" if "label" in merged.columns else (
        "label_x" if "label_x" in merged.columns else None
    )
    if label_col is None:
        raise ValueError("Merged dataset contains no label column.")

    if merged[label_col].isna().any():
        raise ValueError("Merged dataset contains missing labels.")

    invalid_labels = set(merged[label_col].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Merged dataset contains non-binary labels: {invalid_labels}")

    if "participant_id" in merged.columns and merged["participant_id"].duplicated().any():
        logger.warning(
            "Merged dataset has multiple recordings per participant_id; "
            "use GroupKFold / subject-level splitting to prevent subject leakage."
        )

    if expected_features:
        present = [c for c in expected_features if c in merged.columns]
        if not present:
            raise ValueError("None of the expected feature columns are present in merged dataset.")
