"""Reproducible synthetic multichannel EEG cohort generator for benchmark smoke runs.

Explicitly intended for pipeline verification and controlled model comparisons
when raw clinical `.bdf` recordings are unavailable locally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import mne
import numpy as np
import pandas as pd

from feature_builder import extract_features


@dataclass
class SyntheticEEGDataset:
    """Container holding epoch tensors, subject IDs, labels, and tabular features."""

    epochs: np.ndarray        # (n_epochs, n_channels, n_times)
    labels: np.ndarray        # (n_epochs,)
    subject_ids: np.ndarray   # (n_epochs,)
    features_df: pd.DataFrame # Subject-epoch spectral feature table
    sfreq: float
    channel_names: List[str]


def generate_synthetic_eeg_cohort(
    n_subjects: int = 24,
    epochs_per_subject: int = 6,
    n_channels: int = 16,
    epoch_sec: float = 2.0,
    sfreq: float = 128.0,
    seed: int = 42,
) -> SyntheticEEGDataset:
    """Generate synthetic resting-state EEG epochs with PD-like spectral slowing.

    HC subjects exhibit stronger alpha (10 Hz) and beta (20 Hz) rhythms;
    PD subjects exhibit elevated theta (5.5 Hz) and delta (2.5 Hz) slowing
    plus subject-level random amplitude variation and 1/f-like pink noise.
    """
    rng = np.random.default_rng(seed)
    n_times = int(round(epoch_sec * sfreq))
    t = np.arange(n_times) / sfreq
    ch_names = [f"EEG{i + 1:02d}" for i in range(n_channels)]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=["eeg"] * n_channels)

    epoch_list = []
    label_list = []
    subj_list = []
    feat_rows = []

    for s_idx in range(n_subjects):
        label = 1 if s_idx >= n_subjects // 2 else 0
        subj_id = f"sub-{'pd' if label == 1 else 'hc'}{s_idx:02d}"
        subj_scale = rng.uniform(0.75, 1.35)
        # Subject-level baseline spectral offset creates realistic inter-subject overlap
        subj_slow_offset = rng.normal(0.0, 4.5e-6)
        subj_alpha_offset = rng.normal(0.0, 4.5e-6)

        for e_idx in range(epochs_per_subject):
            ep_data = np.zeros((n_channels, n_times), dtype=np.float32)
            for ch in range(n_channels):
                phase = rng.uniform(0, 2 * np.pi)
                spatial_gain = 1.0 + 0.15 * np.sin(ch * 0.5)
                if label == 1:
                    # PD-like slowing: moderately elevated delta/theta, attenuated alpha/beta
                    sig = (
                        max(2e-6, 13e-6 + subj_slow_offset) * np.sin(2 * np.pi * 2.5 * t + phase)
                        + max(2e-6, 15e-6 + subj_slow_offset) * np.sin(2 * np.pi * 5.5 * t + phase * 0.7)
                        + max(2e-6, 12e-6 + subj_alpha_offset) * np.sin(2 * np.pi * 10.0 * t + phase * 0.3)
                        + 7e-6 * np.sin(2 * np.pi * 20.0 * t)
                    )
                else:
                    # HC-like resting alpha/beta dominance with inter-subject overlap
                    sig = (
                        max(2e-6, 10e-6 + subj_slow_offset) * np.sin(2 * np.pi * 2.5 * t + phase)
                        + max(2e-6, 11e-6 + subj_slow_offset) * np.sin(2 * np.pi * 5.5 * t + phase * 0.7)
                        + max(2e-6, 16e-6 + subj_alpha_offset) * np.sin(2 * np.pi * 10.0 * t + phase * 0.3)
                        + 10e-6 * np.sin(2 * np.pi * 20.0 * t)
                    )
                noise = rng.normal(0, 14e-6, size=n_times)
                ep_data[ch] = (subj_scale * spatial_gain * sig + noise).astype(np.float32)

            raw_ep = mne.io.RawArray(ep_data, info, verbose=False)
            feats = extract_features(raw_ep)
            feat_rows.append(
                {
                    "participant_id": subj_id,
                    "epoch_id": e_idx,
                    "delta": feats[0],
                    "theta": feats[1],
                    "alpha": feats[2],
                    "beta": feats[3],
                    "delta_theta_ratio": feats[4],
                    "alpha_theta_ratio": feats[5],
                    "beta_alpha_ratio": feats[6],
                    "mean": feats[7],
                    "std": feats[8],
                    "variance": feats[9],
                    "max": feats[10],
                    "min": feats[11],
                    "label": label,
                }
            )
            epoch_list.append(ep_data)
            label_list.append(label)
            subj_list.append(subj_id)

    return SyntheticEEGDataset(
        epochs=np.stack(epoch_list, axis=0),
        labels=np.array(label_list, dtype=np.int64),
        subject_ids=np.array(subj_list),
        features_df=pd.DataFrame(feat_rows),
        sfreq=sfreq,
        channel_names=ch_names,
    )


def subject_grouped_split(
    dataset: SyntheticEEGDataset,
    test_size: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return train/test indices grouped by `subject_id` to prevent subject leakage."""
    from sklearn.model_selection import GroupShuffleSplit

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(
        splitter.split(dataset.epochs, dataset.labels, groups=dataset.subject_ids)
    )
    return train_idx, test_idx
