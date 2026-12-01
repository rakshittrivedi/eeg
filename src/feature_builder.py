"""EEG preprocessing and spectral feature extraction from raw `.bdf` files."""

from __future__ import annotations

import logging
import os

import mne
import numpy as np
import pandas as pd

from config import BANDS, EEG_FEATURES_PATH, RAW_DATA_DIR

logger = logging.getLogger(__name__)


def preprocess(file_path: str) -> mne.io.BaseRaw:
    """Load a `.bdf` EEG recording and apply bandpass, notch, and average reference."""
    raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)
    raw.filter(l_freq=1, h_freq=40, verbose=False)
    raw.notch_filter(freqs=50, verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    return raw


def bandpower(data: np.ndarray, sf: float, band: tuple[float, float]) -> float:
    """Compute mean FFT power within a frequency band."""
    low, high = band
    freqs = np.fft.rfftfreq(len(data), d=1.0 / sf)
    psd = np.abs(np.fft.rfft(data)) ** 2
    idx = (freqs >= low) & (freqs <= high)
    return float(np.mean(psd[idx])) if np.any(idx) else 0.0


def extract_features(raw: mne.io.BaseRaw) -> np.ndarray:
    """Extract 12 spectral-domain EEG features from a preprocessed Raw object."""
    data = raw.get_data()
    sf = float(raw.info["sfreq"])

    channel_features = np.array(
        [
            [
                bandpower(channel, sf, BANDS["delta"]),
                bandpower(channel, sf, BANDS["theta"]),
                bandpower(channel, sf, BANDS["alpha"]),
                bandpower(channel, sf, BANDS["beta"]),
            ]
            for channel in data
        ],
        dtype=float,
    )

    delta = channel_features[:, 0]
    theta = channel_features[:, 1]
    alpha = channel_features[:, 2]
    beta = channel_features[:, 3]

    eps = 1e-8
    delta_mean = float(np.mean(delta))
    theta_mean = float(np.mean(theta))
    alpha_mean = float(np.mean(alpha))
    beta_mean = float(np.mean(beta))

    features = [
        delta_mean,
        theta_mean,
        alpha_mean,
        beta_mean,
        delta_mean / (theta_mean + eps),
        alpha_mean / (theta_mean + eps),
        beta_mean / (alpha_mean + eps),
        float(np.mean(channel_features)),
        float(np.std(channel_features)),
        float(np.var(channel_features)),
        float(np.max(channel_features)),
        float(np.min(channel_features)),
    ]
    return np.array(features, dtype=float)


def build_dataset(
    raw_dir: str = RAW_DATA_DIR,
    output_path: str = EEG_FEATURES_PATH,
) -> pd.DataFrame:
    """Walk `raw_dir` for `.bdf` recordings and export extracted features to CSV."""
    rows = []

    for root, _dirs, files in os.walk(raw_dir):
        for file in sorted(files):
            if not file.endswith(".bdf"):
                continue

            file_path = os.path.join(root, file)
            logger.info("Processing %s", file)

            try:
                raw = preprocess(file_path)
                features = extract_features(raw)
                label = 1 if "sub-pd" in file.lower() else 0

                rows.append(
                    {
                        "file": file,
                        "delta": features[0],
                        "theta": features[1],
                        "alpha": features[2],
                        "beta": features[3],
                        "delta_theta_ratio": features[4],
                        "alpha_theta_ratio": features[5],
                        "beta_alpha_ratio": features[6],
                        "mean": features[7],
                        "std": features[8],
                        "variance": features[9],
                        "max": features[10],
                        "min": features[11],
                        "label": label,
                    }
                )
            except Exception as exc:
                logger.warning("Failed processing %s: %s", file, exc)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved %d EEG feature rows to %s", len(df), output_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_dataset()
