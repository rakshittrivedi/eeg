"""EEG preprocessing, artefact handling, epoching, and Welch spectral feature extraction."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import mne
import numpy as np
import pandas as pd
from scipy import signal

from config import (
    BAD_CHANNEL_Z_THRESH,
    BANDS,
    EEG_FEATURES_PATH,
    EPOCH_DURATION,
    H_FREQ,
    L_FREQ,
    NOTCH_FREQ,
    RAW_DATA_DIR,
)
from validation import validate_eeg_features_df, validate_eeg_raw

logger = logging.getLogger(__name__)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Integrate y(x) compatibly across NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def detect_bad_channels(
    raw: mne.io.BaseRaw,
    z_thresh: float = BAD_CHANNEL_Z_THRESH,
) -> List[str]:
    """Identify flat or high-variance outlier EEG channels using robust MAD z-scores."""
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(eeg_picks) < 3:
        return []

    data = raw.get_data(picks=eeg_picks)
    ch_names = [raw.ch_names[idx] for idx in eeg_picks]
    stds = np.std(data, axis=1)

    bads: List[str] = []
    # Flat channels (near-zero variance)
    for name, std_val in zip(ch_names, stds, strict=True):
        if std_val < 1e-12:
            bads.append(name)

    median_std = float(np.median(stds))
    mad = float(np.median(np.abs(stds - median_std)))
    if mad > 1e-12:
        robust_z = 0.6745 * (stds - median_std) / mad
        for name, z_val in zip(ch_names, robust_z, strict=True):
            if abs(z_val) > z_thresh and name not in bads:
                bads.append(name)

    # Never mark all channels bad
    if len(bads) >= len(ch_names) - 1:
        logger.warning("Too many channels flagged (%d/%d); skipping bad-channel drop.", len(bads), len(ch_names))
        return []

    return bads


def preprocess_raw(
    raw: mne.io.BaseRaw,
    l_freq: float = L_FREQ,
    h_freq: float = H_FREQ,
    notch_freq: Optional[float] = NOTCH_FREQ,
    detect_bads: bool = True,
    z_thresh: float = BAD_CHANNEL_Z_THRESH,
) -> mne.io.BaseRaw:
    """Preprocess an MNE Raw EEG recording in-place on a copy.

    Steps:
    1. Validate signal integrity and pick EEG channels exclusively.
    2. Validate filter cutoffs against Nyquist frequency.
    3. Bandpass filter (1-40 Hz default) and conditional notch filter (50 Hz).
    4. Detect flat/noisy channels and exclude or interpolate where montage exists.
    5. Apply average EEG re-referencing across clean EEG channels.
    """
    raw = raw.copy()
    validate_eeg_raw(raw)

    raw.pick("eeg")
    sfreq = float(raw.info["sfreq"])
    nyquist = sfreq / 2.0

    if l_freq <= 0 or l_freq >= h_freq:
        raise ValueError(f"Invalid bandpass range: l_freq={l_freq}, h_freq={h_freq}.")
    if h_freq >= nyquist:
        raise ValueError(
            f"High cutoff h_freq={h_freq} Hz must be below Nyquist ({nyquist:.2f} Hz)."
        )

    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)

    if notch_freq is not None and notch_freq > 0:
        if notch_freq < nyquist:
            raw.notch_filter(freqs=notch_freq, verbose=False)
        else:
            logger.warning(
                "Skipping notch filter at %.1f Hz (>= Nyquist %.1f Hz).",
                notch_freq,
                nyquist,
            )

    if detect_bads:
        bads = detect_bad_channels(raw, z_thresh=z_thresh)
        if bads:
            raw.info["bads"] = bads
            logger.info("Marked bad EEG channels: %s", bads)
            if raw.get_montage() is not None:
                raw.interpolate_bads(reset_bads=True, verbose=False)
            else:
                raw.drop_channels(bads)

    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw


def preprocess(file_path: str) -> mne.io.BaseRaw:
    """Load a `.bdf` EEG recording and apply standardized preprocessing."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"EEG recording not found: {file_path}")
    raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)
    return preprocess_raw(raw)


def extract_epochs(
    raw: mne.io.BaseRaw,
    duration: float = EPOCH_DURATION,
    overlap: float = 0.0,
    reject_ptp: Optional[float] = 250e-6,
) -> np.ndarray:
    """Segment preprocessed EEG into fixed-length epochs `(n_epochs, n_channels, n_times)`.

    Applies optional peak-to-peak amplitude rejection (`reject_ptp`, in Volts)
    with graceful fallback if all epochs exceed threshold (e.g., unit-scaled data).
    """
    validate_eeg_raw(raw, min_duration_sec=duration)
    epochs = mne.make_fixed_length_epochs(
        raw, duration=duration, overlap=overlap, preload=True, verbose=False
    )
    data = epochs.get_data(copy=True)
    if data.size == 0:
        raise ValueError("No epochs could be extracted from recording.")

    if reject_ptp is not None and reject_ptp > 0:
        ptp = np.ptp(data, axis=2).max(axis=1)
        clean_mask = ptp <= reject_ptp
        if np.any(clean_mask):
            dropped = int(np.sum(~clean_mask))
            if dropped:
                logger.info("Rejected %d/%d artefactual epochs (ptp > %.1f uV).", dropped, len(data), reject_ptp * 1e6)
            data = data[clean_mask]
        else:
            logger.warning(
                "All %d epochs exceeded ptp=%.2e; retaining unrejected epochs.",
                len(data),
                reject_ptp,
            )

    return data


def compute_welch_psd(
    data: np.ndarray,
    sf: float,
    window_sec: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Welch Power Spectral Density using a Hann window."""
    if data.ndim != 1 or len(data) == 0:
        raise ValueError("Input signal for PSD must be a non-empty 1-D array.")
    if sf <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {sf}.")

    nperseg = min(len(data), max(16, int(round(window_sec * sf))))
    noverlap = nperseg // 2
    freqs, psd = signal.welch(
        data,
        fs=sf,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    return freqs, psd


def bandpower(data: np.ndarray, sf: float, band: Tuple[float, float]) -> float:
    """Compute absolute Welch band power integrated across `[low, high]` Hz."""
    low, high = band
    if low < 0 or low >= high:
        raise ValueError(f"Invalid frequency band {band}.")
    freqs, psd = compute_welch_psd(np.asarray(data, dtype=float), sf)
    idx = (freqs >= low) & (freqs <= high)
    if np.sum(idx) < 2:
        return float(np.mean(psd[idx])) if np.any(idx) else 0.0
    return max(0.0, _trapezoid(psd[idx], freqs[idx]))


def relative_bandpower(
    data: np.ndarray,
    sf: float,
    band: Tuple[float, float],
    total_band: Tuple[float, float] = (1.0, 40.0),
) -> float:
    """Compute relative band power normalized by total power in `total_band`."""
    total = bandpower(data, sf, total_band)
    if total <= 1e-18:
        return 0.0
    return float(bandpower(data, sf, band) / total)


def spectral_entropy(
    data: np.ndarray,
    sf: float,
    band: Tuple[float, float] = (1.0, 40.0),
) -> float:
    """Compute normalized Shannon spectral entropy in `[0, 1]` over `band`."""
    freqs, psd = compute_welch_psd(np.asarray(data, dtype=float), sf)
    idx = (freqs >= band[0]) & (freqs <= band[1])
    psd_band = np.maximum(psd[idx], 0.0)
    total = float(np.sum(psd_band))
    if total <= 1e-18 or len(psd_band) <= 1:
        return 0.0
    probs = psd_band / total
    probs = probs[probs > 0]
    entropy = -float(np.sum(probs * np.log2(probs)))
    return float(entropy / np.log2(len(psd_band)))


def extract_features(raw: mne.io.BaseRaw) -> np.ndarray:
    """Extract canonical 12 spectral-domain EEG features from preprocessed EEG."""
    validate_eeg_raw(raw, min_duration_sec=0.1)
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    data = raw.get_data(picks=eeg_picks)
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

    delta_mean = float(np.mean(channel_features[:, 0]))
    theta_mean = float(np.mean(channel_features[:, 1]))
    alpha_mean = float(np.mean(channel_features[:, 2]))
    beta_mean = float(np.mean(channel_features[:, 3]))

    eps = 1e-8
    features = np.array(
        [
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
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(features)):
        raise ValueError("Extracted EEG features contain NaN or Inf.")
    return features


def extract_extended_features(raw: mne.io.BaseRaw) -> Dict[str, float]:
    """Extract relative band powers and spectral entropy alongside canonical features."""
    base = extract_features(raw)
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    data = raw.get_data(picks=eeg_picks)
    sf = float(raw.info["sfreq"])

    rel = {
        f"rel_{name}": float(np.mean([relative_bandpower(ch, sf, bounds) for ch in data]))
        for name, bounds in BANDS.items()
    }
    ent = float(np.mean([spectral_entropy(ch, sf) for ch in data]))

    names = [
        "delta", "theta", "alpha", "beta",
        "delta_theta_ratio", "alpha_theta_ratio", "beta_alpha_ratio",
        "mean", "std", "variance", "max", "min",
    ]
    out = dict(zip(names, base.tolist(), strict=True))
    out.update(rel)
    out["spectral_entropy"] = ent
    return out


def infer_label_from_filename(filename: str) -> int:
    """Infer binary PD (1) vs HC (0) label from BIDS/recording filename."""
    lower = filename.lower()
    if "sub-pd" in lower or "_pd" in lower or lower.startswith("pd"):
        return 1
    if "sub-hc" in lower or "_hc" in lower or "sub-ctl" in lower or lower.startswith("hc"):
        return 0
    raise ValueError(
        f"Cannot unambiguously infer PD/HC label from filename '{filename}'."
    )


def build_dataset(
    raw_dir: str = RAW_DATA_DIR,
    output_path: str = EEG_FEATURES_PATH,
) -> pd.DataFrame:
    """Walk `raw_dir` for `.bdf` recordings, preprocess, extract features, and validate."""
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Raw EEG directory not found: {raw_dir}")

    rows = []
    for root, _dirs, files in os.walk(raw_dir):
        for file in sorted(files):
            if not file.lower().endswith(".bdf"):
                continue

            file_path = os.path.join(root, file)
            logger.info("Processing %s", file)

            try:
                raw = preprocess(file_path)
                features = extract_features(raw)
                label = infer_label_from_filename(file)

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
    if not df.empty:
        validate_eeg_features_df(df)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved %d EEG feature rows to %s", len(df), output_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_dataset()
