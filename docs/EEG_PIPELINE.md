# EEG Signal Processing & Dataset Pipeline

**Module Scope:** `src/feature_builder.py`, `src/dataset_builder.py`, `src/merge_dataset.py`, `src/validation.py`, `src/train.py`, `src/evaluate.py`.

---

## 1. Overview

The EEG pipeline converts raw resting-state BioSemi `.bdf` recordings and clinical participant tables (`participants.tsv`) into validated tabular spectral features (`data/processed/final_dataset.csv`) as well as fixed-length multichannel EEG epochs `(n_epochs, n_channels, n_times)` for deep neural baselines.

```text
data/raw/*.bdf ──▶ validate_eeg_raw ──▶ EEG channel selection ──▶ Bandpass (1-40 Hz)
                                                                       │
                                                                       ▼
data/raw/participants.tsv                         Notch (50 Hz if < Nyquist)
        │                                                              │
        ▼                                                              ▼
dataset_builder.py                                Bad-channel detection (MAD z > 4.0)
(no pre-split imputation,                                              │
 no synthetic season proxy)                                            ▼
        │                                         Average EEG Reference + Welch PSD
        │                                                              │
        └──────────────────▶ merge_dataset.py ◀────────────────────────┘
                         (strict label agreement check)
                                     │
                                     ▼
                    Split-Safe sklearn Pipelines (Imputer + StandardScaler)
```

---

## 2. Signal Preprocessing Evaluation & Hardening

### 2.1 Channel Filtering & Referencing
- **Prior issue:** `preprocess()` previously passed all raw channels (including EOG, ECG, or BioSemi `Status` channels) directly into `set_eeg_reference("average")` and feature extraction.
- **Current design:** `preprocess_raw()` runs `raw.pick("eeg")` after validating that at least one EEG channel exists, ensuring non-EEG auxiliary channels cannot contaminate average re-referencing or spectral power averages.

### 2.2 Signal Filtering & Nyquist Safety
- **Bandpass filter:** Zero-phase FIR bandpass `[1.0, 40.0]` Hz (`l_freq=1.0`, `h_freq=40.0`) removes slow baseline drift (< 1 Hz) and high-frequency electromyographic/line harmonics (> 40 Hz).
- **Nyquist validation:** `preprocess_raw()` verifies `0 < l_freq < h_freq < sfreq / 2.0`.
- **Conditional Notch filter:** 50 Hz line-noise notch filtering is applied only when `notch_freq < sfreq / 2.0`; recordings sampled at lower rates log a warning and skip the notch stage instead of raising an MNE Nyquist error.

### 2.3 Artefact & Bad-Channel Handling
- **Channel-level outlier detection (`detect_bad_channels`):** Computes per-channel standard deviation across EEG channels and flags flat channels ($\sigma < 10^{-12}$) or extreme-variance channels ($|z_{\text{MAD}}| > 4.0$). When a montage is attached, bad channels are interpolated via spherical splines (`raw.interpolate_bads`); otherwise they are dropped before computing the average reference so noisy electrodes do not smear across healthy channels.
- **Epoch-level amplitude rejection (`extract_epochs`):** Segments continuous recordings into fixed 2-second windows (`EPOCH_DURATION = 2.0`) and rejects windows exceeding a `250 µV` peak-to-peak threshold, falling back safely with a warning if unit-scaled or synthetic signals exceed the threshold across all epochs.

---

## 3. Spectral Feature Extraction

### 3.1 Welch PSD vs. Unwindowed FFT
- **Prior issue:** The original `bandpower()` used unwindowed `np.fft.rfft(data)**2` without length normalization, causing spectral leakage and making band power grow linearly with recording duration.
- **Current design:** `compute_welch_psd()` uses Welch's averaged periodogram (`scipy.signal.welch`) with a 2-second Hann window (`nperseg = min(len(data), 2 * sfreq)`), 50% overlap, and constant detrending, integrated over frequency using the trapezoidal rule. This yields duration-invariant power estimates across the canonical bands:
  - **Delta:** `1–4 Hz`
  - **Theta:** `4–8 Hz`
  - **Alpha:** `8–12 Hz`
  - **Beta:** `12–30 Hz`

### 3.2 Feature Schema
- **Canonical 12 EEG features (`extract_features`):** 4 mean band powers (`delta`, `theta`, `alpha`, `beta`), 3 neurophysiologically motivated band ratios (`delta/theta`, `alpha/theta`, `beta/alpha` with $\epsilon = 10^{-8}$ stability guard), and 5 summary statistics (`mean`, `std`, `variance`, `max`, `min` across channel-band values).
- **Extended spectral descriptors (`extract_extended_features`):** Relative band powers (`rel_delta`..`rel_beta` normalized to `[1, 40]` Hz total power) and normalized Shannon `spectral_entropy` in `[0, 1]`.

> **Methodological Note:** The 5 cross-band statistical features (`mean`, `std`, `variance`, `max`, `min`) aggregate values across heterogeneous frequency bands as inherited from the baseline schema. For downstream clinical interpretation, relative band powers and per-band features are recommended.

---

## 4. Normalization, Imputation & Label Consistency

### 4.1 Zero Data-Leakage Normalization
- **Prior issue:** `dataset_builder.py` imputed medians across all rows, and `train.py` / `evaluate.py` fit `StandardScaler` on the full dataset prior to `train_test_split` and Monte Carlo CV.
- **Current design:**
  - `build_metadata(..., impute=False)` preserves missing clinical values (`NaN`) in `metadata.csv`.
  - `train.py` and `evaluate.py` construct `sklearn.pipeline.Pipeline([SimpleImputer(strategy="median"), StandardScaler(), clf])` so imputation medians and feature scaling statistics are fit **strictly inside each training fold**.
  - `monte_carlo()` uses seeded `StratifiedShuffleSplit` to ensure reproducible class-balanced splits.

### 4.2 Removal of Spurious `season` Proxy
- The original `dataset_builder.py` generated `season = df.index % 4` ("season cohort proxy") solely from row order. Because index modulo 4 has no acquisition-date or clinical basis and leaks row-order artifacts, `include_season_proxy` now defaults to `False`, and `season` has been removed from `config.FEATURES` (leaving 7 clinical + 12 EEG = 19 features).

### 4.3 Label Consistency & Data Integrity Checks (`src/validation.py`)
- `validate_eeg_raw`: enforces positive sampling rate, minimum duration, presence of EEG channels, and absence of NaN/Inf samples.
- `validate_metadata_df`: verifies unique `participant_id`, binary `{0, 1}` labels, `0 <= age <= 120`, and `0 <= MMSE <= 30`.
- `validate_eeg_features_df`: verifies complete spectral columns, finite values, non-negative band powers, and binary `{0, 1}` labels.
- `validate_merged_dataset`: verifies strict agreement between metadata labels (`label_x`) and filename-derived EEG labels (`label_y`), failing loudly on any discrepancy, and warns if multiple recordings share a `participant_id` (requiring subject-grouped CV).
