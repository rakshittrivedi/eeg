"""Tests for EEG preprocessing, Welch spectral extraction, validation, and data integrity."""

from __future__ import annotations

import os
import sys

import mne
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dataset_builder import build_metadata, parse_participant_label
from evaluate import monte_carlo
from feature_builder import (
    bandpower,
    extract_epochs,
    extract_extended_features,
    extract_features,
    infer_label_from_filename,
    preprocess_raw,
    relative_bandpower,
    spectral_entropy,
)
from merge_dataset import merge_datasets
from train import build_supervised_models, train_models
from validation import (
    validate_eeg_features_df,
    validate_eeg_raw,
    validate_merged_dataset,
    validate_metadata_df,
)


def _make_raw(
    sfreq: float = 256.0,
    duration_sec: float = 4.0,
    n_eeg: int = 4,
    include_eog: bool = False,
    freq_hz: float = 10.0,
    seed: int = 42,
) -> mne.io.RawArray:
    """Create an in-memory MNE RawArray with known sinusoidal oscillation + noise."""
    rng = np.random.default_rng(seed)
    n_times = int(sfreq * duration_sec)
    t = np.arange(n_times) / sfreq

    signals = []
    for ch in range(n_eeg):
        phase = ch * 0.4
        sig = 20e-6 * np.sin(2 * np.pi * freq_hz * t + phase) + rng.normal(0, 2e-6, size=n_times)
        signals.append(sig)

    ch_names = [f"EEG{i + 1}" for i in range(n_eeg)]
    ch_types = ["eeg"] * n_eeg

    if include_eog:
        signals.append(rng.normal(0, 100e-6, size=n_times))
        ch_names.append("EOG1")
        ch_types.append("eog")

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    return mne.io.RawArray(np.array(signals), info, verbose=False)


class TestEEGPreprocessing:
    """Signal filtering, channel picking, artefact handling, and validation."""

    def test_preprocess_drops_non_eeg_and_applies_avg_ref(self):
        raw = _make_raw(include_eog=True)
        processed = preprocess_raw(raw)
        assert "EOG1" not in processed.ch_names
        assert len(processed.ch_names) == 4
        # Average reference implies channel mean across channels is ~0 at each timepoint
        mean_across_chs = processed.get_data().mean(axis=0)
        np.testing.assert_allclose(mean_across_chs, 0.0, atol=1e-12)

    def test_preprocess_skips_notch_above_nyquist(self):
        raw = _make_raw(sfreq=90.0, duration_sec=4.0)
        processed = preprocess_raw(raw, h_freq=40.0, notch_freq=50.0)
        assert processed.info["sfreq"] == 90.0

    def test_preprocess_rejects_bad_cutoffs_and_missing_eeg(self):
        raw = _make_raw(sfreq=256.0)
        with pytest.raises(ValueError, match="Nyquist"):
            preprocess_raw(raw, h_freq=150.0)

        info_eog = mne.create_info(["EOG1"], sfreq=256.0, ch_types=["eog"])
        raw_eog = mne.io.RawArray(np.zeros((1, 512)), info_eog, verbose=False)
        with pytest.raises(ValueError, match="No EEG channels"):
            validate_eeg_raw(raw_eog)

    def test_bad_channel_detection_drops_flat_or_extreme_channel(self):
        raw = _make_raw(n_eeg=6, duration_sec=4.0)
        data = raw.get_data()
        data[0, :] = 0.0  # Flat channel
        raw_mod = mne.io.RawArray(data, raw.info, verbose=False)
        processed = preprocess_raw(raw_mod, detect_bads=True)
        assert "EEG1" not in processed.ch_names

    def test_extract_epochs_shape_and_rejection(self):
        raw = _make_raw(duration_sec=6.0, n_eeg=4)
        epochs = extract_epochs(raw, duration=2.0, reject_ptp=250e-6)
        assert epochs.shape == (3, 4, 512)


class TestWelchSpectralFeatures:
    """Welch PSD accuracy, duration invariance, and feature extraction."""

    def test_alpha_sine_dominates_alpha_band(self):
        sf = 256.0
        t = np.arange(int(sf * 4)) / sf
        sig = np.sin(2 * np.pi * 10.0 * t)
        alpha_p = bandpower(sig, sf, (8.0, 12.0))
        delta_p = bandpower(sig, sf, (1.0, 4.0))
        theta_p = bandpower(sig, sf, (4.0, 8.0))
        beta_p = bandpower(sig, sf, (12.0, 30.0))

        assert alpha_p > 10 * delta_p
        assert alpha_p > 10 * theta_p
        assert alpha_p > 10 * beta_p

        rel_alpha = relative_bandpower(sig, sf, (8.0, 12.0))
        assert rel_alpha > 0.85

    def test_welch_bandpower_duration_invariance(self):
        sf = 256.0
        t2 = np.arange(int(sf * 2)) / sf
        t8 = np.arange(int(sf * 8)) / sf
        p2 = bandpower(np.sin(2 * np.pi * 10.0 * t2), sf, (8.0, 12.0))
        p8 = bandpower(np.sin(2 * np.pi * 10.0 * t8), sf, (8.0, 12.0))
        # Welch PSD integral estimates total signal variance (~0.5 for unit sine) regardless of duration
        assert p2 == pytest.approx(p8, rel=0.15)

    def test_spectral_entropy_bounds(self):
        rng = np.random.default_rng(7)
        sf = 256.0
        white = rng.normal(size=1024)
        t = np.arange(1024) / sf
        pure = np.sin(2 * np.pi * 10.0 * t)
        ent_white = spectral_entropy(white, sf)
        ent_pure = spectral_entropy(pure, sf)
        assert 0.0 <= ent_pure < ent_white <= 1.0

    def test_extract_features_and_extended(self):
        raw = preprocess_raw(_make_raw(duration_sec=4.0, n_eeg=4))
        feats = extract_features(raw)
        assert feats.shape == (12,)
        assert np.all(np.isfinite(feats))
        assert np.all(feats[:4] >= 0.0)

        ext = extract_extended_features(raw)
        assert "rel_alpha" in ext
        assert "spectral_entropy" in ext


class TestValidationAndDatasetIntegrity:
    """Metadata parsing, label consistency, and leakage-free supervised pipeline."""

    def test_label_parsing(self):
        assert parse_participant_label("sub-pd01") == 1
        assert parse_participant_label("sub-hc02") == 0
        assert infer_label_from_filename("sub-pd01_task-rest_eeg.bdf") == 1
        assert infer_label_from_filename("sub-hc02_task-rest_eeg.bdf") == 0
        with pytest.raises(ValueError):
            parse_participant_label("subject_999")

    def test_metadata_validation_catches_bad_values(self):
        bad_df = pd.DataFrame(
            {"participant_id": ["sub-pd01", "sub-pd01"], "label": [1, 1], "age": [60, 65]}
        )
        with pytest.raises(ValueError, match="Duplicate"):
            validate_metadata_df(bad_df)

        bad_age = pd.DataFrame({"participant_id": ["sub-pd01"], "label": [1], "age": [150]})
        with pytest.raises(ValueError, match="age"):
            validate_metadata_df(bad_age)

    def test_eeg_features_validation(self):
        good = pd.DataFrame(
            [
                {
                    "file": "sub-pd01_eeg.bdf",
                    "delta": 1.0,
                    "theta": 0.5,
                    "alpha": 0.8,
                    "beta": 0.3,
                    "delta_theta_ratio": 2.0,
                    "alpha_theta_ratio": 1.6,
                    "beta_alpha_ratio": 0.375,
                    "mean": 0.65,
                    "std": 0.25,
                    "variance": 0.0625,
                    "max": 1.0,
                    "min": 0.3,
                    "label": 1,
                }
            ]
        )
        validate_eeg_features_df(good)

        neg = good.copy()
        neg["delta"] = -0.1
        with pytest.raises(ValueError, match="negative"):
            validate_eeg_features_df(neg)

    def test_merge_detects_label_mismatch(self, tmp_path):
        tsv = tmp_path / "participants.tsv"
        tsv.write_text(
            "participant_id\tage\tgender\thand\tMMSE\tNAART\tdisease_duration\trl_deficits\n"
            "sub-pd01\t65\tm\tr\t28\t30\t5\tleft\n"
            "sub-hc01\t62\tf\tr\t29\t31\tn/a\tn/a\n",
            encoding="utf-8",
        )
        meta_csv = tmp_path / "metadata.csv"
        meta = build_metadata(str(tmp_path), str(meta_csv), impute=False, include_season_proxy=False)
        assert "season" not in meta.columns
        assert meta["disease_duration"].isna().sum() == 1

        eeg_csv = tmp_path / "eeg_features.csv"
        pd.DataFrame(
            [
                {
                    "file": "sub-pd01_eeg.bdf",
                    "delta": 1.0, "theta": 0.5, "alpha": 0.8, "beta": 0.3,
                    "delta_theta_ratio": 2.0, "alpha_theta_ratio": 1.6, "beta_alpha_ratio": 0.375,
                    "mean": 0.65, "std": 0.25, "variance": 0.0625, "max": 1.0, "min": 0.3,
                    "label": 0,  # Contradicts sub-pd01!
                }
            ]
        ).to_csv(eeg_csv, index=False)

        with pytest.raises(ValueError, match="Label mismatch"):
            merge_datasets(str(meta_csv), str(eeg_csv), str(tmp_path / "final.csv"))

    def test_merge_and_supervised_pipeline_with_missing_values(self, tmp_path):
        rng = np.random.default_rng(123)
        n = 30
        X = rng.normal(size=(n, 12))
        X[0, 0] = np.nan
        X[5, 3] = np.nan
        y = np.array([0] * 15 + [1] * 15)

        trained = train_models(X, y, models_dir=str(tmp_path), seed=42)
        assert set(trained.keys()) == {"GradientBoosting", "SVM", "LogisticRegression", "RidgeClassifier"}
        assert (tmp_path / "model_comparison.csv").is_file()

        models = build_supervised_models(seed=42)
        mc_df = monte_carlo(models, X, y, runs=3, output_dir=str(tmp_path), seed=42)
        assert len(mc_df) == 4
        assert (tmp_path / "monte_carlo_results.csv").is_file()

    def test_validate_merged_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_merged_dataset(pd.DataFrame())
