"""Tests for academic deep learning EEG baselines (EEGNet, DeepConvNet, ShallowConvNet)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, ROOT_DIR)

from benchmark.synthetic_eeg import generate_synthetic_eeg_cohort, subject_grouped_split

from models.eeg_baselines import (
    DeepConvNet,
    EEGNet,
    ShallowConvNet,
    create_baseline_model,
    evaluate_pytorch_classifier,
    train_pytorch_classifier,
)


class TestEEGArchitectures:
    """Shape, forward pass, and error validation tests for EEG CNN baselines."""

    @pytest.mark.parametrize("name,cls", [
        ("EEGNet", EEGNet),
        ("DeepConvNet", DeepConvNet),
        ("ShallowConvNet", ShallowConvNet),
    ])
    @pytest.mark.parametrize("n_times", [128, 256, 512])
    def test_forward_shapes_3d_and_4d(self, name, cls, n_times):
        model = create_baseline_model(name, n_channels=16, n_times=n_times, n_classes=2)
        assert isinstance(model, cls)

        x3 = torch.randn(4, 16, n_times)
        out3 = model(x3)
        assert out3.shape == (4, 2)
        assert torch.isfinite(out3).all()

        x4 = torch.randn(4, 1, 16, n_times)
        out4 = model(x4)
        assert out4.shape == (4, 2)

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError, match="Unknown"):
            create_baseline_model("UnknownNet", 16, 256)
        with pytest.raises(ValueError, match="n_times"):
            EEGNet(n_channels=16, n_times=16)
        with pytest.raises(ValueError, match="n_channels"):
            ShallowConvNet(n_channels=0, n_times=128)


class TestBenchmarkSmoke:
    """Smoke training and subject-grouped evaluation on synthetic EEG cohort."""

    def test_synthetic_cohort_subject_disjoint_split(self):
        ds = generate_synthetic_eeg_cohort(n_subjects=8, epochs_per_subject=3, n_channels=8, sfreq=128.0, seed=7)
        train_idx, test_idx = subject_grouped_split(ds, test_size=0.25, seed=7)
        train_subjs = set(ds.subject_ids[train_idx])
        test_subjs = set(ds.subject_ids[test_idx])
        assert train_subjs.isdisjoint(test_subjs)
        assert ds.epochs.shape == (24, 8, 256)
        assert len(ds.features_df) == 24

    @pytest.mark.parametrize("model_name", ["EEGNet", "DeepConvNet", "ShallowConvNet"])
    def test_smoke_train_and_eval(self, model_name):
        ds = generate_synthetic_eeg_cohort(n_subjects=8, epochs_per_subject=4, n_channels=8, sfreq=128.0, seed=11)
        train_idx, test_idx = subject_grouped_split(ds, test_size=0.25, seed=11)

        model = create_baseline_model(model_name, n_channels=8, n_times=256, n_classes=2)
        info = train_pytorch_classifier(
            model,
            ds.epochs[train_idx],
            ds.labels[train_idx],
            epochs=3,
            batch_size=8,
            seed=11,
        )
        assert len(info["train_losses"]) == 3
        assert np.all(np.isfinite(info["train_losses"]))

        metrics = evaluate_pytorch_classifier(
            model,
            ds.epochs[test_idx],
            ds.labels[test_idx],
            norm_mean=info["norm_mean"],
            norm_std=info["norm_std"],
        )
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["roc_auc"] <= 1.0
