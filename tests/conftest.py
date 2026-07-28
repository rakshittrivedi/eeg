"""Pytest configuration and shared fixtures."""

import os
import sys

import numpy as np
import pytest

SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


@pytest.fixture
def toy_dataset():
    """Small synthetic binary classification dataset."""
    rng = np.random.default_rng(42)
    n_samples = 20
    n_features = 12
    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    y = rng.integers(0, 2, size=n_samples).astype(np.int64)
    return X, y


@pytest.fixture
def toy_train_test(toy_dataset):
    """Train/test split from toy dataset."""
    X, y = toy_dataset
    split = 15
    return X[:split], y[:split], X[split:], y[split:]
