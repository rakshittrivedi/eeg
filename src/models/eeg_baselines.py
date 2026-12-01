"""Academic EEG Deep Learning Baselines: EEGNet, DeepConvNet, ShallowConvNet.

References
----------
- Lawhern, V. J., et al. (2018). EEGNet: A compact convolutional neural network
  for EEG-based brain-computer interfaces. Journal of Neural Engineering, 15(5).
- Schirrmeister, R. T., et al. (2017). Deep learning with convolutional neural
  networks for EEG decoding and visualization. Human Brain Mapping, 38(11).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def _validate_eeg_dims(n_channels: int, n_times: int, n_classes: int) -> None:
    if n_channels <= 0:
        raise ValueError(f"n_channels must be positive, got {n_channels}.")
    if n_times < 32:
        raise ValueError(f"n_times must be >= 32, got {n_times}.")
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}.")


def _ensure_4d(x: torch.Tensor) -> torch.Tensor:
    """Convert `(batch, channels, times)` or `(batch, 1, channels, times)` to 4-D."""
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim == 4:
        return x
    raise ValueError(f"Expected 3-D or 4-D EEG tensor, got shape {tuple(x.shape)}.")


class EEGNet(nn.Module):
    """Compact depthwise-separable CNN for EEG classification (Lawhern et al., 2018)."""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int = 2,
        *,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout_rate: float = 0.25,
    ) -> None:
        super().__init__()
        _validate_eeg_dims(n_channels, n_times, n_classes)

        self.n_channels = n_channels
        self.n_times = n_times
        self.n_classes = n_classes

        k_len = min(kernel_length, max(3, n_times // 2))
        if k_len % 2 == 0:
            k_len = max(3, k_len - 1)
        sep_len = min(16, max(3, n_times // 8))
        if sep_len % 2 == 0:
            sep_len = max(3, sep_len - 1)

        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k_len), padding=(0, k_len // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout_rate),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(
                F1 * D,
                F1 * D,
                (1, sep_len),
                padding=(0, sep_len // 2),
                groups=F1 * D,
                bias=False,
            ),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout_rate),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            feat_dim = self.block2(self.block1(dummy)).flatten(1).shape[1]

        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_4d(x)
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x.flatten(1))


class ShallowConvNet(nn.Module):
    """Shallow ConvNet with square-log band-power nonlinearity (Schirrmeister et al., 2017)."""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int = 2,
        *,
        n_filters: int = 40,
        temporal_kernel: int = 25,
        pool_kernel: int = 75,
        pool_stride: int = 15,
        dropout_rate: float = 0.5,
    ) -> None:
        super().__init__()
        _validate_eeg_dims(n_channels, n_times, n_classes)

        t_k = min(temporal_kernel, max(3, n_times // 4))
        self.temporal_conv = nn.Conv2d(1, n_filters, (1, t_k), bias=False)
        self.spatial_conv = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)

        after_conv = n_times - t_k + 1
        p_k = min(pool_kernel, max(2, after_conv // 2))
        p_s = min(pool_stride, max(1, p_k // 3))
        self.pool = nn.AvgPool2d((1, p_k), stride=(1, p_s))
        self.dropout = nn.Dropout(dropout_rate)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            out = self.pool(self.bn(self.spatial_conv(self.temporal_conv(dummy))))
            feat_dim = out.flatten(1).shape[1]

        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_4d(x)
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.bn(x)
        x = x * x
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.dropout(x)
        return self.classifier(x.flatten(1))


class DeepConvNet(nn.Module):
    """Deep 4-block ConvNet for end-to-end EEG decoding (Schirrmeister et al., 2017)."""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int = 2,
        *,
        n_filters: Tuple[int, int, int, int] = (25, 50, 100, 200),
        kernel_length: int = 10,
        pool_size: int = 3,
        dropout_rate: float = 0.5,
    ) -> None:
        super().__init__()
        _validate_eeg_dims(n_channels, n_times, n_classes)

        f1, f2, f3, f4 = n_filters
        # Use padding when input is short so all 4 conv/pool blocks remain valid
        pad = (0, kernel_length // 2) if n_times < 512 else (0, 0)
        k_init = min(kernel_length, max(3, n_times // 8))

        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, k_init), padding=pad),
            nn.Conv2d(f1, f1, (n_channels, 1), bias=False),
            nn.BatchNorm2d(f1),
            nn.ELU(),
            nn.MaxPool2d((1, pool_size), stride=(1, pool_size)),
        )

        def _conv_block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Conv2d(in_c, out_c, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
                nn.BatchNorm2d(out_c),
                nn.ELU(),
                nn.MaxPool2d((1, pool_size), stride=(1, pool_size)),
            )

        self.block2 = _conv_block(f1, f2)
        self.block3 = _conv_block(f2, f3)
        self.block4 = _conv_block(f3, f4)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            out = self.block4(self.block3(self.block2(self.block1(dummy))))
            feat_dim = out.flatten(1).shape[1]

        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_4d(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.classifier(x.flatten(1))


def create_baseline_model(
    name: str,
    n_channels: int,
    n_times: int,
    n_classes: int = 2,
    **kwargs: Any,
) -> nn.Module:
    """Factory function for academic EEG baseline architectures."""
    key = name.strip().lower()
    if key == "eegnet":
        return EEGNet(n_channels, n_times, n_classes, **kwargs)
    if key == "deepconvnet":
        return DeepConvNet(n_channels, n_times, n_classes, **kwargs)
    if key == "shallowconvnet":
        return ShallowConvNet(n_channels, n_times, n_classes, **kwargs)
    raise ValueError(
        f"Unknown EEG baseline model {name!r}. Expected EEGNet, DeepConvNet, or ShallowConvNet."
    )


def train_pytorch_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a PyTorch EEG classifier on `(N, C, T)` epochs with deterministic seeding."""
    if len(X_train) == 0:
        raise ValueError("X_train cannot be empty.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Channel-wise standardization fitted strictly on X_train
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_norm = ((X_train - mean) / std).astype(np.float32)

    dataset = TensorDataset(
        torch.from_numpy(X_norm),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, generator=generator)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    losses: List[float] = []
    accuracies: List[float] = []
    start = time.time()

    model.train()
    for _epoch in range(epochs):
        ep_loss = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            ep_loss += float(loss.item()) * len(bx)
            preds = logits.argmax(dim=1)
            correct += int((preds == by).sum().item())
            total += len(bx)

        losses.append(ep_loss / max(total, 1))
        accuracies.append(correct / max(total, 1))

    elapsed = time.time() - start
    return {
        "train_losses": losses,
        "train_accuracies": accuracies,
        "training_time_sec": elapsed,
        "norm_mean": mean,
        "norm_std": std,
    }


def evaluate_pytorch_classifier(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    norm_mean: Optional[np.ndarray] = None,
    norm_std: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate a trained PyTorch EEG classifier on held-out epochs."""
    if len(X_test) == 0:
        raise ValueError("X_test cannot be empty.")

    device = next(model.parameters()).device
    X_proc = X_test.astype(np.float32)
    if norm_mean is not None and norm_std is not None:
        X_proc = ((X_proc - norm_mean) / norm_std).astype(np.float32)

    model.eval()
    with torch.no_grad():
        tensor_x = torch.from_numpy(X_proc).to(device)
        logits = model(tensor_x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    y_pred = probs.argmax(axis=1)
    y_true = y_test.astype(np.int64)
    y_prob = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

    auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) > 1
        else float(accuracy_score(y_true, y_pred))
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist(),
    }
