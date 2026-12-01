"""Academic deep learning EEG baseline architectures."""

from models.eeg_baselines import (
    DeepConvNet,
    EEGNet,
    ShallowConvNet,
    create_baseline_model,
    evaluate_pytorch_classifier,
    train_pytorch_classifier,
)

__all__ = [
    "EEGNet",
    "DeepConvNet",
    "ShallowConvNet",
    "create_baseline_model",
    "train_pytorch_classifier",
    "evaluate_pytorch_classifier",
]
