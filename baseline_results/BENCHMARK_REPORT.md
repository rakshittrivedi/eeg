# Baseline Benchmark Results

> **Provenance Notice:** Executed on the deterministic synthetic EEG cohort (`benchmark/synthetic_eeg.py`) using a subject-grouped train/test split (`n_subjects=24`, `epochs_per_subject=6`, `16 channels`, `128 Hz`, `seed=42`). These numbers verify pipeline execution and relative baseline behavior; they are **not** clinical PD diagnostic results.

## Observed Comparison Table

| Model | Family | Accuracy | Precision | Recall | F1 | ROC-AUC | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| SVM | ClassicalML | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.004 |
| LogisticRegression | ClassicalML | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.005 |
| RidgeClassifier | ClassicalML | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.003 |
| DQN | RL | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.749 |
| PPO | RL | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4.743 |
| ShallowConvNet | DeepEEG | 0.9444 | 0.8571 | 1.0000 | 0.9231 | 1.0000 | 1.741 |
| A2C | RL | 0.8333 | 0.6667 | 1.0000 | 0.8000 | 1.0000 | 1.318 |
| EEGNet | DeepEEG | 0.7222 | 0.5455 | 1.0000 | 0.7059 | 0.9132 | 1.016 |
| DeepConvNet | DeepEEG | 0.6667 | 0.5000 | 1.0000 | 0.6667 | 1.0000 | 2.080 |
| GradientBoosting | ClassicalML | 0.6667 | 0.5000 | 1.0000 | 0.6667 | 0.8750 | 0.060 |
