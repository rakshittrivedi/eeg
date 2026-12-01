# Experiment Guide

This guide explains how to configure, execute, monitor, evaluate, and interpret experiments in the **EEG-RL** framework.

---

## 1. Available Experiment Configurations

| Config File | Purpose | Model Families |
|---|---|---|
| [`configs/default_experiment.yaml`](../configs/default_experiment.yaml) | Full comparison across all 3 families | Classical ML (4), Deep EEG (3), RL (DQN, PPO, A2C) |
| [`configs/rl_clinical_reward.yaml`](../configs/rl_clinical_reward.yaml) | Clinical asymmetric reward ablation (`fn_penalty: -2.5`) | LogisticRegression, RL (DQN, PPO, A2C) |
| [`configs/smoke_test.yaml`](../configs/smoke_test.yaml) | Fast deterministic smoke test (~1 s) | LogisticRegression, EEGNet, DQN, A2C |

---

## 2. Running Config-Driven Experiments

```bash
python experiments/run_experiment.py --config configs/default_experiment.yaml
```

Override output directory or run ID if needed:

```bash
python experiments/run_experiment.py \
  --config configs/rl_clinical_reward.yaml \
  --output-dir experiments/runs \
  --run-id clinical_ablation_s42
```

### Inspecting TensorBoard Logs

```bash
tensorboard --logdir experiments/runs
```

---

## 3. Using Your Own Clinical Dataset (`processed_csv`)

1. Place raw `.bdf` files and `participants.tsv` in `data/raw/`.
2. Build the processed dataset:
   ```bash
   python src/dataset_builder.py
   python src/feature_builder.py
   python src/merge_dataset.py
   ```
3. Point your YAML config to `data/processed/final_dataset.csv`:
   ```yaml
   dataset:
     source: processed_csv
     csv_path: data/processed/final_dataset.csv
     test_size: 0.2
   ```

> **Note:** Deep EEG models (`EEGNet`, `DeepConvNet`, `ShallowConvNet`) require 3-D `(N, C, T)` epoch tensors. When `dataset.source` is `processed_csv` (tabular features only), set `models.deep_eeg.enabled: false` or extract epochs directly via `src/feature_builder.py::extract_epochs()`.

---

## 4. Running Academic Benchmarks & Explainability

### Benchmark Suite

```bash
python benchmark/run_benchmarks.py
```

Outputs are written to `baseline_results/`:
- `benchmark_metrics.csv`
- `benchmark_summary.json`
- `BENCHMARK_REPORT.md`

### Explainability Analysis

```bash
python src/explainability.py
```

Outputs are written to `outputs/plots/explainability/`:
- `shap_feature_importance.png` & `shap_importance.csv`
- `permutation_feature_importance.png` & `permutation_importance.csv`
- `channel_importance.png` & `channel_importance.csv`
