# EEG-RL: Research-Grade EEG Classification & Reinforcement Learning Framework

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](requirements.txt)
[![MNE](https://img.shields.io/badge/MNE--Python-EEG-green.svg)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-96%20passing%20%7C%2088%25%20cov-brightgreen.svg)](tests/)

**EEG-RL** is a modular, reproducible research framework for resting-state EEG binary classification (Parkinson's Disease vs. Healthy Control), uniting:
1. **Validated EEG Signal Processing** (MNE-Python preprocessing, conditional notch/Nyquist safety, MAD bad-channel handling, epoching, and duration-invariant Welch PSD feature extraction).
2. **Leakage-Free Classical Machine Learning** (scikit-learn `Pipeline` with fold-scoped median imputation and standardization + stratified Monte Carlo validation).
3. **Academic Deep Learning EEG Baselines** (`EEGNet`, `DeepConvNet`, and `ShallowConvNet` in PyTorch).
4. **Scientifically Grounded Reinforcement Learning** (`DQN`, `PPO`, `A2C`, and `A3C` over a Gymnasium-compatible `EEGEnvironment` with contextual-bandit mode, shuffled training episodes, and clinical asymmetric reward shaping).
5. **Config-Driven Experiment Management, Evaluation & Explainability** (YAML configs, TensorBoard + CSV logging, unified evaluation reports, SHAP, permutation importance, and EEG channel saliency/occlusion).

> **Repository Owner:** Rakshit Trivedi  
> **Clinical Disclaimer:** This software is strictly for academic research and methodological benchmarking. It has **not** been clinically validated and must not be used for medical diagnosis.

---

## Table of Contents

- [Architecture](#architecture)
- [Installation](#installation)
- [Datasets](#datasets)
- [Experiments](#experiments)
- [Benchmarks & Observed Results](#benchmarks--observed-results)
- [Explainability & Evaluation](#explainability--evaluation)
- [Testing & Quality Assurance](#testing--quality-assurance)
- [Documentation Index](#documentation-index)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

---

## Architecture

```mermaid
flowchart LR
    RAW["Raw .bdf + participants.tsv"] --> PREP["EEG Preprocessing<br/>(EEG-only pick, 1-40Hz BP,<br/>MAD bad-ch, Avg Ref)"]
    PREP --> WELCH["Welch PSD Features<br/>(12 spectral + 7 clinical)"]
    PREP --> EPOCH["Fixed-Length Epochs<br/>(N, C, T)"]

    WELCH --> CLF["Classical ML<br/>GBDT | SVM | LogReg | Ridge"]
    EPOCH --> DEEP["Deep EEG Baselines<br/>EEGNet | DeepConvNet | ShallowConvNet"]
    WELCH --> RL["RL Agents (EEGEnvironment)<br/>DQN | PPO | A2C | A3C"]

    CLF & DEEP & RL --> EXP["YAML Experiment Runner<br/>CSV + TensorBoard + Checkpoints"]
    EXP --> EVAL["evaluation/ + explainability.py<br/>Metrics, ROC, SHAP, Channel Saliency"]
```

For detailed module boundaries and sequence diagrams, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/WORKFLOW.md](docs/WORKFLOW.md).

---

## Installation

### Local Virtual Environment (Recommended)

```bash
git clone https://github.com/rakshittrivedi/eeg.git
cd eeg
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, you can also run `install_deps.bat`.

### Docker

```bash
docker compose up --build
docker compose run eeg pytest tests/ -m "not slow" -v
```

---

## Datasets

### 1. Clinical Resting-State EEG Cohort (External, Not Bundled)
Raw `.bdf` recordings and participant metadata (`participants.tsv`) are **not included** in this repository (`data/raw/` and `data/processed/` are gitignored). When supplied locally, place files in `data/raw/` and run:

```bash
python src/dataset_builder.py
python src/feature_builder.py
python src/merge_dataset.py
```

Key pipeline safeguards (see [docs/EEG_PIPELINE.md](docs/EEG_PIPELINE.md)):
- Strict label agreement check between `participants.tsv` and `.bdf` filenames (`src/validation.py`).
- No global pre-split median imputation or scaler fitting; imputation and scaling are fit strictly inside training folds.
- The legacy index-based `season` proxy (`df.index % 4`) is disabled by default.

### 2. Reproducible Synthetic EEG Benchmark Cohort
To enable end-to-end verification, smoke testing, and fair baseline comparison without bundled clinical data, `benchmark/synthetic_eeg.py` provides a deterministic synthetic multichannel EEG cohort (`n_subjects=24`, `epochs_per_subject=6`, `16` channels, `128 Hz`, `2.0 s` epochs) using subject-grouped train/test splitting (`GroupShuffleSplit`).

---

## Experiments

Run reproducible YAML-configured experiments via `experiments/run_experiment.py`:

```bash
# Full multi-family comparison
python experiments/run_experiment.py --config configs/default_experiment.yaml

# Clinical asymmetric false-negative penalty ablation
python experiments/run_experiment.py --config configs/rl_clinical_reward.yaml

# Fast smoke experiment
python experiments/run_experiment.py --config configs/smoke_test.yaml
```

Each run saves an isolated directory under `experiments/runs/<name>_<run_id>/` with `config_snapshot.yaml`, `metrics.csv`, `tensorboard/`, `checkpoints/`, `run.log`, and `summary.json`. See [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md).

---

## Benchmarks & Observed Results

To run the standardized benchmark suite across Deep EEG, Classical ML, and RL agents:

```bash
python benchmark/run_benchmarks.py
```

### Observed Benchmark Results (Synthetic Subject-Grouped Cohort)

> **Provenance Notice:** The table below reports **experimentally observed** metrics from `benchmark/run_benchmarks.py` executed on the deterministic synthetic cohort (`benchmark/synthetic_eeg.py`, `n_subjects=24`, `6` epochs/subject, `16` channels, `128 Hz`, `seed=42`, `GroupShuffleSplit` test size `0.25`, CPU execution). These results validate end-to-end pipeline correctness and relative behavior; they are **not** clinical PD diagnostic outcomes. See [baseline_results/BENCHMARK_REPORT.md](baseline_results/BENCHMARK_REPORT.md).

| Model | Family | Accuracy | Precision | Recall | F1 | ROC-AUC | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `SVM` | ClassicalML | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.004 |
| `LogisticRegression` | ClassicalML | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.005 |
| `RidgeClassifier` | ClassicalML | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.003 |
| `DQN` | RL | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.749 |
| `PPO` | RL | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4.743 |
| `ShallowConvNet` | DeepEEG | 0.9444 | 0.8571 | 1.0000 | 0.9231 | 1.0000 | 1.741 |
| `A2C` | RL | 0.8333 | 0.6667 | 1.0000 | 0.8000 | 1.0000 | 1.318 |
| `EEGNet` | DeepEEG | 0.7222 | 0.5455 | 1.0000 | 0.7059 | 0.9132 | 1.016 |
| `DeepConvNet` | DeepEEG | 0.6667 | 0.5000 | 1.0000 | 0.6667 | 1.0000 | 2.080 |
| `GradientBoosting` | ClassicalML | 0.6667 | 0.5000 | 1.0000 | 0.6667 | 0.8750 | 0.060 |

---

## Explainability & Evaluation

- **Unified Evaluation (`evaluation/`):** Computes Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1, Confusion Matrices, and probability-based ROC-AUC, rendering confusion-matrix grids, ROC curves, and [evaluation/EVALUATION_REPORT_TEMPLATE.md](evaluation/EVALUATION_REPORT_TEMPLATE.md).
- **Explainability (`src/explainability.py`):** Generates SHAP (`KernelExplainer`) attributions for sklearn and RL policies, seeded permutation feature importance, and EEG channel gradient saliency / occlusion sensitivity plots in `outputs/plots/explainability/`. See [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md).

---

## Testing & Quality Assurance

Run linting and the full test suite with coverage:

```bash
ruff check src tests benchmark experiments evaluation main.py
pytest tests/ --cov=src --cov=evaluation --cov=benchmark --cov-report=term-missing
```

Observed verification on this codebase: **96 tests passed**, **88% statement coverage** across `src/`, `evaluation/`, and `benchmark/`.

---

## Documentation Index

- [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) — Initial repository & methodology audit
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture & component diagrams
- [docs/WORKFLOW.md](docs/WORKFLOW.md) — Pipeline & RL interaction workflow diagrams
- [docs/EEG_PIPELINE.md](docs/EEG_PIPELINE.md) — Signal processing, Welch PSD, and leakage prevention
- [docs/RL_DESIGN.md](docs/RL_DESIGN.md) — Contextual bandit vs. MDP formulation, reward shaping, and agent design
- [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md) — SHAP, permutation importance, and EEG channel attribution
- [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md) — YAML experiment runner & benchmark guide
- [CHANGELOG.md](CHANGELOG.md) — Running project changelog
- [CONTRIBUTING.md](CONTRIBUTING.md) & [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)

---

## Citation

If you use this codebase in academic work, please cite:

```bibtex
@software{trivedi2026eegrl,
  author       = {Trivedi, Rakshit},
  title        = {EEG-RL: Research-Grade EEG Signal Processing, Deep Baselines, and Reinforcement Learning Framework},
  year         = {2026},
  url          = {https://github.com/rakshittrivedi/eeg}
}
```

---

## Acknowledgements

- **Repository Owner & RL/Research Engineering Architecture:** Rakshit Trivedi
- **Original Supervised EEG Pipeline Foundation:** Hitansh Purohit ([`hitanshpurohit3-cmd/eeg`](https://github.com/hitanshpurohit3-cmd/eeg))
- **Academic Baseline Architectures:** Lawhern et al. (2018) for EEGNet; Schirrmeister et al. (2017) for DeepConvNet and ShallowConvNet
- **Core Open-Source Libraries:** MNE-Python, PyTorch, Gymnasium, scikit-learn, SHAP, SciPy, and TensorBoard
