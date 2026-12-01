# EEG-RL: Research-Grade EEG Classification & Reinforcement Learning Framework

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](requirements.txt)
[![MNE](https://img.shields.io/badge/MNE--Python-EEG-green.svg)](requirements.txt)
[![Ruff](https://img.shields.io/badge/lint-ruff%20passing-success.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-96%20passing%20%7C%2088%25%20cov-brightgreen.svg)](tests/)

**EEG-RL** is a modular, reproducible machine learning and reinforcement learning framework for resting-state electroencephalography (EEG) classification—specifically targeting **Parkinson's Disease (PD) vs. Healthy Control (HC)** discrimination across three model paradigms:

1. **Classical Machine Learning:** Leakage-free `scikit-learn` pipelines (`GradientBoosting`, linear `SVM`, `LogisticRegression`, `RidgeClassifier`) trained on Welch spectral features and clinical covariates.
2. **Academic Deep EEG Networks:** End-to-end spatiotemporal PyTorch baselines (**EEGNet**, **DeepConvNet**, **ShallowConvNet**) operating directly on multichannel EEG epochs `(batch, channels, time)`.
3. **Reinforcement Learning Policies:** Gymnasium-compatible agents (**DQN**, **PPO**, **A2C**, **A3C**) supporting contextual-bandit classification (`bandit_mode=True`), shuffled episode sampling, and clinical cost-sensitive reward shaping.

> **Repository Owner:** Rakshit Trivedi  
> **Research Status:** Verified, unit- and integration-tested research framework with deterministic synthetic benchmarking. **Clinical Disclaimer:** Not clinically validated; intended strictly for academic research and methodological evaluation, not medical diagnosis.

---

## Table of Contents

- [Research Motivation & Formulation](#research-motivation--formulation)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Datasets & Feature Schema](#datasets--feature-schema)
- [Running Experiments](#running-experiments)
- [Benchmarks & Observed Results](#benchmarks--observed-results)
- [Explainability & Evaluation](#explainability--evaluation)
- [Testing & Quality Assurance](#testing--quality-assurance)
- [Documentation Index](#documentation-index)
- [Citation & References](#citation--references)
- [Acknowledgements](#acknowledgements)

---

## Research Motivation & Formulation

Resting-state EEG in Parkinson's Disease commonly exhibits **spectral slowing**—elevated low-frequency power in delta (`1–4 Hz`) and theta (`4–8 Hz`) bands alongside attenuated alpha (`8–12 Hz`) and beta (`12–30 Hz`) rhythms. While standard supervised models optimize static cross-entropy or margin objectives on independent recordings, **EEG-RL** provides a controlled testbed to investigate:

- **Contextual-Bandit vs. Sequential MDP Validity:** When classifying independent participant recordings, classifying subject $t$ does not alter subject $t+1$. `EEGEnvironment` provides `shuffle=True` episode permutation and `bandit_mode=True` (zero cross-subject bootstrapping), while retaining discounted sequential mode (`bandit_mode=False`) for temporally coupled BCI streams.
- **Clinical Cost-Sensitive Reward Shaping:** Configurable reward regimes (`symmetric`, `clinical` with asymmetric false-negative penalties such as `fn_penalty = -2.5`, and `balanced` inverse-class-frequency weights) allow explicit optimization of screening sensitivity vs. specificity.
- **Cross-Paradigm Fair Comparison:** Classical ML, deep CNN EEG baselines, and RL policies are evaluated under identical subject-grouped splits (`GroupShuffleSplit`) and zero train-test normalization leakage.

---

## System Architecture

```mermaid
flowchart LR
    RAW["Raw .bdf + participants.tsv"] --> VAL["src/validation.py<br/>Signal & Schema Checks"]
    VAL --> PREP["src/feature_builder.py<br/>EEG-only Pick, 1-40 Hz BP,<br/>Conditional Notch, MAD Bad-Ch, Avg Ref"]
    PREP --> WELCH["Welch PSD Features<br/>(12 spectral + 7 clinical)"]
    PREP --> EPOCH["Fixed-Length Epochs<br/>(N, C, T)"]

    WELCH --> CLF["Classical ML Pipelines<br/>GBDT | SVM | LogReg | Ridge"]
    EPOCH --> DEEP["Deep EEG Baselines<br/>EEGNet | DeepConvNet | ShallowConvNet"]
    WELCH --> RL["RL Agents (EEGEnvironment)<br/>DQN | PPO | A2C | A3C"]

    CLF & DEEP & RL --> EXP["YAML Experiment Runner<br/>CSV + TensorBoard + Checkpoints"]
    EXP --> EVAL["evaluation/ & explainability.py<br/>Metrics, ROC, SHAP, Channel Saliency"]
```

Deep-dive diagrams and workflow sequences are available in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/WORKFLOW.md](docs/WORKFLOW.md).

---

## Repository Structure

```text
eeg/
├── main.py                      # End-to-end BIDS raw -> processed -> ML (+ optional RL) runner
├── requirements.txt             # Python >= 3.10 dependencies
├── pyproject.toml               # Ruff linting & pytest configuration
├── Dockerfile / docker-compose.yml
├── configs/                     # YAML experiment specifications (default, clinical reward, smoke)
├── experiments/                 # Config-driven CLI runner (`run_experiment.py`) & run artifacts
├── benchmark/                   # Synthetic EEG cohort generator & cross-paradigm benchmark runner
├── baseline_results/            # Observed benchmark CSV, JSON, and BENCHMARK_REPORT.md
├── evaluation/                  # Unified classification metrics, ROC/CM plots, report template
├── docs/                        # Audit, architecture, workflow, EEG DSP, RL, XAI, experiment guides
├── outputs/plots/explainability/# Generated SHAP, permutation, and EEG channel saliency artifacts
├── src/
│   ├── config.py                # Paths, canonical 19-feature schema, bands, RL_CONFIG
│   ├── dataset_builder.py       # participants.tsv ingestion & clinical covariate encoding
│   ├── feature_builder.py       # MNE preprocessing, epoching, Welch PSD & spectral entropy
│   ├── merge_dataset.py         # Inner join with strict metadata/filename label agreement
│   ├── validation.py            # Signal integrity, physiological bounds, and schema validation
│   ├── train.py / evaluate.py   # Leakage-free sklearn Pipelines & stratified Monte Carlo CV
│   ├── models/eeg_baselines.py  # PyTorch EEGNet, DeepConvNet, ShallowConvNet
│   ├── rl_agent.py              # Abstract RLAgent interface + MLP & Polyak helpers
│   ├── rl_environment.py        # Gymnasium EEGEnvironment (bandit_mode, reward shaping)
│   ├── rl_agents/               # DQNAgent, PPOAgent, A2CAgent, A3CAgent
│   ├── rl_training.py / rl_evaluation.py / rl_utils.py / rl_visualization.py
│   ├── experiment_manager.py    # ExperimentTracker (YAML snapshots, CSV, TensorBoard, checkpoints)
│   └── explainability.py        # KernelSHAP, permutation importance, channel saliency/occlusion
└── tests/                       # 96 unit, property-based (Hypothesis), integration & smoke tests
```

---

## Installation

### 1. Local Virtual Environment (Recommended)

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

On Windows, `install_deps.bat` automates `.venv` creation and dependency installation.

### 2. Docker

```bash
docker compose up --build
docker compose run eeg pytest tests/ -m "not slow" -v
```

---

## Datasets & Feature Schema

### External Clinical Cohort (Not Bundled)
Raw `.bdf` recordings and `participants.tsv` are **not included** in the repository (`data/raw/` and `data/processed/` are gitignored). When clinical data is placed in `data/raw/`, build and validate the dataset via:

```bash
python main.py
```

Key safeguards enforced by [src/validation.py](src/validation.py) and [docs/EEG_PIPELINE.md](docs/EEG_PIPELINE.md):
- **Duration-Invariant Welch PSD:** Band powers (`delta 1–4 Hz`, `theta 4–8 Hz`, `alpha 8–12 Hz`, `beta 12–30 Hz`) are computed via Hann-windowed Welch periodograms integrated with the trapezoidal rule, eliminating unwindowed FFT length scaling.
- **Zero Data Leakage:** Missing values are preserved until training; `SimpleImputer(strategy="median")` and `StandardScaler` are fit strictly inside training folds (and shared from `EEGEnvironment.get_normalization_state()` to test evaluation).
- **Label Consistency:** `merge_dataset.py` rejects any mismatch between `participants.tsv` labels and `.bdf` filename labels.
- **No Spurious Order Proxies:** The legacy index-modulo `season` proxy (`df.index % 4`) is disabled by default.

### Canonical Feature Schema (19 Features)

| Group | Features |
|---|---|
| **Clinical Covariates (7)** | `age`, `gender`, `hand`, `MMSE`, `NAART`, `disease_duration`, `rl_deficits` |
| **Spectral Band Powers (4)** | `delta` (1–4 Hz), `theta` (4–8 Hz), `alpha` (8–12 Hz), `beta` (12–30 Hz) |
| **Spectral Ratios (3)** | `delta_theta_ratio`, `alpha_theta_ratio`, `beta_alpha_ratio` |
| **Summary Statistics (5)** | `mean`, `std`, `variance`, `max`, `min` *(plus extended `rel_*` and `spectral_entropy`)* |

### Deterministic Synthetic EEG Cohort (Verification & Benchmarking)
When raw `.bdf` files are absent locally, [benchmark/synthetic_eeg.py](benchmark/synthetic_eeg.py) generates a reproducible multichannel EEG cohort (`n_subjects=24`, `6` epochs/subject, `16` channels, `128 Hz`, `2.0 s` windows) with inter-subject spectral overlap and subject-disjoint splits (`GroupShuffleSplit`).

---

## Running Experiments

Run reproducible YAML-driven experiments with [experiments/run_experiment.py](experiments/run_experiment.py):

```bash
# Full comparison across Classical ML, Deep EEG CNNs, and RL agents
python experiments/run_experiment.py --config configs/default_experiment.yaml

# Clinical asymmetric false-negative penalty ablation (fn_penalty = -2.5)
python experiments/run_experiment.py --config configs/rl_clinical_reward.yaml

# Fast deterministic smoke run (~1 s)
python experiments/run_experiment.py --config configs/smoke_test.yaml
```

Inspect TensorBoard logs across runs:

```bash
tensorboard --logdir experiments/runs
```

Each run persists an isolated folder under `experiments/runs/<name>_<run_id>/` containing `config_snapshot.yaml`, `metrics.csv`, `tensorboard/`, `checkpoints/`, `run.log`, and `summary.json`. See [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md).

---

## Benchmarks & Observed Results

Run the full cross-paradigm benchmark suite:

```bash
python benchmark/run_benchmarks.py
```

> **Provenance Notice:** All metrics below are **experimentally observed** CPU outputs from `benchmark/run_benchmarks.py` on the deterministic synthetic cohort (`benchmark/synthetic_eeg.py`, `n_subjects=24`, `epochs_per_subject=6`, `16` channels, `128 Hz`, `seed=42`, subject-grouped `GroupShuffleSplit` with `test_size=0.25`). They verify end-to-end implementation and comparative convergence behavior—they are **not** clinical PD diagnostic results. Full artifacts: [baseline_results/BENCHMARK_REPORT.md](baseline_results/BENCHMARK_REPORT.md).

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

### Unified Evaluation (`evaluation/`)
[evaluation/metrics.py](evaluation/metrics.py) and [evaluation/report.py](evaluation/report.py) compute Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1, Confusion Matrices, and probability-based ROC-AUC, generating confusion-matrix grids, ROC curves, and Markdown reports from [evaluation/EVALUATION_REPORT_TEMPLATE.md](evaluation/EVALUATION_REPORT_TEMPLATE.md).

### Explainability (`src/explainability.py`)
Generate KernelSHAP attributions (supporting both `scikit-learn` models and `RLAgent` policies), seeded permutation importance, and EEG channel gradient saliency / occlusion sensitivity plots:

```bash
python src/explainability.py
```

| SHAP Feature Attribution | Permutation Importance | EEGNet Channel Saliency |
| :---: | :---: | :---: |
| ![SHAP Feature Importance](outputs/plots/explainability/shap_feature_importance.png) | ![Permutation Feature Importance](outputs/plots/explainability/permutation_feature_importance.png) | ![EEGNet Channel Importance](outputs/plots/explainability/channel_importance.png) |

*(Plots generated on the synthetic verification cohort; see [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md) for usage and collinearity caveats.)*

---

## Testing & Quality Assurance

Run static analysis and the full test suite with coverage reporting:

```bash
ruff check src tests benchmark experiments evaluation main.py
pytest tests/ --cov=src --cov=evaluation --cov=benchmark --cov-report=term-missing
```

Verified locally after final hardening:
- **Linting (`ruff`):** `0` errors
- **Module Imports:** `28 / 28` modules import cleanly
- **Tests (`pytest`):** **`96 passed`** (`0` failed), **`88%` statement coverage** across `src/`, `evaluation/`, and `benchmark/`

---

## Documentation Index

| Document | Scope |
|---|---|
| [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | Initial codebase, DSP, RL, and reproducibility audit |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Component diagrams, module map, and split/normalization boundaries |
| [docs/WORKFLOW.md](docs/WORKFLOW.md) | Sequence & interaction diagrams for BIDS, YAML experiments, and RL |
| [docs/EEG_PIPELINE.md](docs/EEG_PIPELINE.md) | Signal filtering, Welch PSD, artefact handling, and validation rules |
| [docs/RL_DESIGN.md](docs/RL_DESIGN.md) | Contextual bandit vs. MDP design, reward shaping, and agent updates |
| [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md) | SHAP, permutation importance, and EEG channel attribution guide |
| [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md) | YAML config reference, TensorBoard tracking, and custom dataset guide |
| [RESEARCH_READINESS_REPORT.md](RESEARCH_READINESS_REPORT.md) | Honest thesis & publication readiness evaluation and rubric scores |
| [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md) | Summary of deliverables, commits, benchmarks, and future work |
| [CHANGELOG.md](CHANGELOG.md) | Chronological record of all changes |
| [CONTRIBUTING.md](CONTRIBUTING.md) & [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Contribution standards and community guidelines |

---

## Citation & References

If you use this software in academic work, please cite:

```bibtex
@software{trivedi2026eegrl,
  author       = {Trivedi, Rakshit},
  title        = {EEG-RL: Research-Grade EEG Signal Processing, Deep Baselines, and Reinforcement Learning Framework},
  year         = {2026},
  url          = {https://github.com/rakshittrivedi/eeg}
}
```

### Key Academic Baseline References
- Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces.* Journal of Neural Engineering, 15(5), 056013.
- Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J., Glasstetter, M., Eggensperger, K., Tangermann, M., Hutter, F., Burgard, W., & Ball, T. (2017). *Deep learning with convolutional neural networks for EEG decoding and visualization.* Human Brain Mapping, 38(11), 5391–5420.

---

## Acknowledgements

- **Repository Owner & Research Engineering Lead:** Rakshit Trivedi
- **Original Supervised EEG Pipeline Foundation:** Hitansh Purohit ([`hitanshpurohit3-cmd/eeg`](https://github.com/hitanshpurohit3-cmd/eeg))
- **Open-Source Ecosystem:** MNE-Python, PyTorch, Gymnasium, scikit-learn, SHAP, SciPy, Matplotlib, Seaborn, and TensorBoard
