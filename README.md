# EEG-RL: Reinforcement-Learning-Augmented EEG Classification Pipeline for Parkinson's Disease Detection

**A Proof-of-Concept (PoC) research extension integrating Reinforcement Learning into a resting-state EEG classification pipeline**

[![Status](https://img.shields.io/badge/status-Proof--of--Concept-orange)]()
[![RL](https://img.shields.io/badge/RL-DQN%20%7C%20PPO%20%7C%20A3C-blue)]()
[![Domain](https://img.shields.io/badge/domain-Biomedical%20EEG%20%2F%20BCI-informational)]()

---

## Table of Contents

1. [Title & Overview](#1-title--overview)
2. [Motivation](#2-motivation)
3. [Pipeline Architecture](#3-pipeline-architecture)
4. [Implementation Details](#4-implementation-details)
5. [Results & Discussion](#5-results--discussion)
6. [Proof-of-Concept Status](#6-proof-of-concept-status)
7. [Future Work](#7-future-work)
8. [Citation](#8-citation)
9. [Contributors](#9-contributors)
10. [Disclaimer](#10-disclaimer)

---

## 1. Title & Overview

**EEG-RL** extends a resting-state EEG classification pipeline for Parkinson's Disease (PD) versus Healthy Control (HC) discrimination with a **Reinforcement Learning (RL) decision-making layer**. The base pipeline extracts spectral-band features (delta, theta, alpha, beta and their derived ratios) from `.bdf` EEG recordings and combines them with participant metadata (age, gender, handedness, MMSE, NAART, disease duration) to train supervised classifiers.

This repository's `feature/rl_integration` branch adds a parallel, **Gymnasium-compatible RL environment** in which classification is reframed as a sequential decision-making problem: an agent observes an EEG feature vector (state), selects a diagnostic class (action), and receives a scalar reward for correctness. Three RL algorithms — **DQN**, **PPO**, and **A3C** — are implemented against this environment and are benchmarked against the existing supervised baselines (Gradient Boosting, SVM, Logistic Regression, Ridge Classifier).

> **Status: Proof of Concept.** The RL module is feature-complete and unit-tested at the code level, but full-scale training runs and their resulting performance metrics had not yet been executed/logged in this branch at the time of writing. See [Section 5](#5-results--discussion) and [Section 6](#6-proof-of-concept-status).

---

## 2. Motivation

### Why Reinforcement Learning for EEG Classification?

Supervised EEG classifiers (Random Forest, SVM, Logistic Regression, Gradient Boosting, etc.) treat every recording independently and optimize a static decision boundary fit once on training data. This is well-suited to i.i.d., low-noise, batch settings — but resting-state EEG in a clinical population like PD patients presents characteristics that a *sequential, feedback-driven* learner may be better positioned to exploit:

- **Non-stationary, noisy signals.** EEG is contaminated by ocular, muscular, and electrode artifacts that vary across sessions and participants. RL agents update incrementally from reward feedback rather than a single closed-form fit, which in principle allows continual adaptation as data distributions drift.
- **Sequential/interactive decision framing.** Brain-Computer Interface (BCI) applications are inherently interactive: a system observes a stream of neural states and must act (classify, trigger, adapt difficulty) in real time. Formulating classification as a Markov Decision Process (state = EEG features, action = diagnostic class, reward = correctness) aligns the model's training objective with this deployment reality more directly than a static supervised loss does.
- **Exploration vs. exploitation for ambiguous cases.** Where supervised models can only report a probability, RL agents (particularly policy-gradient methods like PPO) learn a stochastic policy that can, in principle, be shaped to trade off confidence and caution — relevant for clinical decision support where miscalibrated certainty carries risk.
- **Reward-shaping flexibility.** Unlike fixed loss functions (cross-entropy, hinge loss), RL reward functions can be redefined to reflect asymmetric clinical costs (e.g., penalizing false negatives more heavily), without retraining the entire pipeline architecture.

This PoC does **not** claim RL is superior to supervised learning for this task — that is precisely the open question the benchmarking module is designed to answer (see [Section 5](#5-results--discussion)). The motivation is to establish whether the adaptability properties above translate into measurable benefit on this dataset, as a foundation for further research.

---

## 3. Pipeline Architecture

### 3.1 End-to-End Workflow

```
┌─────────────────┐   ┌──────────────────┐   ┌───────────────────┐   ┌──────────────────┐
│ Signal           │   │ Preprocessing    │   │ Feature Encoding   │   │ RL Agent           │
│ Acquisition      │──▶│ (filter, notch,  │──▶│ (band powers,       │──▶│ (state, action,    │
│ (.bdf recordings)│   │  re-reference)   │   │  ratios, stats)     │   │  reward)           │
└─────────────────┘   └──────────────────┘   └───────────────────┘   └──────────────────┘
                                                                               │
                                                                               ▼
                                                                    ┌──────────────────────┐
                                                                    │ Policy Optimization   │
                                                                    │ DQN │ PPO │ A3C        │
                                                                    └──────────────────────┘
                                                                               │
                                                                               ▼
                                                                    ┌──────────────────────┐
                                                                    │ Evaluation             │
                                                                    │ vs. Supervised          │
                                                                    │ Baselines               │
                                                                    └──────────────────────┘
```

![EEG Signal Flow Diagram](path/to/diagram.png)
*Figure 1 — End-to-end signal flow from raw `.bdf` acquisition through preprocessing, feature encoding, RL decision-making, and evaluation.*

### 3.2 Stage Descriptions

**(a) Signal Acquisition**
Raw resting-state EEG is read from `data/raw/*.bdf` using MNE-Python, alongside a participant metadata table (`data/raw/participants.tsv`) containing age, gender, handedness, MMSE, NAART, and disease duration.

**(b) Preprocessing**
Implemented in `src/feature_builder.py::preprocess()`:
- Band-pass filter, 1–40 Hz
- Notch filter at 50 Hz (line-noise removal)
- Average re-referencing

**(c) Feature Encoding**
Twelve base spectral-domain features per recording: mean band power in delta (1–4 Hz), theta (4–8 Hz), alpha (8–12 Hz), beta (12–30 Hz); derived ratios (delta/theta, alpha/theta, beta/alpha); and cross-band statistics (mean, standard deviation, variance, max, min). These are merged with up to seven metadata fields to form the final feature matrix.

**(d) RL Agent — State, Action, Reward**
Defined in `src/rl_environment.py::EEGEnvironment`, a `gymnasium.Env` subclass:
- **State space:** `Box(-∞, ∞, shape=(n_features,))` — the normalized (zero-mean, unit-variance) feature vector, with missing metadata median-imputed before normalization.
- **Action space:** `Discrete(2)` — `0 = Healthy Control`, `1 = Parkinson's Disease`.
- **Reward:** `+1.0` for a correct classification, `−1.0` for an incorrect one, issued at every step.
- **Episode:** terminates once every sample in the current data split has been visited exactly once (one full pass = one episode).

![RL Agent Training Loop](path/to/training_loop.png)
*Figure 2 — The agent–environment interaction loop: `reset()` → `select_action()` → `env.step()` → `update()`, repeated until the episode terminates, then aggregated across `num_episodes`.*

**(e) Policy Optimization**
Three algorithms, all built on a shared `RLAgent` abstract base class (`src/rl_agent.py`) that standardizes `select_action`, `update`, `save_model`, and `load_model`:

| Algorithm | File | Core Mechanism |
|---|---|---|
| **DQN** | `src/rl_agents/dqn_agent.py` | Experience replay buffer + target network, ε-greedy exploration, hard/Polyak target updates |
| **PPO** | `src/rl_agents/ppo_agent.py` | Actor–critic with clipped surrogate objective and Generalized Advantage Estimation (GAE) |
| **A3C** | `src/rl_agents/a3c_agent.py` | Asynchronous parallel workers with a shared `SharedAdam` optimizer and n-step returns |

**(f) Evaluation**
`src/rl_evaluation.py::evaluate_rl_agent()` runs a trained agent greedily (`explore=False`) over the held-out test split and computes accuracy, precision, recall, F1, ROC-AUC, and the confusion matrix — the same metric set used for the supervised baselines, enabling direct comparison.

![Performance Comparison Graph](path/to/performance.png)
*Figure 3 — Planned comparison of test-set accuracy, F1, and training time across the four supervised baselines and three RL agents.*

---

## 4. Implementation Details

### 4.1 Repository Structure (verified, `feature/rl_integration` branch)

```
eeg/
├── main.py                      # Orchestrates the full pipeline (supervised + optional RL stage)
├── requirements.txt
├── pytest.ini
├── src/
│   ├── config.py                 # Paths, EEG band definitions, RL_CONFIG hyperparameters
│   ├── dataset_builder.py        # Metadata ingestion
│   ├── feature_builder.py        # .bdf preprocessing + spectral feature extraction
│   ├── merge_dataset.py          # Joins EEG features with metadata
│   ├── eda.py                    # Exploratory data analysis
│   ├── visualization.py          # Dataset/model visualizations
│   ├── train.py                  # Supervised baseline training
│   ├── evaluate.py               # Monte Carlo validation of supervised models
│   ├── rl_agent.py               # Abstract RLAgent base class + build_mlp / polyak_update helpers
│   ├── rl_environment.py         # EEGEnvironment (Gymnasium-compatible)
│   ├── rl_agents/
│   │   ├── dqn_agent.py          # DQNAgent
│   │   ├── ppo_agent.py          # PPOAgent
│   │   └── a3c_agent.py          # A3CAgent
│   ├── rl_train.py               # RL pipeline entry point (invoked by main.py when RL_ENABLED=True)
│   ├── rl_training.py            # create_agent / _train_single_agent / train_rl_agents orchestration
│   ├── rl_evaluation.py          # evaluate_rl_agent() — accuracy, F1, ROC-AUC, confusion matrix
│   ├── rl_benchmarking.py        # measure_training_time / log_gpu_utilization / RL-vs-supervised timing
│   ├── rl_visualization.py       # RL-specific plots (training curves, confusion matrices)
│   └── rl_utils.py               # Checkpointing, metadata, seeding utilities
├── tests/
│   ├── test_rl_environment.py
│   ├── test_rl_agents.py
│   ├── test_rl_training.py
│   └── test_rl_config.py
├── data/
│   ├── raw/                      # *.bdf recordings + participants.tsv
│   └── processed/                # metadata.csv, eeg_features.csv, final_dataset.csv
└── outputs/
    ├── plots/ (+ plots/rl/)
    ├── models/ (+ models/rl/)
    ├── logs/
    └── tensorboard/rl/
```

### 4.2 Key Modules and Functions

- **`EEGEnvironment` (`rl_environment.py`)** — wraps the feature matrix `X` and label vector `y` as a Gymnasium environment; handles per-column median imputation and `StandardScaler`-based normalization internally, with an epsilon guard against zero-variance features.
- **`RLAgent.train(env, num_episodes)` (`rl_agent.py`)** — a generic episode loop (`reset → select_action → step → update`) shared by DQN and PPO; `A3CAgent` overrides this method to launch parallel worker processes instead.
- **`create_agent()` / `train_rl_agents()` (`rl_training.py`)** — the orchestration layer that instantiates the requested agent class from `RL_CONFIG`, runs training, checkpoints periodically (`checkpoint_freq`), and returns a results dictionary keyed by algorithm.
- **`evaluate_rl_agent()` (`rl_evaluation.py`)** — runs a trained agent in greedy mode over the test split and returns a standard classification-metrics dictionary directly comparable to the supervised `evaluate.py` output.
- **`measure_training_time()` / `log_gpu_utilization()` (`rl_benchmarking.py`)** — wall-clock and (optional) GPU utilization instrumentation used to compare RL training cost against the supervised baselines.

### 4.3 Integration with the Existing Supervised Pipeline

The RL module is designed as an **additive, toggleable stage**, not a replacement:

```python
# src/config.py
RL_CONFIG = {
    "RL_ENABLED": False,   # set True to append RL training to the pipeline
    "num_episodes": 1000,
    "checkpoint_freq": 100,
    ...
}
```

When `RL_ENABLED = True`, `main.py` appends `src/rl_train.py` (RL Agent Training) as a final stage after the existing supervised steps (metadata build → feature build → merge → EDA → visualization → train → evaluate). When `False`, the pipeline runs identically to the original supervised-only workflow. Both pathways consume the same `final_dataset.csv` and the same 20-feature schema, ensuring the state representation seen by RL agents is directly comparable to the input used by the supervised classifiers.

---

## 5. Results & Discussion

### 5.1 Baseline for Comparison

The supervised baseline pipeline (original author: Hitansh Purohit — [`hitanshpurohit3-cmd/eeg`](https://github.com/hitanshpurohit3-cmd/eeg)) trains four classical models on the same 20-feature schema: **Gradient Boosting**, **SVM (linear kernel)**, **Logistic Regression**, and **Ridge Classifier**, evaluated via an 80/20 train-test split with 20-run Monte Carlo resampling and audited automatically for overfitting, underfitting, high variance, low precision/recall, and weak class separation.

### 5.2 Current Status of RL Results

At the time of writing, the `feature/rl_integration` branch contains a **complete, unit-tested implementation** of the RL training and evaluation machinery (see `tests/test_rl_agents.py`, `tests/test_rl_environment.py`, `tests/test_rl_training.py`), but the `outputs/models/rl/` and `outputs/plots/rl/` directories are placeholders (no populated checkpoints, history files, or comparison CSVs were present in the reviewed branch snapshot). **No end-to-end DQN/PPO/A3C training run has yet been executed and logged**, so no accuracy, convergence, or training-time figures can be reported here without risking fabrication.

The pipeline is built to produce, once `RL_ENABLED = True` and a full run completes:

| Artifact | Path | Content |
|---|---|---|
| Per-agent training history | `outputs/models/rl/*_history.json` | Episode rewards, accuracies, losses |
| Model checkpoints | `outputs/models/rl/*.pth` | Periodic + final weights |
| RL vs. supervised comparison table | `outputs/models/rl_vs_supervised_comparison.csv` | Accuracy, F1, ROC-AUC, training time, side-by-side with the four supervised baselines |
| Training curves & confusion matrices | `outputs/plots/rl/` | Per-agent diagnostics |
| TensorBoard logs | `outputs/tensorboard/rl/` | Scalar tracking during training |

![Performance Comparison Graph](path/to/performance.png)
*Figure 4 — Template for the accuracy/F1/training-time comparison to be populated once `outputs/models/rl_vs_supervised_comparison.csv` is generated from an actual run.*

### 5.3 Research Questions Under Investigation

As stated in the codebase documentation, this PoC is designed to answer:

1. Can RL agents (DQN, PPO, A3C) match supervised baseline accuracy on binary PD vs. HC classification from EEG-derived features?
2. What are the convergence characteristics (episodes to stability) of each RL algorithm on this dataset?
3. How does RL training time and run-to-run stability compare against Gradient Boosting, SVM, Logistic Regression, and Ridge Classification?

These remain **open questions** pending an executed benchmarking run; this document intentionally does not assert an answer in advance of that evidence.

---

## 6. Proof-of-Concept Status

**This project is an explicit Proof of Concept (PoC), not a validated research system.**

- The RL integration is an **exploratory extension** layered onto an existing supervised EEG classification pipeline, intended to inform whether RL is worth pursuing further for biomedical EEG classification — not to demonstrate a finished, benchmarked result.
- Code-level unit tests exist for the environment, agents, and training orchestration, but **full-scale training and quantitative benchmarking against the supervised baselines have not yet been completed and logged** in this branch.
- The dataset is a single resting-state EEG cohort with a comparatively small number of participants; no claims of generalization beyond this cohort are made or implied.
- The "season cohort proxy" metadata feature (used because true acquisition dates were unavailable) is an exploratory covariate, not a validated temporal signal — carried over unchanged from the supervised baseline.
- Reward shaping is currently limited to a simple ±1 correctness signal; more clinically-informed reward functions (e.g., asymmetric penalties for false negatives) have not yet been explored.

---

## 7. Future Work

- **Multi-task RL** — extending the action space beyond binary HC/PD to PD subtype or severity-level classification.
- **Transfer learning** — pretraining RL policies on related EEG decoding tasks (e.g., motor imagery, other neurodegenerative cohorts) before fine-tuning on this dataset.
- **Real-time BCI deployment** — moving from offline, batch-episode evaluation to streaming, online-learning inference suitable for live BCI use.
- **Hybrid RL + deep supervised models** — combining a supervised feature encoder (e.g., a CNN/GNN over raw or graph-structured EEG) with an RL decision-making head, rather than RL operating solely on hand-engineered spectral features.
- **Reward shaping for clinical cost-sensitivity** — incorporating asymmetric misclassification costs directly into the reward function.
- **Completion of the benchmarking run** — executing and logging the DQN/PPO/A3C vs. supervised-baseline comparison described in [Section 5](#5-results--discussion), which is the immediate next step for this PoC.

---

## 8. Citation

If referencing this work, please cite:

> R. Trivedi, "EEG Pipeline with Reinforcement Learning – Proof of Concept," 2026.

Building on the original supervised EEG pipeline:

> H. Purohit, "Parkinson's Disease Detection using EEG Signals and Machine Learning," 2026.

---

## 9. Contributors

- **Original supervised EEG pipeline (dataset processing, feature engineering, classical ML models):** Hitansh Purohit — [`hitanshpurohit3-cmd/eeg`](https://github.com/hitanshpurohit3-cmd/eeg)
- **Reinforcement Learning integration & research drafting:** Rakshit Trivedi

---

## 10. Disclaimer

The contents of this repository are **preliminary, exploratory, and have not been clinically validated**. Results — whether from the supervised baseline or the RL extension — are intended for research and educational purposes only and **must not** be used for actual Parkinson's Disease diagnosis, screening, or any other clinical decision-making. Any accuracy or performance figures reported in future updates to this README reflect a single-cohort, offline experimental setting and do not constitute evidence of diagnostic validity or real-world clinical utility.
