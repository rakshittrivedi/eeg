# System Architecture

This document details the modular architecture of the **EEG-RL** research framework across signal processing, classical machine learning, deep EEG neural baselines, reinforcement learning agents, experiment tracking, evaluation, and explainability.

---

## 1. High-Level Component Architecture

```mermaid
flowchart TD
    RAW["Raw EEG (.bdf) + participants.tsv"] --> VAL["src/validation.py<br/>Signal & Schema Checks"]
    VAL --> PREP["src/feature_builder.py<br/>Bandpass 1-40Hz, Conditional Notch,<br/>MAD Bad-Channel Drop, Avg Ref"]
    PREP --> WELCH["Welch PSD Feature Extraction<br/>(Delta, Theta, Alpha, Beta, Ratios, Entropy)"]
    PREP --> EPOCH["Fixed-Length Epoching<br/>(N, C, T) Windows"]

    META["src/dataset_builder.py<br/>Clinical Covariate Encoding"] --> MERGE["src/merge_dataset.py<br/>Strict Label Agreement Join"]
    WELCH --> MERGE

    MERGE --> CLF["Classical ML Pipelines<br/>(GBDT, SVM, LogReg, Ridge)"]
    EPOCH --> DEEP["Deep EEG Baselines<br/>(EEGNet, DeepConvNet, ShallowConvNet)"]
    MERGE --> ENV["src/rl_environment.py<br/>EEGEnvironment (Gymnasium)"]
    ENV --> RL["RL Agents<br/>(DQN, PPO, A2C, A3C)"]

    CLF --> EXP["src/experiment_manager.py<br/>YAML Configs, Seeds, CSV, TensorBoard"]
    DEEP --> EXP
    RL --> EXP

    EXP --> EVAL["evaluation/<br/>Metrics, Confusion Matrices, ROC, Reports"]
    EXP --> XAI["src/explainability.py<br/>SHAP, Permutation, Channel Saliency"]
```

---

## 2. Module Responsibilities

| Layer | Modules | Key Abstractions |
|---|---|---|
| **Configuration** | `src/config.py`, `configs/*.yaml` | `FEATURES` (19 canonical features), `BANDS`, `RL_CONFIG`, YAML schemas |
| **Data & Validation** | `src/dataset_builder.py`, `src/feature_builder.py`, `src/merge_dataset.py`, `src/validation.py` | `preprocess_raw`, `compute_welch_psd`, `extract_epochs`, `validate_merged_dataset` |
| **Classical ML** | `src/train.py`, `src/evaluate.py` | Leakage-free `Pipeline(SimpleImputer, StandardScaler, clf)` + `monte_carlo` |
| **Deep EEG Baselines** | `src/models/eeg_baselines.py` | `EEGNet`, `DeepConvNet`, `ShallowConvNet`, `train_pytorch_classifier` |
| **RL Framework** | `src/rl_agent.py`, `src/rl_environment.py`, `src/rl_agents/{dqn,ppo,a2c,a3c}_agent.py`, `src/rl_training.py`, `src/rl_evaluation.py` | `RLAgent`, `EEGEnvironment`, `DQNAgent`, `PPOAgent`, `A2CAgent`, `A3CAgent` |
| **Experiment System** | `src/experiment_manager.py`, `experiments/run_experiment.py` | `ExperimentTracker`, `run_experiment`, `load_experiment_config` |
| **Evaluation & XAI** | `evaluation/{metrics,report}.py`, `src/explainability.py` | `compute_classification_metrics`, `generate_evaluation_report`, `compute_shap_importance`, `compute_channel_importance` |

---

## 3. Leakage-Free Normalization & Split Design

```mermaid
flowchart LR
    DATA["Subject-Indexed Dataset"] --> SPLIT{"Subject-Grouped or<br/>Stratified Split"}
    SPLIT --> TRAIN["Training Split"]
    SPLIT --> TEST["Held-Out Test Split"]
    TRAIN --> FIT["Fit Median Imputer &<br/>StandardScaler (or Epoch Mean/Std)"]
    FIT --> TR_MODEL["Train Model / RL Agent"]
    FIT -.->|"Frozen Transform Only"| TEST
    TEST --> EVAL["Unbiased Test Evaluation"]
```
