# End-to-End Research Workflows

This document illustrates the operational execution workflows for data preparation, benchmark comparison, RL training, and explainability analysis.

---

## 1. Raw BIDS EEG Pipeline Workflow (`main.py`)

```mermaid
sequenceDiagram
    participant User
    participant Main as main.py
    participant Meta as dataset_builder.py
    participant Feat as feature_builder.py
    participant Merge as merge_dataset.py
    participant Train as train.py / evaluate.py
    participant RL as rl_train.py

    User->>Main: python main.py
    Main->>Meta: Parse participants.tsv -> metadata.csv
    Main->>Feat: Preprocess .bdf + Welch PSD -> eeg_features.csv
    Main->>Merge: Inner join + label agreement -> final_dataset.csv
    Main->>Train: Fit leakage-free sklearn Pipelines + 20x Monte Carlo CV
    opt RL_ENABLED = True
        Main->>RL: Train DQN / PPO / A2C on EEGEnvironment
        RL-->>Main: Checkpoints, TensorBoard, CSVs, Comparison Table
    end
```

---

## 2. Config-Driven Experiment Workflow (`experiments/run_experiment.py`)

```mermaid
flowchart LR
    YAML["configs/*.yaml"] --> LOAD["load_experiment_config()"]
    LOAD --> SEED["set_random_seeds(seed)"]
    SEED --> DATA["Load processed_csv OR<br/>Generate Synthetic EEG Cohort"]
    DATA --> RUN["Train Classical ML + Deep EEG + RL"]
    RUN --> LOG["ExperimentTracker<br/>metrics.csv + TensorBoard + checkpoints/"]
    LOG --> SUM["summary.json"]
```

---

## 3. RL Contextual-Bandit Interaction Loop

```mermaid
flowchart TD
    RST["env.reset() -> shuffled order, state s_0"] --> ACT["agent.select_action(s_t, explore=True)"]
    ACT --> STEP["env.step(a_t) -> (s_{t+1}, r_t, terminated, info)"]
    STEP --> UPD["agent.update(s_t, a_t, r_t, s_{t+1}, done)"]
    UPD -->|"bandit_mode=True"| TGT["Immediate target y_t = r_t<br/>(no cross-subject bootstrap)"]
    UPD -->|"not done"| ACT
    UPD -->|"done"| LOG["Log episode reward, accuracy, loss -> CSV & TensorBoard"]
```
