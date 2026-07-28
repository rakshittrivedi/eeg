# Parkinson's Disease Detection using EEG Signals and Machine Learning

## Overview

This project develops a complete machine learning pipeline for Parkinson's Disease (PD) detection using resting-state EEG recordings and participant metadata.

The pipeline automatically:

* Preprocesses raw EEG recordings (.bdf)
* Extracts EEG frequency-domain features
* Generates participant metadata
* Creates a merged research dataset
* Trains multiple machine learning models
* Performs Monte Carlo validation
* Detects overfitting and underfitting
* Produces research-grade visualizations
* Saves trained models and evaluation reports

The objective is to investigate whether EEG biomarkers combined with demographic and cognitive information can help distinguish Parkinson's Disease patients from Healthy Controls.

---

## Dataset

### EEG Dataset

The project uses EEG recordings stored as:

```text
data/raw/*.bdf
```

Each EEG file belongs to either:

* Healthy Control (HC)
* Parkinson's Disease (PD)

### Metadata

Participant metadata is stored in:

```text
data/raw/participants.tsv
```

Metadata includes:

| Feature          | Description                   |
| ---------------- | ----------------------------- |
| age              | Participant age               |
| gender           | Male/Female                   |
| hand             | Handedness                    |
| MMSE             | Mini Mental State Examination |
| NAART            | National Adult Reading Test   |
| disease_duration | Years since diagnosis         |
| rl_deficits      | Motor deficit information     |
| notes            | Clinical notes                |

---

## Project Structure

```text
eeg/

│
├── data/
│   ├── raw/
│   │   ├── participants.tsv
│   │   └── *.bdf
│   │
│   └── processed/
│       ├── metadata.csv
│       ├── eeg_features.csv
│       └── final_dataset.csv
│
├── outputs/
│   ├── plots/
│   └── models/
│
├── src/
│   ├── config.py
│   ├── dataset_builder.py
│   ├── feature_builder.py
│   ├── merge_dataset.py
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualization.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## EEG Feature Engineering

### Frequency Band Features

| Feature | Frequency Range |
| ------- | --------------- |
| Delta   | 1–4 Hz          |
| Theta   | 4–8 Hz          |
| Alpha   | 8–12 Hz         |
| Beta    | 12–30 Hz        |

### Derived Band Ratios

* Delta / Theta Ratio
* Alpha / Theta Ratio
* Beta / Alpha Ratio

### Statistical Features

* Mean
* Standard Deviation
* Variance
* Maximum
* Minimum

### Total EEG Features

```text
12 EEG Features
```

---

## Metadata Features

The final dataset additionally includes:

* Age
* Gender
* Handedness
* MMSE
* NAART
* Disease Duration
* Season Cohort Proxy

---

## Season Cohort Proxy

Because acquisition dates were not available in the original dataset, a season cohort proxy is generated from participant ordering.

The proxy creates temporal cohort groups:

```text
Winter
Spring
Summer
Autumn
```

This feature is included as an exploratory temporal covariate and does not represent true collection dates.

---

## Machine Learning Models

The following classifiers are trained:

### Random Forest

```python
RandomForestClassifier
```

### Support Vector Machine

```python
SVC
```

### Logistic Regression

```python
LogisticRegression
```

### K-Nearest Neighbors

```python
KNeighborsClassifier
```

---

## Validation Strategy

### Train/Test Split

```text
80% Training
20% Testing
```

### Monte Carlo Validation

```text
20 Random Resampling Runs
```

Metrics collected:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

---

## Automatic Model Auditing

The evaluation engine automatically flags:

### Overfitting

Large train-test accuracy gap.

### Underfitting

Low train and test performance.

### High Variance

Unstable Monte Carlo performance.

### Low Precision

Excessive false positives.

### Low Recall

Excessive false negatives.

### Weak Class Separation

Poor ROC-AUC performance.

---

## Visualizations

The pipeline automatically generates:

### Dataset Analysis

* Label Distribution
* Gender Distribution
* Season Distribution
* Age Histogram
* MMSE Histogram
* NAART Histogram
* Disease Duration Histogram
* EEG Band Histograms
* Correlation Heatmap
* Pairplot
* PCA Projection

### EEG Feature Analysis

* Boxplots
* Violin Plots
* Distribution Curves

### Model Analysis

* Training Accuracy
* Testing Accuracy
* Generalization Gap
* Monte Carlo Comparison

All plots are saved to:

```text
outputs/plots/
```

---

## Running the Pipeline

### Step 1

Create environment:

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

---

### Step 2

Install dependencies:

```bash
pip install -r requirements.txt
```

---

### Step 3

Run complete pipeline:

```bash
python main.py
```

---

## Outputs

### Processed Data

```text
data/processed/
```

### Trained Models

```text
outputs/models/
```

### Evaluation Reports

```text
outputs/models/monte_carlo_results.csv
```

```text
outputs/models/model_comparison.csv
```

### Visualizations

```text
outputs/plots/
```

---

## Research Goal

This project explores whether EEG-derived biomarkers combined with cognitive and demographic variables can provide useful predictive signals for Parkinson's Disease classification.

The pipeline is designed as a reproducible machine learning workflow suitable for:

* Biomedical Signal Processing
* EEG Analytics
* Machine Learning Research
* Healthcare AI Projects
* Portfolio Demonstrations

---

## Author

Hitansh Purohit

Machine Learning • AI Engineering • Biomedical Signal Processing

---

## Reinforcement Learning Integration — Proof of Concept

This project includes an optional RL module that trains **DQN**, **PPO**, and **A3C** agents on the same EEG feature space used by supervised models, enabling direct comparison of adaptive RL learning vs classical classifiers.

### Research Questions

- Can RL agents match supervised baseline accuracy on binary PD vs HC classification?
- What are the convergence characteristics (episodes to stability) for each algorithm?
- How do training time and stability compare to Gradient Boosting, SVM, Logistic Regression, and Ridge?

This phase is **exploratory** — results inform whether RL is worth pursuing for biomedical EEG classification in future work.

### Enable / Disable RL Training

In `src/config.py`:

```python
RL_CONFIG = {
    "RL_ENABLED": False,  # set True to run RL after supervised training
    ...
}
```

When `RL_ENABLED=False`, the pipeline runs identically to the supervised-only workflow and does not require running `src/rl_train.py`.

### RL Architecture Summary

**State space:** Normalized EEG features (12 base + optional metadata), with median imputation for missing values.

**Action space:** `Discrete(2)` — 0 = Healthy Control, 1 = Parkinson's Disease.

**Reward:** $R = +1$ if correct, $R = -1$ if incorrect. Optional F1-normalized episode reward: $\text{reward} = 2 \cdot F1 - 1$.

**DQN:** $L(\theta) = \mathbb{E}[(r + \gamma \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta))^2]$

**PPO:** $L^{CLIP}(\theta) = \mathbb{E}[\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t)]$

**A3C:** Parallel workers with n-step returns $R_t = \sum_{i=0}^{k-1} \gamma^i r_{t+i} + \gamma^k V(s_{t+k})$ and entropy-regularized policy loss.

### Default Hyperparameters

| Parameter | DQN | PPO | A3C |
|-----------|-----|-----|-----|
| Learning rate | 0.001 | actor 3e-4, critic 1e-3 | 1e-4 |
| γ | 0.99 | 0.99 | 0.99 |
| Episodes | 1000 | 1000 | 1000 |
| Checkpoint freq | 100 | 100 | 100 |

See `RL_CONFIG` in `src/config.py` for full settings.

### RL Outputs

```text
outputs/models/rl/          # Checkpoints and final .pth models
outputs/models/rl/*_history.json
outputs/models/rl_vs_supervised_comparison.csv
outputs/plots/rl/           # Training curves, confusion matrices, comparison charts
outputs/logs/rl_training.log
outputs/tensorboard/rl/     # TensorBoard event files
```

### Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -m "not slow"
```

Full integration test (all three agents):

```bash
pytest tests/test_rl_training.py -m slow
```

### Hardware

- Minimum 8 GB RAM recommended
- GPU optional (PyTorch falls back to CPU automatically)
- A3C uses multiprocessing; on Windows, training uses the `spawn` start method

### Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: torch` | `pip install torch>=2.0.0` |
| `ModuleNotFoundError: gymnasium` | `pip install gymnasium>=0.29.0` |
| TensorBoard not logging | `pip install tensorboard>=2.14.0` |
| RL slow on CPU | Set `num_episodes` lower in `RL_CONFIG` for PoC runs |

### Future Work

- Multi-task RL (PD subtypes, severity levels)
- Transfer learning from related EEG tasks
- Attention over channels for interpretability
- Real-time BCI / online learning deployment

### Citation

> Parkinson's Disease EEG Classification with Reinforcement Learning – Proof of Concept, Hitansh Purohit, 2026.

Acknowledgement: This RL integration is a proof-of-concept research extension to the supervised EEG classification pipeline.

