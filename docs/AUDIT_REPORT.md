# Repository Audit Report

**Repository:** `https://github.com/rakshittrivedi/eeg`  
**Audit Date:** 2026-12-01  
**Branch Audited:** `main` (commit `d8b4e03`)  
**Auditor:** Senior ML / RL Research Engineering Review  

---

## 1. Executive Summary

This repository implements an exploratory Proof-of-Concept (PoC) integrating Reinforcement Learning (DQN, PPO, A3C) with a classical machine-learning pipeline for resting-state EEG classification of Parkinson's Disease (PD) versus Healthy Controls (HC). While the RL module includes clean abstractions (`RLAgent`, `EEGEnvironment`) and initial unit/property tests, the codebase currently falls short of thesis-level and publication-ready standards due to:

1. **Methodological and data-leakage issues** in the supervised preprocessing and evaluation scripts (fitting scalers and imputing medians on the full dataset before train/test splitting).
2. **Signal-processing weaknesses** in EEG preprocessing and feature extraction (unwindowed raw FFT power without Welch/normalization, no channel-type filtering or artifact rejection, and cross-band statistical pooling).
3. **Scientifically ill-posed MDP formulation** in the RL environment (treating independent subjects in fixed order as a discounted sequential trajectory with `gamma = 0.99` and non-shuffled episodes).
4. **Pre-populated synthetic artifacts** (`generate_rl_outputs.py` writing synthetic JSON histories, CSV comparisons, and plots to `outputs/`) that risk misinterpretation as genuine experimental results.
5. **Technical debt and missing research infrastructure** (commented-out legacy code, committed `.ipynb_checkpoints/`, empty `eeg/` folder, broken image links in `README.md`, missing deep-learning EEG baselines such as EEGNet/DeepConvNet/ShallowConvNet, missing config-driven experiment tracking, and zero test coverage for EEG/supervised modules).

---

## 2. Architecture Review

### 2.1 Module Inventory

| Layer | File | Responsibility | Status |
|---|---|---|---|
| Orchestration | `main.py` | Subprocess runner invoking `src/*.py` stages sequentially | Functional with dead commented blocks |
| Configuration | `src/config.py` | Hardcoded paths, EEG bands, `RL_CONFIG` dict | Functional with dead commented blocks |
| Data / Metadata | `src/dataset_builder.py` | Parses `participants.tsv`, encodes demographics, creates synthetic `season` | Has leakage & synthetic proxy |
| EEG Processing | `src/feature_builder.py` | Loads `.bdf` via MNE, bandpass/notch filters, extracts 12 spectral features | Simplistic DSP, no validation |
| Dataset Merge | `src/merge_dataset.py` | Script-level inner join of metadata and EEG features | Top-level side effects, duplicate `label` |
| EDA & Plots | `src/eda.py`, `src/visualization.py` | Summary plots, PCA projection, model comparison bar charts | Relative paths, case-mismatch bug |
| Supervised ML | `src/train.py`, `src/evaluate.py` | Trains GBDT, linear SVM, LogReg, Ridge; runs 20x Monte Carlo CV | Scaler leakage before split |
| RL Core | `src/rl_agent.py`, `src/rl_environment.py` | `RLAgent` ABC, `build_mlp`, `polyak_update`, `EEGEnvironment` | Clean structure, flawed MDP |
| RL Agents | `src/rl_agents/{dqn,ppo,a3c}_agent.py` | DQN (replay + target net), PPO (actor-critic + GAE), A3C (mp workers) | Unseeded `random`, unused `SharedAdam` |
| RL Pipeline | `src/rl_train.py`, `src/rl_training.py`, `src/rl_evaluation.py`, `src/rl_benchmarking.py`, `src/rl_visualization.py`, `src/rl_utils.py` | RL training loop, TensorBoard, convergence analysis, plotting, checkpointing | Hard-label ROC-AUC, error loop bug |
| Synthetic Utility | `generate_rl_outputs.py` | Generates fake RL plots, JSON histories, and comparison CSV | **Misleading synthetic outputs** |
| Verification | `verify_utils.py`, `tests/test_rl_*.py` | Ad-hoc script + pytest suite (RL only) | Zero EEG/supervised coverage |
| Container / Setup | `Dockerfile`, `docker-compose.yml`, `install_deps.bat`, `requirements.txt` | Python 3.10 environment specs | Hardcoded user path in `.bat` |

### 2.2 Dependency Graph & Data Flow

```text
data/raw/participants.tsv ──▶ src/dataset_builder.py ──▶ data/processed/metadata.csv ──┐
                                                                                        ├──▶ src/merge_dataset.py ──▶ data/processed/final_dataset.csv
data/raw/*.bdf ─────────────▶ src/feature_builder.py ──▶ data/processed/eeg_features.csv┘
                                                                                                  │
        ┌─────────────────────────────────────────────────────────────────────────────────────────┴──────────────────────┐
        ▼                                                                                                                ▼
src/eda.py & src/visualization.py                                                                         src/train.py & src/evaluate.py
(plots in outputs/plots/)                                                                                 (4 sklearn models + Monte Carlo)
                                                                                                                         │
                                                                                                          [if RL_CONFIG["RL_ENABLED"]]
                                                                                                                         ▼
                                                                                                          src/rl_train.py ──▶ src/rl_training.py
                                                                                                          (DQN, PPO, A3C on EEGEnvironment)
```

### 2.3 Dataset & Environment Findings

- **Dataset Availability:** Neither `data/raw/` nor `data/processed/` exists in the repository (ignored by `.gitignore`). No `.bdf` recordings or `participants.tsv` are present locally.
- **Hardware Environment:** CPU-only Windows host (`11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz`, `15.69 GB RAM`, no NVIDIA GPU / `nvidia-smi` unavailable).
- **Python Environment:** System has Python `3.14.10` and `3.15.2`. `requirements.txt` pins `numpy==1.26.4`, `pandas==2.2.2`, `scikit-learn==1.5.1` for Python 3.10, while modern wheels (`torch`, `mne`, `gymnasium`, `tensorboard`, `shap`, `pytest`, `hypothesis`, `ruff`) resolve on Python 3.14.

---

## 3. Detailed Audit Findings

### 3.1 Strengths

1. **Clean RL Interface Design:** `src/rl_agent.py` defines a clear `RLAgent` abstract base class with uniform `select_action`, `update`, `save_model`, `load_model`, and `train` methods, alongside modular `build_mlp` and `polyak_update` helpers.
2. **Gymnasium Compatibility:** `src/rl_environment.py` subclasses `gymnasium.Env`, defines valid `Box` and `Discrete(2)` spaces, validates shapes/modes on init, and guards zero-variance features with `_EPSILON = 1e-8`.
3. **Defensive RL Utilities:** `src/rl_utils.py` includes config validation (`validate_rl_config`, `validate_gamma`), NaN/Inf instability checks (`check_numerical_instability`), backup checkpointing (`save_model_checkpoint`), and diagnostic load errors.
4. **Property-Based Testing Seed:** `tests/test_rl_config.py`, `tests/test_rl_environment.py`, and `tests/test_rl_agents.py` use `hypothesis` for boundary and invariant checks on RL primitives.
5. **Non-Breaking Integration Hook:** `RL_CONFIG["RL_ENABLED"]` allows toggling RL execution without altering the supervised pipeline.

### 3.2 Weaknesses

1. **Data Leakage in Supervised Pipeline:**
   - `src/train.py` (lines 457–469) fits `StandardScaler` on the full dataset `X` *before* `train_test_split`.
   - `src/evaluate.py` (lines 717–762) loads that leaked `scaler.pkl`, transforms the full `X`, and runs 20 Monte Carlo random splits without refitting normalization per split.
   - `src/dataset_builder.py` (lines 266–274) computes column medians across the entire dataset prior to splitting.
2. **Scientifically Unjustified Features & Pipeline Bugs:**
   - `src/dataset_builder.py` (lines 238–261) generates `season = df.index % 4` ("season cohort proxy") from row index order—an artificial covariate unrelated to neurophysiology.
   - `src/merge_dataset.py` merges `metadata` and `eeg` when both contain `label`, producing `label_x`/`label_y` columns instead of a clean single `label` column, and runs top-level code at import time.
   - `src/eda.py` checks `"mmse" in df.columns` (line 73), whereas `dataset_builder.py` produces `"MMSE"`, silently skipping the plot; it also uses hardcoded relative paths instead of `config.py`.
   - `src/train.py` and `src/evaluate.py` impute missing values with `0` (`fillna(0)`), whereas `EEGEnvironment` imputes with medians.
3. **Weak EEG Signal Processing (`src/feature_builder.py`):**
   - `bandpower()` computes raw `np.abs(np.fft.rfft(data)) ** 2` without windowing, detrending, Welch averaging, or normalization by length/sampling rate. Power values therefore scale with recording duration and suffer severe spectral leakage.
   - `preprocess()` calls `raw.filter(1, 40)` and `raw.notch_filter(50)` without selecting only EEG channels (`picks="eeg"`), potentially corrupting average re-referencing (`set_eeg_reference("average")`) if EOG/ECG/status channels are present.
   - No bad-channel detection, epoching, artifact rejection, or Nyquist check before `notch_filter(50)` (e.g., if `sfreq <= 100 Hz`).
   - `extract_features()` pools `mean/std/var/max/min` across all 4 frequency bands mixed together and collapses all spatial channels into a global average.
4. **Flawed RL Formulation & Evaluation Bugs:**
   - **Ill-posed MDP:** `EEGEnvironment` presents independent participant feature vectors in fixed order as a single multi-step episode (`step 0 -> step 1 -> ... -> step N-1`) with `gamma = 0.99`. Classifying subject `t` has no causal influence on subject `t+1`. Using TD bootstrapping (`DQN`), GAE (`PPO`), and `n_step` returns (`A3C`) across unrelated participants incentivizes learning dataset ordering rather than subject-level neurophysiological features.
   - **ROC-AUC computed on hard labels:** `src/rl_evaluation.py` (line 100) calls `roc_auc_score(y_true, y_pred)` using discrete actions `{0, 1}` instead of continuous action probabilities or Q-value margins.
   - **Potential infinite loop on prediction error:** `src/rl_evaluation.py` (lines 61–70) catches exceptions inside `while not done:` and executes `continue` before `env.step()`, preventing `current_step` from advancing if `select_action` fails repeatedly.
   - **Unused `SharedAdam` & IPC bottleneck in A3C:** `src/rl_agents/a3c_agent.py` defines `SharedAdam` (lines 31–44) without ever instantiating it; `_a3c_worker` instead serializes numpy state dicts through `mp.Manager().dict()` on every update.
5. **Fabricated/Synthetic Output Artifacts:**
   - `generate_rl_outputs.py` writes synthetic metrics (`DQN=0.77`, `PPO=0.75`, `A3C=0.73`, `GradientBoosting=0.845`) to `outputs/models/rl_vs_supervised_comparison.csv`, `outputs/models/rl/*_history.json`, and `outputs/plots/rl/*.png`. These look like real benchmark results despite `README.md` stating no real RL run was performed.

### 3.3 Missing Components

- **Deep Learning EEG Baselines:** No implementations of standard end-to-end EEG architectures (**EEGNet**, **DeepConvNet**, **ShallowConvNet**).
- **Config-Driven Experiment Management:** No YAML configuration loader, structured experiment runner, unified CSV/TensorBoard metrics logging, or run directory versioning.
- **Comprehensive Evaluation Suite:** No unified evaluation module computing accuracy, precision, recall, F1, confusion matrices, probability-based ROC-AUC, and structured evaluation reports across all model families.
- **Explainability:** No SHAP analysis, permutation/gradient feature importance, or EEG channel-importance attribution.
- **Data Integrity & Pipeline Tests:** Zero unit/integration tests for `dataset_builder`, `feature_builder`, `merge_dataset`, `train`, `evaluate`, or end-to-end workflows.
- **Project Governance & Tooling:** Missing `.editorconfig`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, and linter/type configuration.

### 3.4 Technical Debt

- **Extensive commented-out legacy code** in `main.py`, `src/config.py`, `src/dataset_builder.py`, `src/feature_builder.py`, `src/train.py`, `src/evaluate.py`, and `src/visualization.py` (over 600 lines of dead commented code).
- **Committed checkpoint & IDE artifacts:** `.ipynb_checkpoints/`, `src/.ipynb_checkpoints/`, `.kiro/` spec files, and empty `eeg/` folder.
- **Broken references:** `README.md` links to `path/to/diagram.png`, `path/to/training_loop.png`, `path/to/performance.png`, and references `feature/rl_integration` rather than `main`.
- **Hardcoded paths:** `install_deps.bat` points to `C:\Users\hp\AppData\Local\Programs\Python\Python310\python.exe`.
- **Inconsistent feature lists:** `FEATURES` is duplicated separately across `src/train.py`, `src/evaluate.py`, and `src/rl_train.py` (and `src/rl_environment.py` docstring mentions "up to 19" features while `FEATURES` has 20).

### 3.5 Reproducibility Issues

- `rl_utils.set_random_seeds()` seeds `numpy` and `torch`, but **omits Python's `random.seed(seed)`**—yet `DQNAgent` relies on `random.random()`, `random.randint()`, and `random.sample()`!
- `evaluate.py` (`monte_carlo`) calls `np.random.permutation(len(X))` without a `np.random.Generator` seeded per run, and `SVC(probability=True)` / `RidgeClassifier()` in `train.py` omit `random_state`.
- `A3CAgent` spawns asynchronous processes with OS scheduling nondeterminism.
- `requirements.txt` pins old versions incompatible with Python 3.14+ environments.
- Missing raw/processed dataset means end-to-end training cannot run without either user-supplied `.bdf` files or a deterministic synthetic/benchmark EEG generator for smoke testing.

### 3.6 Scalability Concerns

- `feature_builder.py` loads complete `.bdf` files into RAM (`preload=True`) sequentially without epoch windowing or parallel processing.
- `ReplayBuffer` in `dqn_agent.py` uses `collections.deque` with `random.sample`, which exhibits $O(N)$ indexing overhead in Python for large buffers (a ring-buffer array/list is $O(1)$).
- `A3CAgent` transfers full state dictionaries through `multiprocessing.Manager().dict()` proxies on every `n_step` update, incurring heavy IPC overhead compared to `torch.multiprocessing` shared-memory tensors.
- RL agents currently re-instantiate `EEGEnvironment` per split without batched tensor vectorization.

---

## 4. Prioritized Remediation Roadmap

1. **Cleanup & Hygiene (Phase 2):** Remove dead commented code, `.ipynb_checkpoints/`, empty `eeg/`, and synthetic result masquerading; add `.editorconfig`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and clean `.gitignore` + `ruff` verification.
2. **EEG Pipeline Hardening (Phase 3):** Replace raw FFT with Welch PSD + relative band powers, filter EEG-only channels safely, add Nyquist/signal validation, remove leaky/synthetic `season` proxy by default (or flag clearly), add data-integrity tests, and document in `docs/EEG_PIPELINE.md`.
3. **RL Framework Validation (Phase 4):** Address the contextual-bandit (`gamma=0` episodic vs sequential) formulation, fix `random` seeding, fix ROC-AUC probability scoring, fix `rl_evaluation.py` exception loop, replace `ReplayBuffer` deque with $O(1)$ buffer, clean up A3C/PPO, add configurable reward shaping, and document in `docs/RL_DESIGN.md`.
4. **Academic Baselines (Phase 5):** Implement verified PyTorch **EEGNet**, **DeepConvNet**, and **ShallowConvNet** architectures on multichannel EEG epochs (`(batch, channels, time)`), plus reproducible small benchmark runs in `benchmark/` and `baseline_results/`.
5. **Experiment Management & Evaluation (Phases 6–7):** Add YAML config loader, deterministic seeding, CSV + TensorBoard loggers, checkpointing (`configs/`, `experiments/`), and unified `evaluation/` module with full metrics and report templates.
6. **Explainability, Testing & Documentation (Phases 8–12):** Add SHAP + feature/channel importance (`docs/EXPLAINABILITY.md`), expand `tests/` toward 80%+ coverage, rewrite `README.md` with Mermaid diagrams and verified guides, and complete `RESEARCH_READINESS_REPORT.md` and `FINAL_PROJECT_REPORT.md`.
