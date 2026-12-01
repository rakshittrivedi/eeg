# Research Readiness Review

**Repository:** `https://github.com/rakshittrivedi/eeg`  
**Repository Owner:** Rakshit Trivedi  
**Review Date:** 2026-12-01  
**Reviewed State:** Post-Phase 10 Hardening (`main` @ `b0a528c`)  

---

## 1. Executive Verdict

The **EEG-RL** framework has transitioned from an unverified Proof-of-Concept containing data leakage, raw FFT scaling bugs, fabricated synthetic outputs, and an ill-posed MDP into a **clean, well-tested, reproducible research codebase** suitable for **academic demonstration, thesis-committee inspection, and research supervision review**.

However, **it is not yet ready for peer-reviewed clinical publication** without one critical empirical prerequisite: executing multi-seed, subject-disjoint (Leave-One-Subject-Out / `GroupKFold`) experiments on a **real clinical Parkinson's Disease EEG dataset**, because no raw `.bdf` recordings are bundled in this workspace.

---

## 2. Dimension Scores (1–10 Scale)

| Dimension | Score | Assessment Summary |
|---|---:|---|
| **Code Quality** | **8.8 / 10** | Modular `src/` layout, typed interfaces, clean `ruff` lint compliance (`0` errors), structured logging, input/schema validation (`src/validation.py`), and `96` passing tests at `88%` coverage. Minor residual legacy script coupling in `src/eda.py` and `A3CAgent` multiprocessing overhead. |
| **Reproducibility** | **8.7 / 10** | Unified seeding across `random`, `numpy`, `torch`, and `cudnn`; YAML config snapshots (`configs/*.yaml`); CSV + TensorBoard tracking; leakage-free `sklearn` `Pipeline` imputation/scaling; and deterministic synthetic benchmark verification. Limited only by external clinical `.bdf` data absence. |
| **Research Contribution** | **6.5 / 10** | Solid methodological engineering (Welch PSD, `EEGNet`/`DeepConvNet`/`ShallowConvNet` baselines, contextual-bandit RL correction, clinical asymmetric reward shaping, SHAP & channel attribution), but core algorithmic novelty over supervised baselines remains unproven on real clinical cohorts. |
| **Maintainability** | **9.0 / 10** | Clear separation of concerns, central `FEATURES` schema, `pyproject.toml`, `.editorconfig`, `CONTRIBUTING.md`, comprehensive architecture/workflow Mermaid docs, and high unit/integration test coverage. |

---

## 3. Detailed Evaluation

### 3.1 Novelty & Scientific Validity
- **Honest Assessment of RL for EEG Classification:** Framing static single-subject EEG classification as a multi-step MDP (`gamma = 0.99`) lacks causal justification because classifying subject $t$ does not affect subject $t+1$. Refactoring the formulation into an explicit **contextual-bandit mode** (`bandit_mode=True`) with shuffled training episodes resolves this flaw while keeping multi-step discounted returns available (`bandit_mode=False`) for future temporally coupled online BCI streams.
- **Where Genuine Research Potential Lies:**
  1. **Clinical Asymmetric Cost-Sensitivity:** Using `reward_config={"mode": "clinical", "fn_penalty": -2.5}` directly optimizes sensitivity-specificity trade-offs for screening applications where false negatives carry higher clinical cost.
  2. **Unified Cross-Paradigm Benchmarking:** Directly comparing hand-crafted Welch spectral features (Classical ML & RL) against end-to-end spatiotemporal CNNs (`EEGNet`, `DeepConvNet`, `ShallowConvNet`) under strict subject-grouped splits.
  3. **Multimodal Interpretability:** Pairing KernelSHAP / permutation importance on spectral/clinical features with gradient saliency and occlusion sensitivity across EEG channels.

### 3.2 Reproducibility
- **Strengths:**
  - `set_random_seeds()` seeds Python `random`, `numpy`, `torch`, and `cudnn.deterministic`.
  - `tests/test_experiment_management.py::test_run_experiment_smoke_is_deterministic` verifies bit-identical evaluation metrics across repeated runs.
  - Train/test normalization leakage in `train.py`, `evaluate.py`, and `rl_evaluation.py` has been eliminated.
- **Gaps:**
  - `A3CAgent` relies on asynchronous OS process scheduling, which remains inherently less deterministic than `DQNAgent`, `PPOAgent`, and `A2CAgent`.
  - Multi-seed confidence intervals (e.g., 5-seed or 10-fold LOSO mean ± std + paired significance tests) are not yet automated in `benchmark/run_benchmarks.py`.

### 3.3 Strengths
1. **End-to-End Scientific Hygiene:** Strict label agreement checks (`src/validation.py`), removal of spurious index-based `season` proxy, Welch PSD replacing duration-dependent raw FFT, and removal of fabricated outputs (`generate_rl_outputs.py`).
2. **Comprehensive Baselines:** Verified implementations of `EEGNet`, `DeepConvNet`, and `ShallowConvNet` alongside Classical ML (`GradientBoosting`, `SVM`, `LogisticRegression`, `RidgeClassifier`) and RL (`DQN`, `PPO`, `A2C`, `A3C`).
3. **Production-Grade Research Tooling:** YAML configs, TensorBoard + CSV tracking, unified `evaluation/` reports, and `src/explainability.py`.

### 3.4 Weaknesses & Remaining Risks
1. **No Real Clinical Data Present Locally:** All executed benchmark numbers in `baseline_results/` come from the synthetic EEG cohort (`benchmark/synthetic_eeg.py`). Clinical claims cannot be made until validated on real PD cohorts.
2. **Cross-Band Summary Features:** The inherited 5 summary statistics (`mean`, `std`, `variance`, `max`, `min` pooled across delta/theta/alpha/beta) remain in `EEG_FEATURES` for backward compatibility, though `extract_extended_features()` adds cleaner relative band powers and spectral entropy.
3. **Tabular RL vs. End-to-End RL:** Current RL agents consume 12–19 tabular features rather than learning representations directly from raw EEG epochs (or an `EEGNet` backbone).

### 3.5 Publication Readiness Assessment

| Target Milestone | Status | Condition / Next Step |
|---|---|---|
| **Academic Code Demonstration** | **Ready** | All pipelines, configs, benchmarks, and explainability visuals run cleanly. |
| **Research Supervision / Thesis Review** | **Ready** | Honest limitations, leakage fixes, and architecture docs are transparent and verifiable. |
| **Workshop / Conference / Journal Submission** | **Not Yet Ready** | Requires: (1) real clinical PD EEG dataset runs (e.g., OpenNeuro `ds002778` / Iowa / UNM), (2) Leave-One-Subject-Out CV across multiple seeds, (3) statistical hypothesis testing (e.g., Wilcoxon / DeLong test), and (4) ablation demonstrating when RL reward shaping outperforms calibrated supervised classifiers. |
