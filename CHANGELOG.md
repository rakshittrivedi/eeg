# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-01

### Added
- `FINAL_PROJECT_REPORT.md`: Complete end-to-end summary of work completed, commits, files added, tests, benchmarks, limitations, and future work.
- `RESEARCH_READINESS_REPORT.md`: Honest thesis/publication readiness evaluation with rubric scores across code quality, reproducibility, research contribution, and maintainability.
- `docs/ARCHITECTURE.md`, `docs/WORKFLOW.md`, `docs/EXPERIMENT_GUIDE.md`: System architecture Mermaid diagrams, workflow sequence diagrams, and experiment guides.
- `tests/test_integration_and_coverage.py`: Integration, smoke, and edge-case tests across EDA, visualizations, dataset/merge validation, RL utilities, PPO/A2C modes, benchmark runner, explainability runner, and `rl_train`.
- `src/explainability.py` & `docs/EXPLAINABILITY.md`: Model-agnostic SHAP attribution, seeded permutation feature importance, and EEG channel importance (gradient saliency and occlusion sensitivity) with visualizations in `outputs/plots/explainability/`.
- `tests/test_explainability.py`: Unit tests for SHAP, permutation importance, and EEG channel attribution.
- `evaluation/` (`metrics.py`, `report.py`, `EVALUATION_REPORT_TEMPLATE.md`): Unified evaluation metrics (Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1, Confusion Matrix, ROC-AUC), confusion-matrix grids, ROC curve plots, and Markdown report generation.
- `tests/test_evaluation.py`: Unit tests for classification metrics, edge cases, plot generation, and report rendering.
- `configs/` (`default_experiment.yaml`, `rl_clinical_reward.yaml`, `smoke_test.yaml`): YAML experiment configuration templates.
- `src/experiment_manager.py` & `experiments/run_experiment.py`: Config-driven experiment orchestrator with deterministic seeding, frozen config snapshots, CSV scalar logging, TensorBoard tracking, and checkpointing.
- `tests/test_experiment_management.py`: Config validation, tracker artifact, and end-to-end deterministic experiment tests.
- `src/models/eeg_baselines.py` & `src/models/__init__.py`: Implemented academic EEG deep learning baselines (`EEGNet`, `DeepConvNet`, `ShallowConvNet`) with deterministic PyTorch training and evaluation helpers.
- `benchmark/synthetic_eeg.py` & `benchmark/run_benchmarks.py`: Reproducible subject-grouped benchmark runner comparing Deep EEG, Classical ML, and RL models.
- `baseline_results/`: Observed synthetic benchmark comparison artifacts (`benchmark_metrics.csv`, `benchmark_summary.json`, `BENCHMARK_REPORT.md`).
- `tests/test_eeg_baselines.py`: Architecture shape, validation, and smoke-training tests for `EEGNet`, `DeepConvNet`, and `ShallowConvNet`.
- `src/rl_agents/a2c_agent.py`: Synchronous deterministic Advantage Actor-Critic (`A2CAgent`) with entropy regularization and checkpointing.
- `docs/RL_DESIGN.md`: Scientific validation of MDP vs contextual bandit framing, state/action spaces, reward shaping, and agent refinements.
- `src/validation.py`: Data integrity checks for MNE Raw signals, metadata bounds, spectral features, and label agreement across merged datasets.
- `tests/test_eeg_pipeline.py`: Unit and data-integrity tests covering bandpass/notch Nyquist guards, bad-channel detection, epoch extraction, Welch PSD duration invariance, spectral entropy, label mismatch detection, and leakage-free training/CV pipelines.
- `docs/EEG_PIPELINE.md`: Full technical documentation of EEG signal preprocessing, Welch PSD extraction, artefact handling, and leakage prevention.
- `.editorconfig`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `pyproject.toml`.
- `docs/AUDIT_REPORT.md`: Comprehensive repository audit covering architecture, data flow, strengths, weaknesses, technical debt, reproducibility issues, and scalability concerns.
- `CHANGELOG.md`: Running project changelog initialized.
- Consolidated `build_mlp` and `polyak_update` checks into `tests/test_rl_agents.py`.

### Changed
- Enhanced `README.md` with research motivation, repository directory map, canonical 19-feature schema, embedded explainability plots, documentation table, and academic baseline references.
- Updated `requirements.txt` with accurate minimum-compatible version bounds (`PyYAML`, `shap`, `pytest-cov`, `ruff`) and updated `Dockerfile` `PYTHONPATH` for `benchmark/` and `evaluation/` imports.
- Completely rewrote `README.md` with architecture diagrams, installation, dataset guidance, experiment runner docs, verified synthetic benchmark results, citation, and acknowledgements.
- Fixed `setup_rl_file_logger` and `train_rl_agents` in `src/rl_utils.py` and `src/rl_training.py` to close and detach the log `FileHandler` on completion, preventing Windows `PermissionError` file locks.
- Refined `src/rl_environment.py` with shuffled training episodes, `bandit_mode`, configurable `reward_config` (`symmetric`, `clinical`, `balanced`), and shared training `scaler`/`medians` export for test evaluation.
- Improved `DQNAgent` ($O(1)$ ring replay buffer, Polyak soft updates, `bandit_mode`, `predict_proba`), `PPOAgent` (removed `retain_graph=True`, gradient clipping, unbiased KL estimator, `predict_proba`), and `A3CAgent` (removed unused `SharedAdam` dead code, added `predict_proba`).
- Fixed `src/rl_evaluation.py` to compute probability-based ROC-AUC, reuse training normalization statistics, and avoid infinite loops on prediction errors.
- Updated `src/rl_utils.py` and `src/rl_training.py` to seed Python `random` and `cudnn` determinism and write per-episode CSV logs alongside TensorBoard and JSON histories.
- Upgraded `src/feature_builder.py` from unwindowed raw FFT to Welch's averaged periodogram with Hann windowing, trapezoidal integration, EEG-only channel selection, MAD-based bad-channel handling, epoch extraction, and extended spectral descriptors (`relative_bandpower`, `spectral_entropy`).
- Updated `src/dataset_builder.py` and `src/merge_dataset.py` to disable pre-split global median imputation and the synthetic `season` proxy by default, while validating metadata bounds and label agreement.
- Eliminated train-test scaler/imputer data leakage in `src/train.py` and `src/evaluate.py` using `sklearn.pipeline.Pipeline` and seeded `StratifiedShuffleSplit`.
- Removed commented-out legacy code blocks and unused imports across `main.py` and `src/*.py`.
- Centralized canonical `FEATURES` schema in `src/config.py`.
- Wrapped `src/merge_dataset.py` and `src/eda.py` in `if __name__ == "__main__":` guards to eliminate import-time side effects.
- Fixed `src/eda.py` MMSE column lookup case sensitivity (`MMSE` vs `mmse`).
- Updated `install_deps.bat` to create a portable `.venv` instead of using a hardcoded user path.
- Refined `.gitignore` to allow tracked benchmark/evaluation outputs while ignoring datasets, checkpoints, and logs.

### Removed
- Removed `.ipynb_checkpoints/`, `src/.ipynb_checkpoints/`, empty `eeg/`, `pytest.ini` (migrated to `pyproject.toml`), `verify_utils.py`, and `generate_rl_outputs.py` along with synthetic RL output plots/CSVs/JSONs.
- Removed broken `path/to/*.png` image links from `README.md`.
