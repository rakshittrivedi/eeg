# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `src/validation.py`: Data integrity checks for MNE Raw signals, metadata bounds, spectral features, and label agreement across merged datasets.
- `tests/test_eeg_pipeline.py`: Unit and data-integrity tests covering bandpass/notch Nyquist guards, bad-channel detection, epoch extraction, Welch PSD duration invariance, spectral entropy, label mismatch detection, and leakage-free training/CV pipelines.
- `docs/EEG_PIPELINE.md`: Full technical documentation of EEG signal preprocessing, Welch PSD extraction, artefact handling, and leakage prevention.
- `.editorconfig`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `pyproject.toml`.
- `docs/AUDIT_REPORT.md`: Comprehensive repository audit covering architecture, data flow, strengths, weaknesses, technical debt, reproducibility issues, and scalability concerns.
- `CHANGELOG.md`: Running project changelog initialized.
- Consolidated `build_mlp` and `polyak_update` checks into `tests/test_rl_agents.py`.

### Changed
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
