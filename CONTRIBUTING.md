# Contributing to EEG-RL

Thank you for your interest in contributing to the **EEG-RL** research repository.

## Development Workflow

1. **Fork and Branch:** Create a descriptive feature or fix branch from `main` (e.g., `feat/channel-attention`, `fix/welch-psd-scaling`).
2. **Environment Setup:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Coding Standards:**
   - Follow PEP 8 and project formatting rules defined in `.editorconfig` and `pyproject.toml`.
   - Use type annotations and NumPy-style docstrings for public functions and classes.
   - Include structured `logging` rather than bare `print` statements in library modules.
   - Avoid data leakage: all scalers, imputers, and feature selectors must be fit exclusively on training splits.
4. **Testing & Linting:**
   Run the full verification suite before opening a pull request:
   ```bash
   ruff check src tests
   pytest tests/ -v --cov=src
   ```
5. **Scientific Integrity:**
   - Never commit fabricated or synthetic numbers presented as experimental results.
   - Document random seeds, configuration YAML files, and dataset provenance for all benchmark claims.
6. **Commit Messages:**
   Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`).

## Reporting Issues

Please open a GitHub issue with:
- Clear reproduction steps and minimal failing config/input
- Python version, OS, and dependency versions (`pip list`)
- Full traceback or log snippet
