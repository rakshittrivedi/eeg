@echo off
REM ============================================================
REM Install all EEG + RL pipeline dependencies on Python 3.10
REM Run this once from the project root:  install_deps.bat
REM ============================================================

SET PYTHON=C:\Users\hp\AppData\Local\Programs\Python\Python310\python.exe

echo Installing core scientific stack...
"%PYTHON%" -m pip install "numpy>=1.24.0" "pandas>=2.0.0" "scipy>=1.10.0" "scikit-learn>=1.3.0" "matplotlib>=3.7.0" "seaborn>=0.12.0"

echo Installing EEG signal processing...
"%PYTHON%" -m pip install "mne>=1.4.0"

echo Installing RL dependencies...
"%PYTHON%" -m pip install "torch>=2.0.0" "gymnasium>=0.29.0" "tensorboard>=2.14.0"

echo Installing test dependencies...
"%PYTHON%" -m pip install "pytest>=7.4.0" "hypothesis>=6.98.0"

echo.
echo All dependencies installed successfully.
echo Run tests with:  "%PYTHON%" -m pytest tests\ -m "not slow" -v
