@echo off
REM ============================================================
REM Install all EEG + RL pipeline dependencies
REM Run this once from the project root: install_deps.bat
REM ============================================================

where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Error: Python not found in PATH.
    exit /b 1
)

echo Creating virtual environment in .venv...
python -m venv .venv
call .venv\Scripts\activate.bat

echo Installing dependencies from requirements.txt...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo.
echo All dependencies installed successfully.
echo Run tests with: .venv\Scripts\python.exe -m pytest tests\ -m "not slow" -v
