# =============================================================================
# Parkinson's Disease EEG Pipeline — Docker Image
# Supervised ML + optional RL integration (set RL_ENABLED=True in config.py)
# =============================================================================

# Python 3.10 slim — stable, well-supported, compatible with all deps
FROM python:3.10-slim

# ── metadata ──────────────────────────────────────────────────────────────────
LABEL maintainer="Hitansh Purohit"
LABEL description="Parkinson's Disease EEG Classification with RL Integration"
LABEL version="1.0.0"

# ── system dependencies ───────────────────────────────────────────────────────
# libgomp1      : OpenMP — required by scikit-learn, numpy, torch
# libglib2.0-0  : GLib — required by MNE
# libsm6        : X11 session manager — required by matplotlib backend
# libxext6      : X11 extensions — required by matplotlib backend
# libxrender1   : X Rendering Extension — required by matplotlib
# libgl1        : OpenGL — required by some MNE operations
# build-essential: needed to compile any C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy requirements first — Docker layer caching means pip only re-runs
# when requirements.txt changes, not on every source code change.
COPY requirements.txt .

# Upgrade pip then install all deps.
# torch CPU-only wheel is used here; swap the index-url for a CUDA build
# if a GPU is available on the host.
RUN pip install --upgrade pip --no-cache-dir && \
    pip install --no-cache-dir \
        torch>=2.0.0 \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# ── copy project source ───────────────────────────────────────────────────────
COPY . .

# ── create all required output directories ────────────────────────────────────
RUN mkdir -p \
    outputs/models/rl \
    outputs/plots/rl \
    outputs/logs \
    outputs/tensorboard/rl \
    data/raw \
    data/processed

# ── Python environment ────────────────────────────────────────────────────────
# Add src/ to PYTHONPATH so all modules are importable without pip install
ENV PYTHONPATH="/app:/app/src"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
# Use non-interactive matplotlib backend — no display needed in container
ENV MPLBACKEND=Agg

# ── expose a volume for outputs ───────────────────────────────────────────────
# Mount host directory at /app/outputs to persist plots and models.
# Example:
#   docker run -v "$(pwd)/outputs:/app/outputs" eeg-rl
VOLUME ["/app/outputs", "/app/data"]

# ── default command ───────────────────────────────────────────────────────────
# Runs the full supervised pipeline by default.
# Override for RL training:
#   docker run eeg-rl python src/rl_train.py
# Override for tests:
#   docker run eeg-rl pytest tests/ -m "not slow" -v
CMD ["python", "main.py"]
