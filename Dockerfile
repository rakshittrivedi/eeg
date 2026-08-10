# =============================================================================
# Parkinson's Disease EEG Pipeline — Docker Image
# Includes supervised ML pipeline + optional RL integration (RL_ENABLED flag)
# =============================================================================

# Use official Python 3.10 slim image (matches local dev environment)
FROM python:3.10-slim

# ── metadata ──────────────────────────────────────────────────────────────────
LABEL maintainer="Hitansh Purohit"
LABEL description="Parkinson's Disease EEG Classification Pipeline with RL Integration"
LABEL version="1.0.0"

# ── system dependencies ───────────────────────────────────────────────────────
# libgomp1  : required by scikit-learn / numpy (OpenMP)
# libglib2-0: required by MNE
# git       : for version tracking inside container
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Upgrade pip, then install all dependencies
# torch is CPU-only by default (no CUDA) to keep image size manageable.
# For GPU support, replace torch line in requirements.txt with the CUDA wheel.
RUN pip install --upgrade pip --no-cache-dir && \
    pip install --no-cache-dir -r requirements.txt

# ── copy project source ───────────────────────────────────────────────────────
COPY . .

# ── create output directories ─────────────────────────────────────────────────
RUN mkdir -p \
    outputs/models/rl \
    outputs/plots/rl \
    outputs/logs \
    outputs/tensorboard/rl \
    data/raw \
    data/processed

# ── environment variables ─────────────────────────────────────────────────────
# Python path so src/ modules are importable without install
ENV PYTHONPATH="/app/src:${PYTHONPATH}"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ── default command ───────────────────────────────────────────────────────────
# Runs the full supervised pipeline.
# To enable RL, set RL_ENABLED=True in src/config.py before building,
# or override at runtime: docker run ... python src/rl_train.py
CMD ["python", "main.py"]
