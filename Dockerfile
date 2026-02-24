# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Qwen2.5-Omni-3B Audio Pipeline
#
# Builds a self-contained image with all Python deps pre-installed.
# Works on:
#   • Windows (Docker Desktop + WSL2)
#   • Linux   (Docker Engine)
#   • Mac     (Docker Desktop — note: MPS not available inside Docker,
#               falls back to CPU on Mac; use native venv on Mac instead)
#
# CUDA variant (for cloud/GPU): override base image with nvidia/cuda
#
# Usage:
#   docker build -t omni-pipeline .
#   docker run --rm -it \
#     -v $(pwd)/models:/app/models \
#     -v $(pwd)/audio:/app/audio \
#     omni-pipeline python main.py --test-tone
#
# With CUDA GPU:
#   docker run --rm -it --gpus all \
#     -v $(pwd)/models:/app/models \
#     -v $(pwd)/audio:/app/audio \
#     -e OMNI_PROFILE=cuda_prod \
#     omni-pipeline python main.py --test-tone
# ─────────────────────────────────────────────────────────────────────────────

# ── Base: slim Python 3.11 on Debian Bookworm ─────────────────────────────────
FROM python:3.11-slim-bookworm

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    portaudio19-dev \
    git \
    git-lfs \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Copy dependency file first (layer cache — only re-runs if deps change) ────
COPY requirements.txt .

# ── Install Python deps ───────────────────────────────────────────────────────
# CPU-only torch inside Docker (GPU variant: use nvidia base + cu121 wheel)
RUN pip install --no-cache-dir --upgrade pip wheel setuptools && \
    pip install --no-cache-dir \
    torch==2.4.1 torchaudio==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir "numpy>=1.26.0,<2.0.0" && \
    pip install --no-cache-dir \
    "transformers>=4.51.0" \
    accelerate tokenizers safetensors \
    "huggingface_hub>=0.27.0" tiktoken && \
    pip install --no-cache-dir \
    soundfile librosa scipy audioread \
    modelscope \
    qwen-omni-utils

# ── Copy source code ──────────────────────────────────────────────────────────
COPY src/       ./src/
COPY scripts/   ./scripts/
COPY tests/     ./tests/
COPY main.py    .

# ── Create runtime directories ────────────────────────────────────────────────
RUN mkdir -p models audio/input audio/output

# ── Default: run smoke tests (validates env without needing model weights) ─────
CMD ["python", "tests/test_pipeline.py"]
