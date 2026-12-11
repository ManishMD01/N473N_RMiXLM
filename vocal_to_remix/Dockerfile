# Vocal-to-Remix Dockerfile
# Multi-stage build for development and production

# =============================================================================
# Base stage: System dependencies
# =============================================================================
FROM nvidia/cuda:12.1-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libsox-dev \
    git \
    curl \
    wget \
    build-essential \
    python3 \
    python3-venv \
    python3-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} appuser && \
    useradd -m -u ${UID} -g ${GID} -s /bin/bash appuser

WORKDIR /app

# =============================================================================
# Development stage: Full environment with dev tools
# =============================================================================
FROM base AS development

USER appuser

# Create virtual environment
RUN python3 -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

# Upgrade pip and install build dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy requirements first for better caching
COPY --chown=appuser:appuser requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
<<<<<<< ours
RUN pip install --no-cache-dir --no-deps xformers==0.0.36 audiocraft==1.3.0
=======
>>>>>>> theirs

# Copy source code
COPY --chown=appuser:appuser . .

# Create data directories
RUN mkdir -p /app/data/raw_remixes /app/data/processed /app/checkpoints

# Default command
CMD ["bash"]

# =============================================================================
# Training stage: Optimized for training
# =============================================================================
FROM base AS training

USER appuser

RUN python3 -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

COPY --chown=appuser:appuser requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
<<<<<<< ours
RUN pip install --no-cache-dir --no-deps xformers==0.0.36 audiocraft==1.3.0
=======
>>>>>>> theirs

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser README.md TRAINING_GUIDE.md ./

RUN mkdir -p /app/data/raw_remixes /app/data/processed /app/checkpoints

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; print('OK')" || exit 1

# Default training command
ENTRYPOINT ["python", "src/3_train.py", "--config", "configs/train_config.yaml"]

# =============================================================================
# Inference stage: Minimal runtime for generation
# =============================================================================
FROM base AS inference

USER appuser

RUN python3 -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

COPY --chown=appuser:appuser requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
<<<<<<< ours
RUN pip install --no-cache-dir --no-deps xformers==0.0.36 audiocraft==1.3.0
=======
>>>>>>> theirs

COPY --chown=appuser:appuser src/4_inference.py ./src/
COPY --chown=appuser:appuser src/2_dataset_loader.py ./src/
COPY --chown=appuser:appuser configs/ ./configs/

RUN mkdir -p /app/data/raw_remixes /app/data/processed /app/checkpoints /app/output

# Copy model checkpoint (build-time) or mount at runtime
# COPY --chown=appuser:appuser checkpoints/best_model.pt ./checkpoints/

ENTRYPOINT ["python", "src/4_inference.py"]

# =============================================================================
# Production stage: API server (optional)
# =============================================================================
FROM base AS production

USER appuser

RUN python3 -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

COPY --chown=appuser:appuser requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn python-multipart
<<<<<<< ours
RUN pip install --no-cache-dir --no-deps xformers==0.0.36 audiocraft==1.3.0
=======
>>>>>>> theirs

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/

RUN mkdir -p /app/data/raw_remixes /app/data/processed /app/checkpoints /app/output

EXPOSE 8000

# Example API server (create src/api.py separately)
# CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["bash"]