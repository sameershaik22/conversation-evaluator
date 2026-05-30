# ═══════════════════════════════════════════════════════════════════════════
# Conversation Evaluator — Production Dockerfile
# ═══════════════════════════════════════════════════════════════════════════
#
# Build:  docker build -t conversation-evaluator .
# Run UI: docker run -p 8501:8501 conversation-evaluator
# Setup:  docker run conversation-evaluator python setup_pipeline.py
#
# For GPU support, replace the base image with:
#   nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04
# and add --gpus all to the docker run command.
# ═══════════════════════════════════════════════════════════════════════════

FROM python:3.11-slim

# ── System packages ──────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────
# Copy requirements first to leverage Docker layer cache
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Application code ──────────────────────────────────────────────────────
COPY . .

# ── Ensure output directories exist ──────────────────────────────────────
RUN mkdir -p data embeddings indexes conversations outputs

# ── Copy CSV if present (build context must include it) ───────────────────
# data/Facets Assignment.csv is expected to be in the build context

# ── Environment variables ─────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# ── Expose UI port ────────────────────────────────────────────────────────
EXPOSE 8501

# ── Entrypoint: run setup then start the UI ───────────────────────────────
# Override CMD to run setup only:  docker run ... python setup_pipeline.py
CMD ["sh", "-c", "python setup_pipeline.py && streamlit run ui/streamlit_app.py"]
