# LA-MMARAG Dockerfile
# Layout-Aware Multimodal Agentic RAG Framework
# Optimized for 4GB GPU with OLLAMA

FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    poppler-utils \
    tesseract-ocr \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Copy requirements first for caching
COPY pyproject.toml ./

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install -e ".[dev]"

# Copy application code
COPY src/ ./src/
COPY README.md ./

# Create necessary directories
RUN mkdir -p /app/data /app/cache /app/models

# Set default environment variables for 4GB GPU
ENV LAMMARAG_OLLAMA_HOST=http://ollama:11434 \
    LAMMARAG_GPU_MEMORY_LIMIT_MB=3800 \
    LAMMARAG_BATCH_SIZE=4 \
    LAMMARAG_MAX_CONCURRENT_MODELS=1 \
    LAMMARAG_OLLAMA_LLM_MODEL=phi3:mini \
    LAMMARAG_OLLAMA_EMBED_MODEL=nomic-embed-text \
    LAMMARAG_USE_CPU_OFFLOAD=true

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["python", "-m", "la_mmarag.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
