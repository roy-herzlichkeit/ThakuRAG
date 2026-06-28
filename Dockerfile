FROM python:3.13-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Set HF_HOME so HuggingFace caches models inside the application directory
ENV HF_HOME=/app/.cache/huggingface

# Set working directory
WORKDIR /app

# Install system dependencies
# curl is required for the Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# 1. Force install CPU-only PyTorch from their exclusive index (guarantees no CUDA bloat)
# We also delete the massive PyTorch test suite folder to save ~300MB of disk space
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    rm -rf /usr/local/lib/python3.13/site-packages/torch/test

# 2. Install remaining Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the HuggingFace embedding model during image build.
# This prevents runtime delays and timeouts when the container starts.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy the rest of the backend application
# (client and chroma_db are excluded via .dockerignore)
COPY . .

# Expose port
EXPOSE 8000

# Start FastAPI application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
