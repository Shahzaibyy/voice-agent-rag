# ==================== backend/Dockerfile (using uv + project.toml) ====================

FROM python:3.11-slim

# Install uv (single-file binary) from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install system dependencies (build tools, curl)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project metadata for uv
# We reuse backend/project.toml as pyproject.toml so uv can detect the project
COPY project.toml ./pyproject.toml

# Install dependencies with uv into a local virtualenv (.venv)
# --no-dev: install only runtime dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev

# Ensure the uv-managed virtualenv is used by default
ENV PATH="/app/.venv/bin:${PATH}"

# Copy application code (including start.sh, .streamlit, app/)
COPY . .

# Ensure start script is executable
RUN chmod +x start.sh

# Create data directory
RUN mkdir -p /app/data/vectorstore

# Expose ports: 8000 for FastAPI, 8501 for Streamlit
EXPOSE 8000 8501

# Start both FastAPI and Streamlit via start.sh
CMD ["./start.sh"]


# FROM python:3.11-slim

# WORKDIR /app

# # 1. Install system deps and clean up in one layer
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     build-essential \
#     curl \
#     && rm -rf /var/lib/apt/lists/*

# # 2. Copy requirements
# COPY requirements.txt .

# # 3. Install CPU-specific torch first, then others using a cache mount
# RUN --mount=type=cache,target=/root/.cache/pip \
#     pip install torch --index-url https://download.pytorch.org/whl/cpu && \
#     pip install -r requirements.txt

# # 4. Copy app code (ensure .dockerignore exists!)
# COPY . .

# RUN mkdir -p /app/data/vectorstore

# EXPOSE 8000

# CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]