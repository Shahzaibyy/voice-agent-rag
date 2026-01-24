FROM ghcr.io/astral-sh/uv:python3.11-slim

WORKDIR /app

COPY backend/project.toml ./pyproject.toml


RUN uv sync --frozen --no-dev


ENV PATH="/app/.venv/bin:${PATH}"


COPY backend/ .


RUN mkdir -p /app/data/vectorstore


EXPOSE 8000


CMD sh -c "uv run uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"
