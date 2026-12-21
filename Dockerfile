FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 1. Copy lockfile and pyproject.toml first for Docker layer caching
COPY pyproject.toml uv.lock ./

# 2. Install only runtime dependencies (gets cu130 torch, skips jupyter/seaborn/dvc)
RUN uv sync --frozen --no-dev --no-cache --no-install-project

# 3. Copy source code LAST so edits to main.py rebuild in seconds
COPY README.md ./
COPY src ./src

COPY reports ./reports

# 4. Install driftguard-mlops package
RUN uv sync --frozen --no-dev --no-cache

EXPOSE 8000

CMD ["uvicorn", "driftguard_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
