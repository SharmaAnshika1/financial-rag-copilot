FROM python:3.14-slim

# Copy official uv binary (Astral's recommended Docker pattern)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy manifest & lockfile first for fast Docker layer caching
COPY pyproject.toml uv.lock ./
COPY src ./src

# Install exact locked dependencies
RUN uv sync --frozen --no-dev

# Copy FastAPI application & migrations
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]