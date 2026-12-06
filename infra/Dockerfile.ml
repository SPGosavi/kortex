FROM python:3.12-slim

WORKDIR /app/apps/ml

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

COPY apps/ml/pyproject.toml apps/ml/uv.lock ./
ARG INSTALL_BOOSTERS=true
RUN if [ "$INSTALL_BOOSTERS" = "true" ]; then \
      uv sync --frozen --no-dev --extra boosters; \
    else \
      uv sync --frozen --no-dev; \
    fi

COPY apps/ml/ ./
COPY dataset/ /app/dataset/

ENV PATH="/app/apps/ml/.venv/bin:$PATH"
EXPOSE 8000

CMD ["sh", "-c", "python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
