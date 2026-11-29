FROM python:3.12-slim

WORKDIR /app/apps/ml

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

COPY apps/ml/pyproject.toml apps/ml/uv.lock ./
RUN uv sync --frozen --no-dev

COPY apps/ml/ ./
COPY dataset/ /app/dataset/

ENV PATH="/app/apps/ml/.venv/bin:$PATH"
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
