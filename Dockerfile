# Lightweight production Docker image for Render Free Tier (512 MB RAM, CPU-only)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install libgomp1 (required by XGBoost) and tzdata (for Europe/Amsterdam ZoneInfo)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*

# Copy metadata first for optimal Docker layer caching
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY models/xgb_1h_expB.joblib models/xgb_3h_expC.joblib models/calibrators.joblib \
     models/calibration_summary.json models/final_test_results.json ./models/

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[api,ml]"

EXPOSE 8000

# Render injects $PORT dynamically; default to 8000 for local docker run
CMD ["sh", "-c", "uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
