# FraudGuard scoring service — CPU-only serving image (Milestone 5.3).
#
# Build (from repo root; the model artifacts under data/processed/ are
# gitignored but present in the local build context):
#   docker build -t fraudguard .
# Run:
#   docker run --rm -p 8000:8000 fraudguard
#   curl localhost:8000/health
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so this layer caches across source edits.
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# Package metadata + source, then install the package itself (deps already
# satisfied above, so --no-deps keeps it fast and avoids re-resolving torch).
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps -e .

# Model artifacts loaded once at startup by FraudScorer (see inference.py).
# Gitignored, so they come from the local build context, not a git checkout.
COPY data/processed/graph/hetero_data.pt \
     data/processed/graph/hetero_gat_best.pt \
     data/processed/graph/account_id_map.parquet \
     data/processed/graph/
COPY data/processed/paysim_200k_features.parquet data/processed/

EXPOSE 8000

# Uvicorn serves the ASGI app; the lifespan hook loads the scorer at startup.
CMD ["uvicorn", "fraudguard.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
