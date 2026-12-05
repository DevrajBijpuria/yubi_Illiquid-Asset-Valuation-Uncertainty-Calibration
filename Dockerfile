# Python 3.11 runtime; every Python package comes from uv.lock (exact versions + hashes).
FROM python:3.11.14-slim-bookworm AS runtime

# LightGBM's Linux wheel links against the OpenMP runtime, which slim images leave out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.9.5

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache
COPY src ./src
ENTRYPOINT ["python", "-m", "valuation"]

# Test image: same runtime plus pytest, hypothesis and QuantLib (the test-only oracle).
FROM runtime AS test
RUN uv sync --frozen --no-cache
COPY tests ./tests
ENTRYPOINT ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
