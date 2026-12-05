# Python 3.11 runtime pinned by image digest. Python packages come from requirements.lock: exact
# versions plus sha256 hashes, exported from uv.lock (`make lock`). pip refuses any file whose hash
# differs, and --no-deps means nothing is resolved at build time.
FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS runtime

# LightGBM's Linux wheel links against the OpenMP runtime, which slim images leave out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements.lock
COPY src ./src
ENTRYPOINT ["python", "-m", "valuation"]

# Test image: same runtime plus pytest, hypothesis and QuantLib (the test-only oracle).
FROM runtime AS test
COPY requirements-dev.lock pyproject.toml uv.lock ./
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements-dev.lock
COPY tests ./tests
ENTRYPOINT ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
