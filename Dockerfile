# =============================================================================
# PCET Rate Theory Engine — Docker Build
# Build context: repo root (use -f pcet_engine/Dockerfile)
# =============================================================================

FROM python:3.12-slim
LABEL maintainer="Sloan Austermann"
LABEL description="PCET Rate Theory Engine API"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Create non-root user
RUN groupadd -r pcet && useradd -r -g pcet -d /app -s /sbin/nologin pcet

# Copy application code
COPY pcet_engine/ /app/pcet_engine/

# Copy billing package (omnisciences/) + root pyproject.toml for billing install
COPY omnisciences/ /app/omnisciences/
COPY pyproject.toml /app/pyproject.toml
COPY README_PYPI.md /app/README_PYPI.md
COPY LICENSE /app/LICENSE

# Install with API deps + billing (use binary wheels only — no compiler needed on slim)
RUN pip install --no-cache-dir --only-binary :all: numpy scipy && \
    pip install --no-cache-dir "/app/pcet_engine[api]" && \
    pip install --no-cache-dir "/app[billing]"

# Create writable dirs for non-root user, then switch
RUN mkdir -p /app/.omnisciences && chown -R pcet:pcet /app/.omnisciences
USER pcet

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "pcet_engine.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
