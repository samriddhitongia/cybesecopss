# CyberSecOps Ultra v4 — Production Dockerfile
# Compatible with Hugging Face Spaces (port 7860)
# Supports optional GPU via torch (CPU-only by default)

FROM python:3.11-slim

# Non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY --chown=appuser:appuser . .

# Run validation at build time to catch regressions
RUN python -m pytest tests/validate.py -q --tb=short 2>/dev/null || \
    python tests/validate.py

# Switch to non-root
USER appuser

# HF Spaces expects 7860
EXPOSE 7860

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Production: single worker (stateful env per session)
# For multi-tenant: add Redis and use --workers 4
CMD ["uvicorn", "server:app", \
     "--host", "0.0.0.0", \
     "--port", "7860", \
     "--workers", "1", \
     "--log-level", "info", \
     "--access-log"]
