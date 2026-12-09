# Service image: FastAPI 收片/查片 + static dashboard.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Asia/Shanghai

WORKDIR /srv

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code, sample data and verification/demo scripts.
COPY app ./app
COPY scripts ./scripts
COPY examples ./examples

# Run as a non-root user; persist the optional JSON snapshot on a volume.
RUN groupadd -r app && useradd -r -g app -d /data -s /usr/sbin/nologin app \
    && mkdir -p /data /srv/reports \
    && chown -R app:app /data /srv

ENV PERSIST_PATH=/data/state.json
EXPOSE 8000
USER app

HEALTHCHECK --interval=10s --timeout=5s --start-period=6s --retries=6 \
  CMD python -c "import json,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4); assert json.load(r)['status']=='ok'" || exit 1

# Single worker: the store is an in-process, lock-protected singleton and the
# workload is small; horizontal scaling would need the shared snapshot/DB.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
