# Multi-stage build (DPR §13): builder installs deps (needs build tools for
# a couple of packages with native extensions), final image only carries
# the installed packages + app code, not the compiler toolchain.
FROM python:3.13-slim AS builder
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.13-slim
WORKDIR /app

COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

# Last-resort local embedding model (app/services/embedding_service.py) —
# baked into the image so it's on disk before any request needs it: the
# runtime load path uses local_files_only=True and must never attempt a
# download mid-request. Its own layer, before COPY app, so editing app code
# doesn't invalidate this (large, network-dependent) download on rebuild.
RUN python -c "\
from transformers import AutoModel, AutoTokenizer; \
AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5'); \
AutoModel.from_pretrained('BAAI/bge-small-en-v1.5')"

COPY app ./app

# SQLite files (chat log + checkpointer) live here — mounted as a named
# volume in docker-compose.yml so conversation history survives a
# container restart, per DPR §4.1's SqliteSaver decision.
RUN mkdir -p /data

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
