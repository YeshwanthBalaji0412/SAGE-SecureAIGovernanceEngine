# syntax=docker/dockerfile:1
# SAGE image. Multi-stage: compilers stay in the builder, runtime is slim and non-root.
#   docker build -t sage .                                                  # demo index built at first load
#   docker build --secret id=OPENAI_API_KEY,env=OPENAI_API_KEY -t sage .    # demo index built into the image
#   docker build --build-arg RERANKER=bge-m3 -t sage .                      # bake in the opt-in reranker
#   docker build --build-arg INJECTION_MODEL=off -t sage .                  # no classifier (regex-only input guard)
#   docker run -p 8501:8501 --env-file app/.env sage                       # Streamlit UI
#   docker run -p 8000:8000 --env-file app/.env -e SAGE_MODE=api sage      # FastAPI
# Secrets: the key is passed at run time, or as a BuildKit build secret (mounted for one
# RUN step only, never stored in a layer). .dockerignore keeps app/.env out of the build.
# Hugging Face Spaces mounts Space secrets the same way, under the secret's name.

FROM python:3.11-slim AS builder
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# Exact, hash-verified versions (app/requirements.lock): reproducible builds, and a
# tampered or re-published package fails the build instead of shipping.
COPY app/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.lock

FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user \
    && mkdir -p /home/user/app/logs && chown -R user:user /home/user/app
COPY --from=builder /opt/venv /opt/venv
# Spending caps on the server key (sage/budget.py); override at run time.
ENV PATH=/opt/venv/bin:$PATH \
    HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    SAGE_MODE=ui \
    SAGE_MAX_DAILY_USD=2 \
    SAGE_MAX_MONTHLY_USD=15 \
    SAGE_MODEL_DIR=/home/user/models
WORKDIR /home/user/app
USER user
# The production reranker (sage/retrieval.py PRESETS["production"]; none by default), or the
# one named by --build-arg RERANKER=bge-m3 for SAGE_RETRIEVAL=hybrid-rerank, downloaded now at
# its pinned revision so a cold start fetches nothing. Only these two files are copied first,
# so this layer is rebuilt only when the retrieval settings change.
ARG RERANKER=""
RUN mkdir -p /home/user/prefetch/sage /home/user/models
COPY --chown=user:user app/sage/retrieval.py app/sage/rerank.py /home/user/prefetch/sage/
RUN cd /home/user/prefetch && touch sage/__init__.py \
    && RERANKER="$RERANKER" python -c "import os; from sage import retrieval, rerank; m = os.environ['RERANKER'] or retrieval.PRESETS['production'].rerank; print('reranker:', m); m == 'none' or rerank.download_all([m])" \
    && rm -rf /home/user/prefetch
# The prompt-injection classifier (sage/guards.py, SAGE_INJECTION_MODEL; protectai-v2 by default,
# 739 MB), the same way. The PII model (spaCy en_core_web_md) is a pinned wheel in the lock.
ARG INJECTION_MODEL=""
RUN mkdir -p /home/user/prefetch/sage
COPY --chown=user:user app/sage/guards.py /home/user/prefetch/sage/
RUN cd /home/user/prefetch && touch sage/__init__.py \
    && INJECTION_MODEL="$INJECTION_MODEL" python -c "import os; from sage import guards; m = os.environ['INJECTION_MODEL'] or guards.DEFAULT_CLASSIFIER; print('injection classifier:', m); m == 'off' or guards.download([m])" \
    && rm -rf /home/user/prefetch
# From here on, never reach the Hugging Face Hub at run time
ENV HF_HUB_OFFLINE=1
COPY --chown=user:user app/ .
# Embed the built-in demo corpora now, so a cold start makes no embedding call.
# Without the build secret this is skipped and demos are embedded at first load.
RUN --mount=type=secret,id=OPENAI_API_KEY,uid=1000,mode=0400 \
    if [ -s /run/secrets/OPENAI_API_KEY ]; then \
      OPENAI_API_KEY="$(cat /run/secrets/OPENAI_API_KEY)" python build_index.py; \
    else \
      echo "No OPENAI_API_KEY build secret: demo embeddings will be computed at first load."; \
    fi
EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD sh -c 'if [ "$SAGE_MODE" = api ]; then curl -fs "http://localhost:${PORT:-8000}/healthz"; else curl -fs http://localhost:8501/_stcore/health; fi' || exit 1
CMD ["./entrypoint.sh"]
