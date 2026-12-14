# SAGE image. Multi-stage: compilers stay in the builder, runtime is slim and non-root.
#   docker build -t sage .
#   docker run -p 8501:8501 --env-file app/.env sage                       # Streamlit UI
#   docker run -p 8000:8000 --env-file app/.env -e SAGE_MODE=api sage      # FastAPI
# Secrets are passed at run time only; .dockerignore keeps app/.env out of the build.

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
ENV PATH=/opt/venv/bin:$PATH \
    HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    SAGE_MODE=ui
WORKDIR /home/user/app
COPY --chown=user:user app/ .
USER user
EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD sh -c 'if [ "$SAGE_MODE" = api ]; then curl -fs "http://localhost:${PORT:-8000}/healthz"; else curl -fs http://localhost:8501/_stcore/health; fi' || exit 1
CMD ["./entrypoint.sh"]
