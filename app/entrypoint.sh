#!/bin/sh
# SAGE_MODE=ui (default): Streamlit UI on 8501.  SAGE_MODE=api: FastAPI on $PORT (default 8000).
set -e
if [ "${SAGE_MODE:-ui}" = "api" ]; then
  exec uvicorn api:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers
fi
# CORS/XSRF relaxed so the UI works inside the Hugging Face Spaces iframe proxy
exec streamlit run app.py \
  --server.port=8501 --server.address=0.0.0.0 --server.headless=true \
  --server.enableCORS=false --server.enableXsrfProtection=false \
  --server.maxUploadSize="${SAGE_MAX_UPLOAD_MB:-10}" \
  --browser.gatherUsageStats=false
