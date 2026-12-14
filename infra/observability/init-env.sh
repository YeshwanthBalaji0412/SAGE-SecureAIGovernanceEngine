#!/bin/sh
# Generate the local observability secrets once (idempotent: existing files are kept).
#   .env      secrets for docker-compose.yml (Langfuse + the SAGE database)
#   sage.env  what the SAGE app needs to send traces and write the query log
# Both files are git-ignored and mode 600. Nothing is printed except file names.
set -eu
cd "$(dirname "$0")"
umask 077

if [ -f .env ] && [ -f sage.env ]; then
  echo "infra/observability/.env and sage.env already exist; keeping them."
  exit 0
fi

hex() { openssl rand -hex "$1"; }

SAGE_DB_PASSWORD=$(hex 16)
PUBLIC_KEY="pk-lf-$(hex 16)"
SECRET_KEY="sk-lf-$(hex 16)"

cat > .env <<EOF
SALT=$(hex 16)
ENCRYPTION_KEY=$(hex 32)
NEXTAUTH_SECRET=$(hex 32)
POSTGRES_PASSWORD=$(hex 16)
CLICKHOUSE_PASSWORD=$(hex 16)
MINIO_ROOT_PASSWORD=$(hex 16)
REDIS_AUTH=$(hex 16)
SAGE_DB_PASSWORD=${SAGE_DB_PASSWORD}
LANGFUSE_PUBLIC_KEY=${PUBLIC_KEY}
LANGFUSE_SECRET_KEY=${SECRET_KEY}
LANGFUSE_ADMIN_EMAIL=admin@sage.local
LANGFUSE_ADMIN_PASSWORD=$(hex 12)
EOF

cat > sage.env <<EOF
LANGFUSE_PUBLIC_KEY=${PUBLIC_KEY}
LANGFUSE_SECRET_KEY=${SECRET_KEY}
LANGFUSE_BASE_URL=http://localhost:3000
SAGE_DATABASE_URL=postgresql+psycopg://sage:${SAGE_DB_PASSWORD}@localhost:5433/sage
SAGE_LOG_SALT=$(hex 16)
EOF

echo "Wrote infra/observability/.env and infra/observability/sage.env (git-ignored)."
echo "Langfuse login: admin@sage.local, password in infra/observability/.env (LANGFUSE_ADMIN_PASSWORD)."
