# SAGE eval + test entry points. Every number in docs/results.md comes from one of these.
#   make setup          create .venv (Python 3.11) with the app + eval dependencies
#   make eval-offline   everything that needs no API key (free, deterministic)
#   make eval           full baseline incl. live LLM runs (needs OPENAI_API_KEY, costs money)
#   make eval-answers RUNS=3   agent eval three times, then mean/min/max (what docs/results.md quotes)
#   make eval-answers-local    free dev run on a local Ollama model (LOCAL_MODEL, LIMIT); not a reported number

PY ?= .venv/bin/python

.PHONY: setup lock index test redteam guards audit eval-retrieval-offline eval-retrieval ablation eval-answers \
	eval-answers-local eval-offline eval \
	obs-init obs-up obs-down obs-status ui api report

# ── Local observability (B2): Langfuse + the SAGE query log, all on this machine ──
OBS = docker compose --env-file infra/observability/.env -f infra/observability/docker-compose.yml
# app/.env (OpenAI key) and, once `make obs-up` has run, the Langfuse + database settings
APP_ENV = set -a; . ./app/.env; [ -f infra/observability/sage.env ] && . ./infra/observability/sage.env; set +a

obs-init:
	sh infra/observability/init-env.sh

obs-up: obs-init
	$(OBS) up -d --wait
	@echo "Langfuse: http://localhost:3000   SAGE query log: localhost:5433/sage"

obs-down:
	$(OBS) down

obs-status:
	$(OBS) ps

# Run the UI or API locally with tracing and the query log (when obs-up has run)
ui:
	$(APP_ENV); cd app && ../$(PY) -m streamlit run app.py

api:
	$(APP_ENV); cd app && ../$(PY) -m uvicorn api:app --port 8000

# "What were the 10 worst answers this week, and why?"
report:
	$(APP_ENV); cd app && ../$(PY) -m sage.report

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r app/requirements.lock -r app/requirements-dev.txt

# Regenerate the lock after changing app/requirements.txt
lock:
	uv pip compile app/requirements.txt --universal --python-version 3.11 --generate-hashes -o app/requirements.lock

# Prebuilt demo-corpus embeddings for a fast cold start (needs OPENAI_API_KEY; costs < $0.001).
# The Docker build does this itself when given the key as a build secret.
index:
	cd app && ../$(PY) build_index.py

test:
	cd app && ../$(PY) -m pytest tests -q
	$(PY) -m pytest evals/tests -q

redteam:
	$(PY) evals/run_eval.py security

# B5: each guard layer alone and combined on public attack / legit / document / PII sets.
# No key; downloads the pinned datasets and the classifier on first use (~1 GB).
guards:
	$(PY) evals/run_eval.py guards

audit:
	$(PY) evals/run_eval.py audit

# Retrieval (B3). Offline = BM25 only: no key, no model download (what CI runs).
eval-retrieval-offline:
	$(PY) evals/run_eval.py retrieval --offline --preset bm25

# The production retriever on the TechNova cases (needs OPENAI_API_KEY for embeddings, cents)
eval-retrieval:
	$(PY) evals/run_eval.py retrieval

# The B3 ablation tables in docs/results.md. ObliQA is downloaded (pinned, checksummed)
# on first use; the rerankers run locally. OFFLINE=1 skips everything that needs a key.
ablation:
	$(PY) evals/run_eval.py ablation --dataset technova $(if $(OFFLINE),--offline)
	$(PY) evals/run_eval.py ablation --dataset obliqa $(if $(OFFLINE),--offline)

# Answer metrics vary run to run (temperature 0.3): quote the mean of RUNS=3.
RUNS ?= 1
eval-answers:
	@for i in $$(seq 1 $(RUNS)); do $(PY) evals/run_eval.py answers || exit 1; done
	@$(PY) evals/compare.py $$(git rev-parse --short HEAD)

# Free dev run on a local Ollama model (`ollama serve`, `ollama pull $(LOCAL_MODEL)`), BM25
# retrieval, no key. About 45 s per question on an M4. Saved as answers-local_*: a check that
# the pipeline works, not a reported number (local results don't transfer to gpt-4o).
LOCAL_MODEL ?= qwen2.5:7b
LIMIT ?= 10
eval-answers-local:
	$(PY) evals/run_eval.py answers --local $(LOCAL_MODEL) --limit $(LIMIT)

eval-offline: test redteam guards audit eval-retrieval-offline

eval: eval-offline eval-retrieval eval-answers
