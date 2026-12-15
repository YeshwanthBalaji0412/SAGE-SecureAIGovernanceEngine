# SAGE eval + test entry points. Every number in docs/results.md comes from one of these.
#   make setup          create .venv (Python 3.11) with the app + eval dependencies
#   make eval-offline   everything that needs no API key (free, deterministic)
#   make eval           full baseline incl. live LLM runs (needs OPENAI_API_KEY, costs money)
#   make eval-answers RUNS=3   agent eval three times, then mean/min/max (what docs/results.md quotes)
#   make eval-answers-local    free dev run on a local Ollama model (LOCAL_MODEL, LIMIT); not a reported number
#   make gate           the free CI gate: deterministic checks vs evals/gate.json (what every PR runs)
#   make setup-eval     .venv-eval with Ragas, for the LLM judge (evals/judge.py)

PY ?= .venv/bin/python
EPY ?= .venv-eval/bin/python

.PHONY: hf-dataset judge-agreement setup lock index test redteam guards audit eval-retrieval-offline eval-retrieval ablation eval-answers \
	eval-answers-local eval-offline eval gate setup-eval lock-eval judge judge-local label-page live-gate \
	obs-init obs-up obs-down obs-status ui api report mcp eval-router eval-risk eval-tools eval-cache eval-cost-latency \
	demo-gif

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

# The MCP server over stdio, on the local model ($0); .mcp.json runs the same for Claude Code
mcp:
	cd app && SAGE_RETRIEVAL=bm25 OPENAI_API_KEY= SAGE_MODEL_AGENT=ollama_chat/$(LOCAL_MODEL) \
		SAGE_MODEL_DIRECT=ollama_chat/$(LOCAL_MODEL) ../$(PY) -m sage.mcp_server

# "What were the 10 worst answers this week, and why?"
report:
	$(APP_ENV); cd app && ../$(PY) -m sage.report

# B9: re-record the README demo GIF (gpt-4o via app/.env, a few cents; needs ffmpeg). Playwright lives in
# its own .venv-demo so the app's lock is unchanged.
demo-gif:
	[ -x .venv-demo/bin/python ] || (uv venv --python 3.11 .venv-demo && \
		uv pip install --python .venv-demo/bin/python playwright==1.66.0 && \
		.venv-demo/bin/python -m playwright install chromium)
	$(APP_ENV); .venv-demo/bin/python docs/demo/record_demo.py

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r app/requirements.lock -r app/requirements-dev.txt

# Regenerate the lock after changing app/requirements.txt
lock:
	uv pip compile app/requirements.txt --universal --python-version 3.11 --generate-hashes -o app/requirements.lock

# The LLM judge (B6) has its own venv: Ragas' pins conflict with the app lock, and the judge
# only reads saved answers files.
setup-eval:
	uv venv --python 3.11 .venv-eval
	uv pip install --python $(EPY) --require-hashes -r evals/requirements-eval.lock

lock-eval:
	uv pip compile evals/requirements-eval.txt --universal --python-version 3.11 --generate-hashes -o evals/requirements-eval.lock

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

# B7: the router and the risk check need no model; the tool-call eval runs on the local model ($0)
eval-router:
	$(PY) evals/run_eval.py router

eval-risk:
	$(PY) evals/run_eval.py risk-check $(ANSWERS)

eval-tools:
	OPENAI_API_KEY= $(PY) evals/run_eval.py tools --model $(LOCAL_MODEL) --runs 3

# B8: answer cache, exact and semantic tiers, on local embeddings (Ollama nomic-embed-text; $0)
eval-cache:
	OPENAI_API_KEY= $(PY) evals/run_eval.py cache
	OPENAI_API_KEY= $(PY) evals/run_eval.py cache --pairs evals/data/cache_pairs_heldout.jsonl

# B8: cost per question (gpt-4o estimate from the prompts built) and stage latency, on the local model ($0, ~1 h)
eval-cost-latency:
	OPENAI_API_KEY= $(PY) evals/run_eval.py cost-latency --local $(LOCAL_MODEL) --n 12

# B6: the eval set as Hugging Face dataset files next to the card (evals/hf_dataset/README.md).
hf-dataset:
	$(PY) evals/run_eval.py hf-export

# B6: what every PR runs. Guards, audit and BM25 retrieval against evals/gate.json; exits 1 on a drop.
gate:
	$(PY) evals/run_eval.py gate

# Judge one answers file (ANSWERS=evals/results/answers_...json) with Ragas and gpt-4o-mini
# (needs OPENAI_API_KEY; about $0.30 for 111 cases). judge-local: the local Ollama model, free.
judge:
	$(EPY) evals/judge.py score $(ANSWERS)

judge-local:
	$(EPY) evals/judge.py score $(ANSWERS) --local --limit $(LIMIT)

# 30 answers to hand-label for the judge check: writes evals/labeling/judge_calibration.html
label-page:
	$(PY) evals/judge.py label-page $(ANSWERS)

# Judge vs the hand labels: agreement and Cohen's kappa (JUDGE = the judge file of the labelled run)
judge-agreement:
	$(EPY) evals/judge.py agreement evals/labeling/judge_labels.json $(JUDGE)

# A gpt-4o run + judge, compared case by case with the baseline runs in evals/gate.json
# (about $2). The manual GitHub workflow "live eval" runs this.
live-gate:
	SAGE_EVAL_PY=$(EPY) $(PY) evals/run_eval.py live-gate

eval-offline: test gate guards

eval: eval-offline eval-retrieval eval-answers
