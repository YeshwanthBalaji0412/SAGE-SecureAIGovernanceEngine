# SAGE eval + test entry points. Every number in docs/results.md comes from one of these.
#   make setup          create .venv (Python 3.11) with the app + eval dependencies
#   make eval-offline   everything that needs no API key (free, deterministic)
#   make eval           full baseline incl. live LLM runs (needs OPENAI_API_KEY, costs money)
#   make eval-answers RUNS=3   agent eval three times, then mean/min/max (what docs/results.md quotes)

PY ?= .venv/bin/python

.PHONY: setup lock index test redteam audit eval-retrieval-offline eval-retrieval eval-answers eval-offline eval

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

audit:
	$(PY) evals/run_eval.py audit

eval-retrieval-offline:
	$(PY) evals/run_eval.py retrieval --mode keyword

eval-retrieval:
	$(PY) evals/run_eval.py retrieval --mode hybrid

# Answer metrics vary run to run (temperature 0.3): quote the mean of RUNS=3.
RUNS ?= 1
eval-answers:
	@for i in $$(seq 1 $(RUNS)); do $(PY) evals/run_eval.py answers || exit 1; done
	@$(PY) evals/compare.py $$(git rev-parse --short HEAD)

eval-offline: test redteam audit eval-retrieval-offline

eval: eval-offline eval-retrieval eval-answers
