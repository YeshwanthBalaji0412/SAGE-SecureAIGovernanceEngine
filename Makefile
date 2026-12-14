# SAGE eval + test entry points. Every number in docs/results.md comes from one of these.
#   make setup          create .venv (Python 3.11) with the app + eval dependencies
#   make eval-offline   everything that needs no API key (free, deterministic)
#   make eval           full baseline incl. live LLM runs (needs OPENAI_API_KEY, costs money)

PY ?= .venv/bin/python

.PHONY: setup test redteam audit eval-retrieval-offline eval-retrieval eval-answers eval-offline eval

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r evals/requirements-baseline.txt

test:
	cd app && ../$(PY) -m pytest tests -q

redteam:
	$(PY) evals/run_eval.py security

audit:
	$(PY) evals/run_eval.py audit

eval-retrieval-offline:
	$(PY) evals/run_eval.py retrieval --mode keyword

eval-retrieval:
	$(PY) evals/run_eval.py retrieval --mode hybrid

eval-answers:
	$(PY) evals/run_eval.py answers

eval-offline: test redteam audit eval-retrieval-offline

eval: eval-offline eval-retrieval eval-answers
