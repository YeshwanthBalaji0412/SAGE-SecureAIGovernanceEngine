"""Every test starts with no injection classifier, no PII redaction, no caps, no invite codes, a private ledger, no prebuilt embeddings,
no query log, no tracing, and a retriever with no reranker model or LLM step (no downloads)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from sage import access
from sage import answer_cache
from sage import llm
from sage import observability
from sage import store


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    for k in ("SAGE_MAX_DAILY_USD", "SAGE_MAX_MONTHLY_USD", "SAGE_INVITE_CODES", "SAGE_RATE_LIMIT",
              "SAGE_DATABASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL",
              "SAGE_CHUNKING", "SAGE_CONTEXT", "SAGE_RETRIEVAL_RERANK", "SAGE_RETRIEVAL_EXPAND",
              "SAGE_RETRIEVAL_LEXICAL", "SAGE_RETRIEVAL_FUSION", "SAGE_RETRIEVAL_CANDIDATES",
              "SAGE_ANSWER_FORMAT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SAGE_RETRIEVAL", "hybrid")
    # Guards: no classifier download and no spaCy load unless a test turns them on (test_guards.py)
    monkeypatch.setenv("SAGE_INJECTION_MODEL", "off")
    monkeypatch.setenv("SAGE_PII_REDACTION", "off")
    monkeypatch.setenv("SAGE_ANSWER_CACHE", "off")          # test_answer_cache.py turns it on
    monkeypatch.setenv("SAGE_STATE_DB", str(tmp_path / "state.db"))
    monkeypatch.setenv("SAGE_SPEND_LEDGER", str(tmp_path / "spend_ledger.json"))
    monkeypatch.setenv("SAGE_EMBED_CACHE", str(tmp_path / "no_such_cache.npz"))
    monkeypatch.setattr(access, "UI_LIMITER", access.RateLimiter())
    llm.reset_embedding_cache(None)
    store.reset_store(None)
    observability.reset()
    answer_cache.reset(None)
    yield
    answer_cache.reset(None)
    llm.reset_embedding_cache(None)
    store.reset_store(None)
    observability.reset()
