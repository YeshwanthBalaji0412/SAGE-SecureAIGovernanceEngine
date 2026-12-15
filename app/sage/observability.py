"""
Tracing with Langfuse (OpenTelemetry under the hood). Off unless configured:

    LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY   project keys
    LANGFUSE_BASE_URL                          e.g. http://localhost:3000 (`make obs-up`)
    LANGFUSE_TRACING_ENABLED=false             force off

One trace per question: a root span with the question and verdict, a retriever
span for the grounding search, the agent's LLM and tool calls (LangChain callback)
or the direct-path generation, and a post-processing span. User feedback is
attached to the trace as a score. Clients appear only as the salted hash used by
the query log. When tracing is off every helper here is a cheap no-op.
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, Iterator, List, Optional

log = logging.getLogger("sage.observability")

_CLIENT = None
_LOCK = threading.Lock()


def enabled() -> bool:
    if os.environ.get("LANGFUSE_TRACING_ENABLED", "").lower() in ("false", "0", "no"):
        return False
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def client():
    """The Langfuse client, or None when tracing is off or the SDK can't start."""
    global _CLIENT
    if not enabled():
        return None
    with _LOCK:
        if _CLIENT is None:
            try:
                from langfuse import Langfuse, get_client
                from sage.guards import redact_any
                # Personal data is masked in everything sent to Langfuse, including the
                # agent's own model calls traced through the LangChain callback
                Langfuse(mask=redact_any)
                _CLIENT = get_client()
            except Exception:
                log.exception("Langfuse unavailable; tracing disabled")
                _CLIENT = False
        return _CLIENT or None


def reset() -> None:
    global _CLIENT
    with _LOCK:
        _CLIENT = None


class Trace:
    """Handle for one question's trace. All methods are safe when tracing is off."""

    def __init__(self, lf=None, root=None):
        self._lf, self._root = lf, root
        self.trace_id: Optional[str] = getattr(root, "trace_id", None)

    def span(self, name: str, as_type: str = "span", **kwargs):
        if not self._lf:
            return nullcontext(None)
        try:
            return self._lf.start_as_current_observation(name=name, as_type=as_type, **kwargs)
        except Exception:
            log.exception("could not start span %s", name)
            return nullcontext(None)

    def langchain_callbacks(self) -> List[Any]:
        if not self._lf:
            return []
        try:
            from langfuse.langchain import CallbackHandler
            return [CallbackHandler()]
        except Exception:
            log.exception("Langfuse LangChain handler unavailable")
            return []

    def finish(self, output: Any = None, metadata: Optional[Dict] = None, level: Optional[str] = None) -> None:
        if self._root is None:
            return
        try:
            kw: Dict[str, Any] = {"output": output, "metadata": metadata}
            if level:
                kw["level"] = level
            self._root.update(**kw)
        except Exception:
            log.exception("could not update trace")


@contextmanager
def trace_query(question: str, *, session_id: str, user_hash: Optional[str], source: str,
                prompt_version: str, metadata: Optional[Dict] = None) -> Iterator[Trace]:
    lf = client()
    if not lf:
        yield Trace()
        return
    try:
        from langfuse import propagate_attributes
        root_cm = lf.start_as_current_observation(name="sage.query", as_type="span", input=question,
                                                  version=prompt_version, metadata=metadata)
    except Exception:
        log.exception("could not start trace")
        yield Trace()
        return
    with root_cm as root:
        with propagate_attributes(session_id=session_id, user_id=user_hash, tags=[source],
                                  version=prompt_version, trace_name="sage.query"):
            yield Trace(lf, root)


def score_feedback(trace_id: Optional[str], rating: int, comment: Optional[str]) -> None:
    """Attach 👍 (+1) / 👎 (-1) to a trace as the `user_feedback` score (re-rating replaces it)."""
    lf = client()
    if not lf or not trace_id:
        return
    try:
        lf.create_score(name="user_feedback", value=float(rating), trace_id=trace_id,
                        score_id=f"user-feedback-{trace_id}", data_type="NUMERIC",
                        comment=comment or None)
    except Exception:
        log.exception("could not send feedback score")


def trace_url(trace_id: Optional[str]) -> Optional[str]:
    lf = client()
    if not lf or not trace_id:
        return None
    try:
        return lf.get_trace_url(trace_id=trace_id)
    except Exception:
        return None


def flush() -> None:
    lf = client()
    if lf:
        try:
            lf.flush()
        except Exception:
            log.exception("could not flush traces")
