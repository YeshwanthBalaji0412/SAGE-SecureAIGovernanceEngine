"""
B7 workflow: the answer path as explicit steps in a LangGraph graph, with state that survives
restarts and an optional human review before a "violates" verdict is released.

    start ─▶ retrieve ─▶ route ─▶ analyze ◀──┐
      │         │                    │       │ one retry with the failed quotes
      ▼         ▼                    ▼       │
    finish ◀────┴──── (refused)    verify ───┘
      ▲                              │
      └── review ◀── output guard ◀── score risk

  start       input guards and the spending cap (sage/guards.py, sage/budget.py)
  retrieve    one search; stops here if the documents have nothing relevant
  route       fast or full (sage/router.py): one search and one answer, or the tool-using agent
  analyze     a structured answer (grounding.ComplianceAnswer), by the direct call or the agent
  verify      every quote checked against the cited clause; one retry with the reasons
  score risk  verdict and risk checked against each other and the answer text (sage/risk.py)
  output guard  instruction leaks withheld, images removed
  review      reviewer mode only: a "violates" verdict, or one the risk check flagged, waits for
              a person (LangGraph interrupt); approve, override the verdict, or reject
  finish      citations, scores, audit entry; the same result dict as SAGEPipeline.query

Off by default (SAGE_WORKFLOW=graph turns it on; SAGE_REVIEW_MODE=1 adds the review step). It
was not measured against the B6 gpt-4o baseline (B7 had no API budget), so the agent path stays
the default. Conversation history and paused reviews are kept by a LangGraph checkpointer:
Postgres when SAGE_DATABASE_URL is a Postgres URL, else a local SQLite file (SAGE_STATE_DB).
They hold questions and answers unmasked (the next turn needs the text), so they are pruned:
conversations idle for SAGE_STATE_RETENTION_DAYS (default 30; 0 keeps them) and decided reviews
older than that are deleted, at most once an hour per process and by `python -m sage.workflow prune`.
An answer still waiting for a reviewer is never pruned.

Every state value is plain data (dicts, lists, strings, LangChain messages), so a checkpoint
can be read back by a new process.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from sqlalchemy import JSON, Column, DateTime, MetaData, String, Table, Text, create_engine, delete, select, update

from sage import budget, core, grounding, prompt_versions, risk, router
from sage import state as state_mod
from sage import llm as llm_layer
from sage import observability as obs
from sage import store as store_mod

log = logging.getLogger(__name__)

# The trace and the event sink of the current run. Context variables, not state: they are
# live objects that must not be checkpointed.
_TRACE: "contextvars.ContextVar[Any]" = contextvars.ContextVar("sage_wf_trace", default=None)
_EMIT: "contextvars.ContextVar[Optional[Callable[[Dict], None]]]" = contextvars.ContextVar("sage_wf_emit",
                                                                                          default=None)
HISTORY_MESSAGES = core.SAGEConversationSession.MAX_HISTORY * 2
REJECTED_TEXT = ("A reviewer did not approve this answer, so it is not shown. "
                 "Please contact {contact} about this question.")


def enabled() -> bool:
    return os.environ.get("SAGE_WORKFLOW", "agent").strip().lower() == "graph"


def retention_days() -> int:
    try:
        return max(0, int(os.environ.get("SAGE_STATE_RETENTION_DAYS", "30")))
    except ValueError:
        return 30


PRUNE_EVERY_S = 3600
_last_prune: Dict[str, float] = {}       # state URL -> time of the last automatic prune
_prune_lock = threading.Lock()


def review_mode() -> bool:
    return os.environ.get("SAGE_REVIEW_MODE", "").strip().lower() in ("1", "true", "yes", "on")


def _emit(event: Dict) -> None:
    sink = _EMIT.get()
    if sink is not None:
        try:
            sink(event)
        except Exception:      # a slow or closed client must not break the answer
            log.debug("event sink failed", exc_info=True)


# ── plain-data forms of the grounding objects ────────────────────────────────

def _check_out(k: grounding.Check) -> Dict:
    return {"citation": k.citation.model_dump(), "verified": k.verified, "reason": k.reason,
            "source": k.source, "page": k.page, "context": k.context, "retrieved": k.retrieved}


def _check_in(d: Dict) -> grounding.Check:
    return grounding.Check(citation=grounding.Citation(**d["citation"]), verified=d["verified"],
                           reason=d["reason"], source=d.get("source"), page=d.get("page"),
                           context=d.get("context", ""), retrieved=d.get("retrieved", False))


def _grounded_out(g: grounding.Grounded) -> Dict:
    return {"answer": g.answer.model_dump(), "checks": [_check_out(k) for k in g.checks],
            "first_checks": [_check_out(k) for k in g.first_checks],
            "rejected": [_check_out(k) for k in g.rejected], "retried": g.retried, "abstained": g.abstained}


def _grounded_in(d: Dict) -> grounding.Grounded:
    return grounding.Grounded(grounding.ComplianceAnswer(**d["answer"]), [_check_in(k) for k in d["checks"]],
                              [_check_in(k) for k in d["first_checks"]], [_check_in(k) for k in d["rejected"]],
                              d["retried"], d["abstained"])


# ── streaming the answer text out of a JSON reply ────────────────────────────

class AnswerStream:
    """
    Feeds on a structured reply as it streams ('{"answer": "You must ...", "verdict": ...') and
    passes on the text of its "answer" field as it arrives, unescaped.
    """
    KEY = '"answer"'

    def __init__(self, on_text: Callable[[str], None]):
        self.on_text, self.buf, self.start, self.pos, self.done = on_text, "", -1, 0, False

    def feed(self, piece: str) -> None:
        if self.done:
            return
        self.buf += piece
        if self.start < 0:
            k = self.buf.find(self.KEY)
            if k < 0:
                return
            colon = self.buf.find(":", k + len(self.KEY))
            quote = self.buf.find('"', colon + 1) if colon >= 0 else -1
            if quote < 0:
                return
            self.start = self.pos = quote + 1
        out, i = [], self.pos
        while i < len(self.buf):
            c = self.buf[i]
            if c == '"':
                self.done = True
                break
            if c == "\\":
                if i + 1 >= len(self.buf):
                    break                       # wait for the escaped character
                e = self.buf[i + 1]
                if e == "u":
                    if i + 6 > len(self.buf):
                        break
                    try:
                        out.append(chr(int(self.buf[i + 2:i + 6], 16)))
                    except ValueError:
                        pass
                    i += 6
                    continue
                out.append({"n": "\n", "t": "\t", "r": "", '"': '"', "\\": "\\", "/": "/"}.get(e, e))
                i += 2
                continue
            out.append(c)
            i += 1
        self.pos = i
        if out:
            self.on_text("".join(out))


# ── persistence: checkpointer and the review queue ───────────────────────────

state_url = state_mod.state_url      # where conversations and reviews are kept (sage/state.py)


def make_checkpointer(url: str):
    """A LangGraph checkpointer for `url` (postgresql[+psycopg]://… or sqlite:///path)."""
    if url.startswith("postgresql"):
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
        conninfo = url.replace("postgresql+psycopg://", "postgresql://", 1)
        pool = ConnectionPool(conninfo, max_size=5, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        saver = PostgresSaver(pool)
        saver.setup()
        return saver
    if url.startswith("sqlite"):
        from langgraph.checkpoint.sqlite import SqliteSaver
        path = url.split("sqlite:///", 1)[1] if "sqlite:///" in url else ":memory:"
        return SqliteSaver(sqlite3.connect(path or ":memory:", check_same_thread=False))
    raise ValueError(f"unsupported state URL scheme: {url.split(':', 1)[0]}")


_meta = MetaData()
reviews_table = Table(
    "sage_reviews", _meta,
    Column("review_id", String(120), primary_key=True),   # <thread>:<turn>
    Column("thread_id", String(100), nullable=False, index=True),
    Column("status", String(20), nullable=False, index=True),   # pending | approved | overridden | rejected
    Column("question", Text),
    Column("draft", JSON),
    Column("decision", JSON),
    Column("result", JSON),           # the released answer, for the person who asked
    Column("created_at", DateTime(timezone=True)),
    Column("decided_at", DateTime(timezone=True)),
)
threads_table = Table(
    "sage_threads", _meta,                 # last activity per conversation, for retention
    Column("thread_id", String(100), primary_key=True),
    Column("updated_at", DateTime(timezone=True), nullable=False, index=True),
)


class ReviewQueue:
    """Answers waiting for a reviewer, and the decisions taken (an audit trail)."""

    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True, future=True)
        _meta.create_all(self.engine)

    def add(self, review_id: str, thread_id: str, question: str, draft: Dict) -> None:
        """Idempotent: a resumed step registers its review again."""
        with self.engine.begin() as c:
            if c.execute(select(reviews_table.c.review_id).where(reviews_table.c.review_id == review_id)).first():
                return
            c.execute(reviews_table.insert().values(review_id=review_id, thread_id=thread_id, status="pending",
                                                    question=question, draft=draft,
                                                    created_at=datetime.now(timezone.utc)))

    def decide(self, review_id: str, status: str, decision: Dict) -> None:
        with self.engine.begin() as c:
            c.execute(update(reviews_table).where(reviews_table.c.review_id == review_id)
                      .values(status=status, decision=decision, decided_at=datetime.now(timezone.utc)))

    def set_result(self, review_id: str, result: Dict) -> None:
        with self.engine.begin() as c:
            c.execute(update(reviews_table).where(reviews_table.c.review_id == review_id).values(result=result))

    def get(self, review_id: str) -> Optional[Dict]:
        with self.engine.connect() as c:
            row = c.execute(select(reviews_table).where(reviews_table.c.review_id == review_id)).mappings().first()
        return dict(row) if row else None

    def pending(self, thread_id: Optional[str] = None) -> List[Dict]:
        q = select(reviews_table).where(reviews_table.c.status == "pending")
        if thread_id:
            q = q.where(reviews_table.c.thread_id == thread_id)
        with self.engine.connect() as c:
            rows = c.execute(q.order_by(reviews_table.c.created_at)).mappings().all()
        return [dict(r) for r in rows]

    # ── retention ──

    def touch(self, thread_id: str, when: Optional[datetime] = None) -> None:
        """Record activity on a conversation."""
        when = when or datetime.now(timezone.utc)
        with self.engine.begin() as c:
            done = c.execute(update(threads_table).where(threads_table.c.thread_id == thread_id)
                             .values(updated_at=when)).rowcount
            if not done:
                c.execute(threads_table.insert().values(thread_id=thread_id, updated_at=when))

    def idle_threads(self, cutoff: datetime) -> List[str]:
        """Conversations with no activity since `cutoff` and no answer waiting for a reviewer."""
        waiting = select(reviews_table.c.thread_id).where(reviews_table.c.status == "pending")
        q = select(threads_table.c.thread_id).where(threads_table.c.updated_at < cutoff,
                                                    threads_table.c.thread_id.not_in(waiting))
        with self.engine.connect() as c:
            return [r[0] for r in c.execute(q)]

    def forget(self, thread_ids: List[str], cutoff: datetime) -> int:
        """Delete those conversations' rows, and every decided review older than `cutoff`."""
        with self.engine.begin() as c:
            if thread_ids:
                c.execute(delete(threads_table).where(threads_table.c.thread_id.in_(thread_ids)))
            return c.execute(delete(reviews_table).where(reviews_table.c.status != "pending",
                                                         reviews_table.c.decided_at < cutoff)).rowcount


def _cache_path(s: Dict) -> str:
    """The answer cache key's path: answers given without review are never served in review mode."""
    return "graph+review" if s.get("reviewer_mode") else "graph"


def prune(store: ReviewQueue, checkpointer, days: Optional[int] = None) -> Dict[str, int]:
    """Delete conversations idle for `days` (default SAGE_STATE_RETENTION_DAYS) and decided reviews
    older than that. Answers waiting for a reviewer, and their conversations, are kept."""
    days = retention_days() if days is None else days
    if days <= 0:
        return {"threads": 0, "reviews": 0}
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    idle = store.idle_threads(cutoff)
    for tid in idle:
        checkpointer.delete_thread(tid)
    reviews = store.forget(idle, cutoff)
    if idle or reviews:
        log.info("pruned %d conversations and %d decided reviews older than %d days", len(idle), reviews, days)
    return {"threads": len(idle), "reviews": reviews}


class ReviewDecision(BaseModel):
    """What a reviewer decides about a paused answer."""
    action: Literal["approve", "override", "reject"]
    verdict: Optional[Literal["complies", "violates", "requires_action", "not_covered"]] = None
    risk_level: Optional[Literal["Low", "Medium", "High", "N/A"]] = None
    note: str = Field("", max_length=1000)
    reviewer: str = Field("", max_length=100)


# ── the graph ────────────────────────────────────────────────────────────────

class State(TypedDict, total=False):
    history: List[Dict]               # the conversation (role, content); kept across turns
    raw_question: str
    question: str
    reviewer_mode: bool
    force_fast: bool
    t0: float
    gate_context: str
    route: str
    route_signals: List[str]
    attempt: int
    transcript: list                  # fast: message dicts; full: LangChain messages
    last_text: str                    # fast: the model's last JSON reply
    call: Dict                        # full: the submit_answer call
    answer: Optional[Dict]
    problem: Optional[str]
    prev_answer: Optional[Dict]
    first_checks: List[Dict]
    feedback: Optional[str]
    grounded: Optional[Dict]
    risk: Optional[Dict]
    response: str
    withheld: bool
    review: Optional[Dict]
    usage: Dict[str, int]
    cost: float
    retrieved: List[str]
    contexts: Dict[str, str]
    error: Optional[str]
    result: Optional[Dict]


_PER_TURN = {"gate_context": "", "route": None, "route_signals": [], "attempt": 0, "transcript": None,
             "last_text": "", "call": None, "answer": None, "problem": None, "prev_answer": None,
             "first_checks": [], "feedback": None, "grounded": None, "risk": None, "response": "",
             "withheld": False, "review": None, "cost": 0.0, "retrieved": [], "contexts": {},
             "error": None, "result": None}


class Workflow:
    """The B7 answer path. One instance per pipeline; thread_id = conversation id."""

    def __init__(self, pipeline: core.SAGEPipeline, checkpointer=None, reviews: Optional[ReviewQueue] = None,
                 state_db: Optional[str] = None):
        self.p = pipeline
        url = state_db or state_url()
        self.checkpointer = checkpointer if checkpointer is not None else make_checkpointer(url)
        self.reviews = reviews if reviews is not None else ReviewQueue(url)
        self.graph = self._build().compile(checkpointer=self.checkpointer)
        self._url = url if checkpointer is None else f"custom:{id(self.checkpointer)}"
        self._auto_prune()

    # ── public API ──

    def run(self, question: str, thread_id: str, reviewer_mode: Optional[bool] = None, use_agent: bool = True,
            source: str = "app", client: str = "", emit: Optional[Callable[[Dict], None]] = None) -> Dict:
        """Answer one question in a conversation. Returns the result, or {"status": "pending_review", ...}."""
        inputs = {"raw_question": question, "t0": time.time(), "force_fast": not use_agent,
                  "reviewer_mode": review_mode() if reviewer_mode is None else reviewer_mode,
                  "usage": {"input_tokens": 0, "output_tokens": 0}}
        return self._invoke(inputs, thread_id, question, source, client, emit, use_agent)

    def resume(self, thread_id: str, decision: Dict, source: str = "app", client: str = "",
               emit: Optional[Callable[[Dict], None]] = None) -> Dict:
        """Release a paused answer with a reviewer's decision (ReviewDecision fields)."""
        d = ReviewDecision(**decision).model_dump()
        waiting = self.reviews.pending(thread_id)
        if not waiting:
            raise LookupError(f"no answer waits for review in conversation {thread_id}")
        question = (self.graph.get_state(self._cfg(thread_id)).values or {}).get("raw_question", "")
        result = self._invoke(Command(resume=d), thread_id, question, source, client, emit, True)
        self.reviews.set_result(waiting[0]["review_id"],
                                {k: v for k, v in result.items() if k not in ("contexts", "usage")})
        return result

    def stream(self, question: str, thread_id: str, **kw) -> Iterator[Dict]:
        """run(), yielding events as they happen: step, search, token, reset, then result or error."""
        events: "queue.Queue[Optional[Dict]]" = queue.Queue()

        def work():
            try:
                events.put({"type": "result", "result": self.run(question, thread_id, emit=events.put, **kw)})
            except Exception as e:      # reported to the client; the server keeps running
                log.exception("workflow stream failed")
                events.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                events.put(None)

        threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
        while (ev := events.get()) is not None:
            yield ev

    def prune(self, days: Optional[int] = None) -> Dict[str, int]:
        return prune(self.reviews, self.checkpointer, days)

    def _auto_prune(self) -> None:
        """At most once an hour per state store; never blocks start-up on an error."""
        with _prune_lock:
            if time.time() - _last_prune.get(self._url, 0) < PRUNE_EVERY_S:
                return
            _last_prune[self._url] = time.time()
        try:
            self.prune()
        except Exception:
            log.exception("state pruning failed")

    def history(self, thread_id: str) -> List[Dict]:
        return list((self.graph.get_state(self._cfg(thread_id)).values or {}).get("history") or [])

    # ── internals ──

    @staticmethod
    def _cfg(thread_id: str) -> Dict:
        return {"configurable": {"thread_id": thread_id}}

    def _invoke(self, inputs, thread_id: str, question: str, source: str, client: str,
                emit: Optional[Callable[[Dict], None]], use_agent: bool) -> Dict:
        version = prompt_versions.version_id()
        retrieved: List[str] = []
        shown: Dict[str, str] = {}
        tokens = [core._RETRIEVED.set(retrieved), core._SHOWN.set(shown), _EMIT.set(emit),
                  core._ON_SEARCH.set((lambda q, ids: _emit({"type": "search", "query": q, "sections": ids}))
                                      if emit else None)]
        req_token = core._REQUEST.set(core.RequestScope())
        try:
            with obs.trace_query(question, session_id=thread_id,
                                 user_hash=store_mod.hash_client(client) if client else None, source=source,
                                 prompt_version=version,
                                 metadata={"corpus": self.p.company_name, "workflow": "graph"}) as trace:
                t = _TRACE.set(trace)
                try:
                    out = self.graph.invoke(inputs, self._cfg(thread_id))
                finally:
                    _TRACE.reset(t)
                try:
                    self.reviews.touch(thread_id)
                except Exception:       # retention bookkeeping must not cost the user their answer
                    log.exception("could not record thread activity")
                pending = out.get("__interrupt__")
                if pending:
                    value = pending[0].value
                    _emit({"type": "review", "thread_id": thread_id, "review": value})
                    return {"status": "pending_review", "thread_id": thread_id, **value}
                result = dict(out["result"])
                result["retrieved"] = out.get("retrieved") or list(retrieved) or list(result.get("retrieved") or [])
                result["contexts"] = out.get("contexts") or dict(shown)
                result["prompt_version"] = version
                result["trace_id"] = trace.trace_id
                result["timings_ms"] = core.timings_of(result.get("latency") or 0.0)
                trace.finish(output={k: result.get(k) for k in ("risk_level", "citations", "refused_reason",
                                                                 "retrieved", "tokens", "cost_usd", "route")},
                             level="ERROR" if result.get("refused_reason") == "error" else None)
        finally:
            core._RETRIEVED.reset(tokens[0])
            core._SHOWN.reset(tokens[1])
            _EMIT.reset(tokens[2])
            core._ON_SEARCH.reset(tokens[3])
            core._REQUEST.reset(req_token)
        session = core.SAGEConversationSession(thread_id)
        result["query_id"] = self.p._log(out.get("question") or question, session, use_agent, source, client, result)
        result["status"] = "answered"
        if not result.get("cache") and isinstance(inputs, dict):     # not on resume: a reviewed answer
            self.p._cache_store(out.get("question") or question, _cache_path(inputs),
                                len(out.get("history") or []) > 2, result)
        return result

    def _build(self) -> StateGraph:
        g = StateGraph(State)
        for name in ("start", "retrieve", "route", "analyze", "verify", "score_risk", "output_guard",
                     "review", "finish"):
            g.add_node(name, getattr(self, "_" + name))
        g.set_entry_point("start")
        g.add_conditional_edges("start", lambda s: "finish" if s.get("result") else "retrieve")
        g.add_conditional_edges("retrieve", lambda s: "finish" if s.get("result") else "route")
        g.add_edge("route", "analyze")
        g.add_edge("analyze", "verify")
        g.add_conditional_edges("verify", self._after_verify)
        g.add_edge("score_risk", "output_guard")
        g.add_edge("output_guard", "review")
        g.add_edge("review", "finish")
        g.add_edge("finish", END)
        return g

    @staticmethod
    def _after_verify(s: State) -> str:
        if s.get("error"):
            return "finish"
        if s.get("grounded") is None:
            return "analyze"           # one retry with the failed quotes
        return "score_risk"

    def _session(self, s: State, thread_id: str) -> core.SAGEConversationSession:
        session = core.SAGEConversationSession(thread_id)
        session.history = list(s.get("history") or [])
        return session

    # ── nodes ──

    def _start(self, s: State, config) -> Dict:
        _emit({"type": "step", "step": "guards"})
        q = core.sanitize_query(s["raw_question"])
        out = {**_PER_TURN, "question": q, "usage": {"input_tokens": 0, "output_tokens": 0}}
        trace = _TRACE.get() or obs.Trace()
        refused = self.p._input_refusal(s["raw_question"], s["t0"], trace)
        if refused is not None:
            out["result"] = refused
        elif not s.get("history"):                     # B8: a first question asked before
            session = self._session(s, config["configurable"]["thread_id"])
            cached = self.p._cache_lookup(q, session, _cache_path(s), trace, s["t0"])
            if cached is not None:
                _emit({"type": "step", "step": "cache"})
                out.update(result={**cached, "workflow": "graph", "thread_id": config["configurable"]["thread_id"]},
                           history=session.history)
        return out

    def _retrieve(self, s: State, config) -> Dict:
        _emit({"type": "step", "step": "retrieve"})
        trace = _TRACE.get() or obs.Trace()
        with trace.span("retrieval", as_type="retriever", input=s["question"]) as span:
            context = self.p._rag_search(s["question"], rerank=False)
            if span is not None:
                span.update(output=core.context_ids(context))
        if context == self.p.NO_CONTEXT_SIGNAL:
            session = self._session(s, config["configurable"]["thread_id"])
            return {"result": self.p._no_context(s["question"], session, s["t0"]), "history": session.history}
        return {"gate_context": context}

    def _route(self, s: State) -> Dict:
        r = (router.Route(router.FAST, ["direct path requested"]) if s.get("force_fast")
             else router.decide(s["question"], s.get("gate_context", "")))
        _emit({"type": "step", "step": "route", "route": r.path, "signals": r.signals})
        return {"route": r.path, "route_signals": r.signals}

    def _analyze(self, s: State) -> Dict:
        attempt = s.get("attempt", 0) + 1
        _emit({"type": "step", "step": "analyze", "attempt": attempt, "route": s["route"]})
        if attempt > 1:
            _emit({"type": "reset", "reason": "checking quotes again"})
        usage = dict(s["usage"])
        trace = _TRACE.get() or obs.Trace()
        history = list(s.get("history") or [])[-HISTORY_MESSAGES:]
        try:
            if s["route"] == router.FAST:
                if attempt == 1:
                    context = self.p._rag_search(s["question"], rerank=True)
                    msgs = self.p._direct_messages(context, history, s["question"])
                else:
                    msgs = list(s["transcript"]) + [{"role": "assistant", "content": s["last_text"]},
                                                    {"role": "user", "content": s["feedback"]}]
                stream = AnswerStream(lambda t: _emit({"type": "token", "text": t})) if _EMIT.get() else None
                text, cost = self.p._direct_completion(msgs, usage, trace,
                                                       on_text=stream.feed if stream else None)
                answer = grounding.ComplianceAnswer.model_validate_json(text)
                return {"attempt": attempt, "transcript": msgs, "last_text": text, "answer": answer.model_dump(),
                        "problem": None, "usage": usage, "cost": s.get("cost", 0.0) + cost}
            if attempt == 1:
                prior = [HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
                         for m in history]
                inputs = prior + [HumanMessage(content=s["question"])]
            else:
                inputs = self.p._agent_feedback(s["transcript"], s["call"], s["feedback"])
            msgs, call = self.p._agent_attempt(inputs, usage, trace)
            answer, problem = self.p._parse_call(call)
            return {"attempt": attempt, "transcript": msgs, "call": call,
                    "answer": answer.model_dump() if answer else None, "problem": problem, "usage": usage}
        except Exception as e:     # incl. budget.BudgetExceeded mid-answer
            log.warning("workflow answer failed: %s: %s", type(e).__name__, e)
            return {"attempt": attempt, "usage": usage,
                    "error": f"[{'Agent' if s['route'] == router.FULL else 'API'} error: {e}]"}

    def _verify(self, s: State) -> Dict:
        if s.get("error"):
            return {}
        _emit({"type": "step", "step": "verify"})
        attempt = s["attempt"]
        if s.get("answer") is None:                      # invalid submit_answer arguments
            if attempt == 1:
                return {"feedback": s.get("problem") or "The answer was invalid.", "first_checks": []}
            if s.get("prev_answer") is None:
                return {"error": f"[Agent error: {s.get('problem')}]"}
            answer = grounding.ComplianceAnswer(**s["prev_answer"])   # keep the first answer
        else:
            answer = grounding.ComplianceAnswer(**s["answer"])
        checks = self.p._ground(answer)
        if attempt == 1 and (s.get("problem") or any(not k.verified for k in checks)):
            return {"feedback": s.get("problem") or grounding.feedback(checks),
                    "first_checks": [_check_out(k) for k in checks], "prev_answer": s.get("answer")}
        first = checks if attempt == 1 else [_check_in(k) for k in s.get("first_checks") or []]
        g = grounding.finalise(answer, checks, first, attempt > 1, self.p._contact())
        return {"grounded": _grounded_out(g), "retrieved": list(core._RETRIEVED.get() or []),
                "contexts": dict(core._SHOWN.get() or {})}

    def _score_risk(self, s: State) -> Dict:
        a = s["grounded"]["answer"]
        rc = risk.check(a["verdict"], a["risk_level"], a["answer"])
        _emit({"type": "step", "step": "score_risk", "flags": rc.flags})
        return {"risk": rc.to_dict()}

    def _output_guard(self, s: State) -> Dict:
        g = _grounded_in(s["grounded"])
        text, g2, withheld = self.p._output_guard(grounding.render(g), g)
        return {"response": text, "withheld": withheld, "grounded": _grounded_out(g2) if g2 else None}

    def _review(self, s: State, config) -> Dict:
        g = s.get("grounded")
        flags = (s.get("risk") or {}).get("flags") or []
        if not (s.get("reviewer_mode") and g and not s.get("withheld") and not g["abstained"]
                and (g["answer"]["verdict"] == "violates" or flags)):
            return {}
        thread_id = config["configurable"]["thread_id"]
        review_id = f"{thread_id}:{len(s.get('history') or []) // 2 + 1}"
        a = g["answer"]
        draft = {"review_id": review_id, "question": s["question"], "verdict": a["verdict"],
                 "risk_level": a["risk_level"], "answer": a["answer"], "reasoning": a["reasoning"],
                 "citations": [k["citation"] for k in g["checks"]], "flags": flags,
                 "why": "verdict is violates" if a["verdict"] == "violates" else "the risk check flagged it"}
        self.reviews.add(review_id, thread_id, s["question"], draft)      # idempotent: this step reruns on resume
        _emit({"type": "step", "step": "review", "review_id": review_id})
        d = ReviewDecision(**interrupt(draft))
        record = {**d.model_dump(), "review_id": review_id, "original_verdict": a["verdict"],
                  "original_risk_level": a["risk_level"], "decided_at": datetime.now(timezone.utc).isoformat()}
        grounded = _grounded_in(g)
        if d.action == "reject":
            self.reviews.decide(review_id, "rejected", record)
            return {"review": record, "grounded": None,
                    "response": REJECTED_TEXT.format(contact=self.p._contact())}
        status = "approved"
        if d.action == "override":
            changes = {k: v for k, v in (("verdict", d.verdict), ("risk_level", d.risk_level)) if v}
            if changes:
                grounded.answer = grounded.answer.model_copy(update=changes)
                status = "overridden"
        self.reviews.decide(review_id, status, record)
        note = f"\n\nReviewed{' by ' + d.reviewer if d.reviewer else ''}: {status}" + (f". {d.note}" if d.note else ".")
        return {"review": record, "grounded": _grounded_out(grounded), "response": grounding.render(grounded) + note}

    def _finish(self, s: State, config) -> Dict:
        if s.get("result"):
            return {}
        _emit({"type": "step", "step": "finish"})
        session = self._session(s, config["configurable"]["thread_id"])
        usage = s["usage"]
        tokens = usage["input_tokens"] + usage["output_tokens"]
        cost = s.get("cost") or 0.0
        if s.get("route") == router.FULL and tokens:
            # LangGraph made the agent's calls, so their cost is recorded here, as on the agent path
            cost = llm_layer.cost_usd(llm_layer.model_for("agent"), usage["input_tokens"], usage["output_tokens"],
                                      usage.get("cached_tokens", 0))
            budget.record(self.p.api_key, cost)
        if s.get("error"):
            raw, g, withheld = s["error"], None, False
        else:
            g = _grounded_in(s["grounded"]) if s.get("grounded") else None
            raw, withheld = s["response"], s.get("withheld", False)
        result = self.p._finish(s["question"], session, raw, g, True, usage, tokens, cost, withheld, s["t0"])
        result.update({"workflow": "graph", "route": s.get("route"), "route_signals": s.get("route_signals"),
                       "risk_check": s.get("risk"), "review": s.get("review"),
                       "thread_id": config["configurable"]["thread_id"]})
        if s.get("review") and s["review"]["action"] == "reject":
            result["refused_reason"] = "reviewer"
        return {"result": result, "history": session.history}


def main(argv: Optional[List[str]] = None) -> None:
    """python -m sage.workflow prune [--days N]: apply the retention limit to the state store now."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m sage.workflow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prune", help="delete idle conversations and old decided reviews")
    pr.add_argument("--days", type=int, default=None, help="default: SAGE_STATE_RETENTION_DAYS (30)")
    args = ap.parse_args(argv)
    url = state_url()
    print(json.dumps(prune(ReviewQueue(url), make_checkpointer(url), args.days)))


if __name__ == "__main__":
    main()
