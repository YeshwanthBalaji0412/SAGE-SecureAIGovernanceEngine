"""
SAGE HTTP API (FastAPI). Run locally:

    cd app && uvicorn api:app --port 8000

Configuration (environment variables):
    OPENAI_API_KEY          key for openai/* models (server-side only; clients never send keys)
    SAGE_MODEL_*            model per role, see sage/llm.py
    SAGE_CORPUS             built-in demo corpus to serve (default: technova)
    SAGE_INVITE_CODES       comma-separated invite codes; if unset, the API is open (local dev only)
    SAGE_RATE_LIMIT         slowapi limit per invite code, or per IP without one (default: 10/minute;200/day)
    SAGE_MAX_DAILY_USD, SAGE_MAX_MONTHLY_USD   spending cap on the server key, see sage/budget.py
    SAGE_ESCALATION_CONTACT, SAGE_DISCLAIMER   see sage/escalation.py
    SAGE_MAX_SESSIONS       conversation sessions kept in memory, least recent dropped (default: 500)
    SAGE_DATABASE_URL, LANGFUSE_*   query log and tracing, see sage/store.py and sage/observability.py
    SAGE_WORKFLOW=graph     B7 workflow (sage/workflow.py): router, review, streaming; conversations kept
                            by a checkpointer, so they survive restarts
    SAGE_REVIEW_MODE=1      with the workflow: a "violates" verdict (or one the risk check flags) waits
                            for a reviewer before it is released
    SAGE_REVIEWER_TOKENS    "name:token,name:token": who may list and decide reviews (header
                            X-Reviewer-Token). Unset: the review endpoints are off

Endpoints:
    GET  /healthz    liveness + configuration summary (no auth, no model call)
    POST /v1/query   ask a question; header X-Invite-Code required when invite codes are set
                     (429 when rate limited, 503 when the spending cap is reached)
    POST /v1/feedback  👍/👎 (+ optional comment) on an answer you received; needs the query log
    POST /v1/query/stream   (workflow) the same answer as server-sent events: step, search, token,
                            reset, review, then result (a QueryResponse) or error
    GET  /v1/answers/{review_id}   (workflow) the asker collects an answer released by a reviewer
    GET  /v1/reviews        (reviewer token) answers waiting for review
    POST /v1/reviews/{review_id}   (reviewer token) approve, override the verdict, or reject
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse, StreamingResponse

from sage import access, budget, guards
from sage import escalation as esc
from sage import llm
from sage import observability as obs
from sage import store as store_mod
from sage import workflow as wf_mod
from sage.core import SAGEConversationSession, SAGEPipeline

log = logging.getLogger("sage.api")

API_VERSION = "1.4.0"   # 1.2: verdict, abstained, checked_citations, removed_citations (B4); 1.3: refused_reason (B5)
#                         1.4: status, route, review_id, streaming, reviews (B7)
REVIEW_WAIT_TEXT = ("This answer is waiting for a reviewer. Collect it with GET /v1/answers/{review_id} "
                    "once it has been reviewed.")
MAX_QUESTION_CHARS = 1200  # same cap as core.sanitize_query


# ── settings ──────────────────────────────────────────────────────────────────

# Same rules as the UI (sage/access.py)
_invite_codes = access.invite_codes
_rate_limit = access.rate_limit
_valid_invite = access.valid_invite


def _reviewer_tokens() -> Dict[str, str]:
    """token -> reviewer name, from SAGE_REVIEWER_TOKENS ("name:token,...")."""
    out = {}
    for item in os.environ.get("SAGE_REVIEWER_TOKENS", "").split(","):
        name, _, token = item.strip().partition(":")
        if name and len(token) >= 16:
            out[token] = name
    return out


def _thread_id(owner: str, session_id: str) -> str:
    """A conversation's checkpoint key: the caller's identity (hashed) and its session id, so one
    caller can never resume another's conversation, even with the same session id."""
    return hashlib.sha256(owner.encode()).hexdigest()[:16] + "-" + session_id


def _rate_key(request: Request) -> str:
    """Rate-limit per invite code when one is presented and valid, otherwise per client IP."""
    code = request.headers.get("x-invite-code")
    return f"invite:{code}" if _valid_invite(code) else f"ip:{get_remote_address(request)}"


# ── pipeline construction ─────────────────────────────────────────────────────

def build_default_pipeline() -> SAGEPipeline:
    from sage.prompts import build_system_prompt, detect_org_type
    from sage.rag import DEMO_ORGANIZATIONS, load_demo

    org_key = os.environ.get("SAGE_CORPUS", "technova")
    org = DEMO_ORGANIZATIONS[org_key]
    api_key = os.environ.get("OPENAI_API_KEY", "")
    chunks, lookup, collection, _ = load_demo(org_key, api_key)
    corpus_text = "\n\n".join(c["text"] for c in chunks)
    return SAGEPipeline(
        api_key=api_key,
        system_prompt=build_system_prompt(corpus_text, org["name"], org_type=detect_org_type(corpus_text)),
        section_lookup=lookup,
        collection=collection,
        chunks=chunks,
        company_name=org["name"],
    )


class SessionStore:
    """
    Bounded in-memory conversation sessions (least recently used dropped first).

    Only server-issued session ids are honoured, and each session belongs to the
    caller that created it (invite code, or IP without one). An unknown id, or
    another caller's id, starts a fresh session instead of joining it.
    """

    def __init__(self, max_sessions: int):
        self.max = max_sessions
        self._sessions: "OrderedDict[str, tuple[str, SAGEConversationSession]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: Optional[str], owner: str = "") -> SAGEConversationSession:
        with self._lock:
            entry = self._sessions.get(session_id) if session_id else None
            if entry and secrets.compare_digest(entry[0].encode(), owner.encode()):
                self._sessions.move_to_end(session_id)
                return entry[1]
            sess = SAGEConversationSession(session_id=uuid.uuid4().hex)
            self._sessions[sess.session_id] = (owner, sess)
            while len(self._sessions) > self.max:
                self._sessions.popitem(last=False)
            return sess


# ── schemas ───────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    session_id: Optional[str] = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    use_agent: bool = True


class FeedbackRequest(BaseModel):
    query_id: str = Field(..., min_length=1, max_length=32, pattern=r"^[a-f0-9]+$")
    rating: Literal["up", "down"]
    comment: Optional[str] = Field(None, max_length=store_mod.MAX_COMMENT_CHARS)


class Escalation(BaseModel):
    recommended: bool
    contact: str
    reason: str


class CheckedCitation(BaseModel):
    """A citation whose quote was checked word for word against the cited section."""
    policy_id: str
    section: str
    quote: str
    verified: bool
    reason: str
    source: Optional[str] = None
    page: Optional[int] = None
    retrieved: bool = False


class ReviewRequest(BaseModel):
    action: Literal["approve", "override", "reject"]
    verdict: Optional[Literal["complies", "violates", "requires_action", "not_covered"]] = None
    risk_level: Optional[Literal["Low", "Medium", "High", "N/A"]] = None
    note: str = Field("", max_length=1000)


class QueryResponse(BaseModel):
    # answered, or pending_review (workflow with review mode: collect the answer later)
    status: Literal["answered", "pending_review"] = "answered"
    review_id: Optional[str] = None
    route: Optional[Literal["fast", "full"]] = None     # workflow only
    session_id: str
    query_id: Optional[str] = None
    audit_id: Optional[str]
    blocked: bool
    # why no policy answer was given: injection, off_topic, leak (answer withheld), no_context,
    # no_evidence (no quote verified); None for an answer
    refused_reason: Optional[str] = None
    grounded: bool
    answer: str
    response: str
    risk_level: str
    verdict: Optional[Literal["complies", "violates", "requires_action", "not_covered"]] = None
    abstained: bool = False
    citations: List[str]
    checked_citations: List[CheckedCitation] = []
    removed_citations: List[CheckedCitation] = []
    confidence: int
    severity: int
    conflicts: List[Dict[str, Any]]
    escalation: Escalation
    disclaimer: str
    latency_s: float
    tokens: int


def _check_result(result: Dict) -> None:
    """Raise the HTTP error for a result that is not an answer (spending cap, model failure)."""
    if result.get("budget_exceeded"):
        raise HTTPException(status_code=503, detail=result.get("response", "Spending limit reached."))
    if result.get("response", "").startswith(("[Agent error", "[API error")):
        log.error("model call failed: %s", result["response"][:500])  # server log only; never echoed to clients
        raise HTTPException(status_code=502, detail="SAGE could not answer right now. Try again later.")


def _respond(result: Dict, session_id: str) -> "QueryResponse":
    if result.get("status") == "pending_review":
        return QueryResponse(
            status="pending_review", review_id=result.get("review_id"), route=None, session_id=session_id,
            audit_id=None, blocked=False, grounded=True, answer="",
            response=REVIEW_WAIT_TEXT.replace("{review_id}", result.get("review_id", "")),
            risk_level="N/A", citations=[], confidence=0, severity=0, conflicts=[],
            escalation=Escalation(recommended=False, contact=esc.escalation_contact(),
                                  reason="Waiting for a reviewer."),
            disclaimer=esc.disclaimer(), latency_s=0.0, tokens=0)
    _check_result(result)
    text = result.get("response", "")
    return QueryResponse(
        status="answered",
        review_id=(result.get("review") or {}).get("review_id"),
        route=result.get("route"),
        session_id=session_id,
        query_id=result.get("query_id"),
        audit_id=result.get("audit_id"),
        blocked=bool(result.get("blocked")),
        refused_reason=result.get("refused_reason"),
        grounded=result.get("grounded", True) is not False,
        answer=result.get("answer") or text,
        response=text,
        risk_level=result.get("risk_level", "Unknown"),
        verdict=result.get("verdict"),
        abstained=bool(result.get("abstained")),
        citations=result.get("citations", []),
        checked_citations=[CheckedCitation(**c) for c in (result.get("grounding") or {}).get("citations", [])],
        removed_citations=[CheckedCitation(**c) for c in
                           (result.get("grounding") or {}).get("rejected_citations", [])],
        confidence=int((result.get("confidence") or {}).get("score", 0)),
        severity=int((result.get("severity") or {}).get("score", 0)),
        conflicts=result.get("conflicts", []),
        escalation=Escalation(**esc.escalation(result)),
        disclaimer=esc.disclaimer(),
        latency_s=float(result.get("latency", 0.0)),
        tokens=int(result.get("tokens", 0)),
    )


# ── app ───────────────────────────────────────────────────────────────────────

def create_app(pipeline_factory: Callable[[], SAGEPipeline] = build_default_pipeline,
               workflow_factory: Callable[[SAGEPipeline], Any] = lambda p: wf_mod.Workflow(p)) -> FastAPI:
    limiter = Limiter(key_func=_rate_key, default_limits=[])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline_factory()
        app.state.workflow = workflow_factory(app.state.pipeline) if wf_mod.enabled() else None
        guards.warm()
        app.state.sessions = SessionStore(int(os.environ.get("SAGE_MAX_SESSIONS", "500")))
        if not _invite_codes():
            log.warning("SAGE_INVITE_CODES is not set: the API is open. Use this for local development only.")
        if not budget.enabled():
            log.warning("No spending cap (SAGE_MAX_DAILY_USD / SAGE_MAX_MONTHLY_USD). Use this for local development only.")
        yield

    app = FastAPI(title="SAGE API", version=API_VERSION, lifespan=lifespan,
                  docs_url="/docs", redoc_url=None)
    app.state.limiter = limiter
    app.add_middleware(SlowAPIMiddleware)

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limited(request: Request, exc: RateLimitExceeded):
        return JSONResponse(status_code=429, content={"detail": f"Rate limit exceeded ({exc.detail}). Try again later."})

    def require_invite(x_invite_code: Optional[str] = Header(None)) -> None:
        if _invite_codes() and not _valid_invite(x_invite_code):
            raise HTTPException(status_code=401, detail="A valid X-Invite-Code header is required.")

    @app.get("/healthz")
    @limiter.exempt
    def healthz(request: Request) -> Dict[str, Any]:
        pipeline = getattr(request.app.state, "pipeline", None)
        return {
            "status": "ok",
            "version": API_VERSION,
            "corpus": getattr(pipeline, "company_name", None),
            "vector_index": getattr(pipeline, "collection", None) is not None,
            "models": {role: llm.model_for(role) for role in llm.DEFAULT_MODELS},
            "auth": "invite" if _invite_codes() else "open",
            "spending_cap": budget.caps() if budget.enabled() else None,
            "query_log": store_mod.enabled(),
            "tracing": obs.enabled(),
            "workflow": "graph" if getattr(request.app.state, "workflow", None) is not None else "agent",
            "review_mode": wf_mod.review_mode() if getattr(request.app.state, "workflow", None) else False,
        }

    @app.post("/v1/query", response_model=QueryResponse, dependencies=[Depends(require_invite)])
    @limiter.limit(_rate_limit)
    def query(request: Request, body: QueryRequest) -> QueryResponse:
        workflow = request.app.state.workflow
        if workflow is not None:
            session_id = body.session_id or uuid.uuid4().hex
            try:
                result = workflow.run(body.question, _thread_id(_rate_key(request), session_id),
                                      use_agent=body.use_agent, source="api", client=_rate_key(request))
            except Exception:
                log.exception("workflow failure")
                raise HTTPException(status_code=502, detail="SAGE could not answer right now. Try again later.")
            return _respond(result, session_id)
        session = request.app.state.sessions.get(body.session_id, owner=_rate_key(request))
        try:
            result = request.app.state.pipeline.query(body.question, session, use_agent=body.use_agent,
                                                      source="api", client=_rate_key(request))
        except Exception:
            log.exception("pipeline failure")
            raise HTTPException(status_code=502, detail="SAGE could not answer right now. Try again later.")
        return _respond(result, session.session_id)

    def require_workflow(request: Request):
        if request.app.state.workflow is None:
            raise HTTPException(status_code=404, detail="Not available: the server runs without SAGE_WORKFLOW=graph.")
        return request.app.state.workflow

    def require_reviewer(request: Request, x_reviewer_token: Optional[str] = Header(None)) -> str:
        require_workflow(request)
        tokens = _reviewer_tokens()
        if not tokens:
            raise HTTPException(status_code=404, detail="Review is off: SAGE_REVIEWER_TOKENS is not set.")
        for token, name in tokens.items():
            if x_reviewer_token and secrets.compare_digest(token.encode(), x_reviewer_token.encode()):
                return name
        raise HTTPException(status_code=401, detail="A valid X-Reviewer-Token header is required.")

    @app.post("/v1/query/stream", dependencies=[Depends(require_invite)])
    @limiter.limit(_rate_limit)
    def query_stream(request: Request, body: QueryRequest):
        workflow = require_workflow(request)
        session_id = body.session_id or uuid.uuid4().hex
        owner = _rate_key(request)

        def events():
            for ev in workflow.stream(body.question, _thread_id(owner, session_id), use_agent=body.use_agent,
                                      source="api", client=owner):
                kind = ev["type"]
                if kind == "result":
                    try:
                        data = _respond(ev["result"], session_id).model_dump()
                    except HTTPException as e:
                        kind, data = "error", {"status": e.status_code, "detail": e.detail}
                elif kind == "error":       # details stay in the server log
                    data = {"status": 502, "detail": "SAGE could not answer right now. Try again later."}
                else:
                    data = {k: v for k, v in ev.items() if k != "type"}
                yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/v1/answers/{review_id}", response_model=QueryResponse, dependencies=[Depends(require_invite)])
    @limiter.limit(_rate_limit)
    def reviewed_answer(request: Request, review_id: str) -> QueryResponse:
        workflow = require_workflow(request)
        row = workflow.reviews.get(review_id[:120])
        prefix = _thread_id(_rate_key(request), "")
        if row is None or not row["thread_id"].startswith(prefix):   # another caller's: same reply, no oracle
            raise HTTPException(status_code=404, detail="No answer with that review_id for this caller.")
        session_id = row["thread_id"][len(prefix):]
        if row["status"] == "pending" or not row.get("result"):
            return _respond({"status": "pending_review", "review_id": review_id}, session_id)
        return _respond(row["result"], session_id)

    @app.get("/v1/reviews")
    @limiter.limit(_rate_limit)
    def list_reviews(request: Request, reviewer: str = Depends(require_reviewer)) -> List[Dict[str, Any]]:
        return [{"review_id": r["review_id"], "question": r["question"], "draft": r["draft"],
                 "created_at": r["created_at"].isoformat() if r.get("created_at") else None}
                for r in request.app.state.workflow.reviews.pending()]

    @app.post("/v1/reviews/{review_id}", response_model=QueryResponse)
    @limiter.limit(_rate_limit)
    def decide_review(request: Request, review_id: str, body: ReviewRequest,
                      reviewer: str = Depends(require_reviewer)) -> QueryResponse:
        workflow = request.app.state.workflow
        row = workflow.reviews.get(review_id[:120])
        if row is None or row["status"] != "pending":
            raise HTTPException(status_code=404, detail="No answer with that review_id is waiting for review.")
        try:
            result = workflow.resume(row["thread_id"], {**body.model_dump(), "reviewer": reviewer}, source="api")
        except LookupError:
            raise HTTPException(status_code=404, detail="No answer with that review_id is waiting for review.")
        except Exception:
            log.exception("review failure")
            raise HTTPException(status_code=502, detail="The review could not be applied. Try again later.")
        return _respond(result, row["thread_id"].split("-", 1)[1])

    @app.post("/v1/feedback", status_code=204, dependencies=[Depends(require_invite)])
    @limiter.limit(_rate_limit)
    def feedback(request: Request, body: FeedbackRequest) -> None:
        if not store_mod.enabled():
            raise HTTPException(status_code=503, detail="Feedback is not being recorded on this server.")
        rating = 1 if body.rating == "up" else -1
        try:
            q = store_mod.get_store().add_feedback(body.query_id, rating, _rate_key(request), body.comment or "")
        except Exception:
            log.exception("feedback write failed")
            raise HTTPException(status_code=503, detail="Feedback could not be saved. Try again later.")
        if q is None:  # unknown id, or an answer given to someone else: same reply, no oracle
            raise HTTPException(status_code=404, detail="No answer with that query_id for this caller.")
        obs.score_feedback(q.get("trace_id"), rating, body.comment)

    return app


app = create_app()
