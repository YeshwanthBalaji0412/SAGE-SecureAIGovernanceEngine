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

Endpoints:
    GET  /healthz    liveness + configuration summary (no auth, no model call)
    POST /v1/query   ask a question; header X-Invite-Code required when invite codes are set
                     (429 when rate limited, 503 when the spending cap is reached)
"""
from __future__ import annotations

import logging
import os
import secrets
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse

from sage import access, budget
from sage import escalation as esc
from sage import llm
from sage.core import SAGEConversationSession, SAGEPipeline

log = logging.getLogger("sage.api")

API_VERSION = "1.1.0"
MAX_QUESTION_CHARS = 1200  # same cap as core.sanitize_query


# ── settings ──────────────────────────────────────────────────────────────────

# Same rules as the UI (sage/access.py)
_invite_codes = access.invite_codes
_rate_limit = access.rate_limit
_valid_invite = access.valid_invite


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


class Escalation(BaseModel):
    recommended: bool
    contact: str
    reason: str


class QueryResponse(BaseModel):
    session_id: str
    audit_id: Optional[str]
    blocked: bool
    grounded: bool
    answer: str
    response: str
    risk_level: str
    citations: List[str]
    confidence: int
    severity: int
    conflicts: List[Dict[str, Any]]
    escalation: Escalation
    disclaimer: str
    latency_s: float
    tokens: int


# ── app ───────────────────────────────────────────────────────────────────────

def create_app(pipeline_factory: Callable[[], SAGEPipeline] = build_default_pipeline) -> FastAPI:
    limiter = Limiter(key_func=_rate_key, default_limits=[])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline_factory()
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
        }

    @app.post("/v1/query", response_model=QueryResponse, dependencies=[Depends(require_invite)])
    @limiter.limit(_rate_limit)
    def query(request: Request, body: QueryRequest) -> QueryResponse:
        session = request.app.state.sessions.get(body.session_id, owner=_rate_key(request))
        try:
            result = request.app.state.pipeline.query(body.question, session, use_agent=body.use_agent)
        except Exception:
            log.exception("pipeline failure")
            raise HTTPException(status_code=502, detail="SAGE could not answer right now. Try again later.")
        if result.get("budget_exceeded"):
            raise HTTPException(status_code=503, detail=result.get("response", "Spending limit reached."))
        text = result.get("response", "")
        if text.startswith(("[Agent error", "[API error")):
            log.error("model call failed: %s", text[:500])  # server log only; never echoed to clients
            raise HTTPException(status_code=502, detail="SAGE could not answer right now. Try again later.")
        return QueryResponse(
            session_id=session.session_id,
            audit_id=result.get("audit_id"),
            blocked=bool(result.get("blocked")),
            grounded=result.get("grounded", True) is not False,
            answer=result.get("answer") or text,
            response=text,
            risk_level=result.get("risk_level", "Unknown"),
            citations=result.get("citations", []),
            confidence=int((result.get("confidence") or {}).get("score", 0)),
            severity=int((result.get("severity") or {}).get("score", 0)),
            conflicts=result.get("conflicts", []),
            escalation=Escalation(**esc.escalation(result)),
            disclaimer=esc.disclaimer(),
            latency_s=float(result.get("latency", 0.0)),
            tokens=int(result.get("tokens", 0)),
        )

    return app


app = create_app()
