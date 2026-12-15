"""
Durable query and feedback log (SQLAlchemy Core: Postgres in use, SQLite in tests).

    SAGE_DATABASE_URL   e.g. postgresql+psycopg://user:pass@host:5432/sage
                        (local: `make obs-up`; later a hosted Postgres such as Neon
                        or Supabase is the same URL with their host). Unset = no log.
    SAGE_LOG_SALT       secret salt for hashing client identities (IP / invite code).
                        Unset = a random salt per process, so identities can't be
                        linked across restarts.

One row per answered, blocked or refused question: the question, the answer, the
retrieved sections, verdict, latency, tokens, cost, model, prompt version and the
Langfuse trace ID. Clients are stored only as a salted hash. Logging never breaks
answering: a database error is logged and the answer is still returned.
"""
from __future__ import annotations

import hashlib
import logging
import os
import secrets
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, MetaData,
                        SmallInteger, String, Table, Text, UniqueConstraint, create_engine,
                        insert, inspect, select, text, update)
from sqlalchemy.engine import Engine

log = logging.getLogger("sage.store")

metadata = MetaData()

queries = Table(
    "sage_queries", metadata,
    Column("id", String(32), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("source", String(16), nullable=False),            # ui | api | mcp | eval | app
    Column("session_id", String(64)),
    Column("client_hash", String(32), index=True),
    Column("corpus", String(128)),
    Column("question", Text, nullable=False),
    Column("answer", Text),
    Column("risk_level", String(16)),
    Column("grounded", Boolean),
    Column("blocked", Boolean, default=False),
    Column("refused_reason", String(32)),                     # injection | no_context | budget | error | no_evidence
    Column("retrieved", JSON),                                # ["POL-RW-2025 §4.2", ...] in rank order
    Column("citations", JSON),
    Column("unverified_citations", JSON),
    Column("confidence", Integer),
    Column("severity", Integer),
    Column("latency_s", Float),
    Column("input_tokens", Integer),
    Column("output_tokens", Integer),
    Column("cost_usd", Float),
    Column("model", String(128)),
    Column("prompt_version", String(64)),
    Column("use_agent", Boolean),
    Column("trace_id", String(64)),
    Column("error", Text),
    Column("cache_tier", String(16)),                         # B8: exact | semantic when the answer was reused
    Column("cached_tokens", Integer),                         # B8: input tokens billed at the cached rate
)

feedback = Table(
    "sage_feedback", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("query_id", String(32), ForeignKey("sage_queries.id", ondelete="CASCADE"), nullable=False),
    Column("client_hash", String(32), nullable=False),
    Column("rating", SmallInteger, nullable=False),           # +1 = 👍, -1 = 👎
    Column("comment", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("query_id", "client_hash", name="uq_feedback_query_client"),
)

MAX_COMMENT_CHARS = 1000

_PROCESS_SALT = secrets.token_hex(16)


def hash_client(client: str) -> str:
    salt = os.environ.get("SAGE_LOG_SALT") or _PROCESS_SALT
    return hashlib.sha256(f"{salt}:{client}".encode("utf-8")).hexdigest()[:32]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _add_missing_columns(engine: Engine, table: Table) -> None:
    """create_all makes missing tables, not missing columns: a log made before a release that added a
    column would refuse every insert. New columns are nullable, so adding them is safe."""
    have = {c["name"] for c in inspect(engine).get_columns(table.name)}
    missing = [c for c in table.columns if c.name not in have]
    if not missing:
        return
    with engine.begin() as conn:
        for c in missing:
            conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{c.name}" '
                              f'{c.type.compile(dialect=engine.dialect)}'))
            log.info("query log: added column %s.%s", table.name, c.name)


class QueryStore:
    def __init__(self, url: str):
        kwargs: Dict[str, Any] = {"pool_pre_ping": True, "future": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.engine: Engine = create_engine(url, **kwargs)
        metadata.create_all(self.engine)
        _add_missing_columns(self.engine, queries)
        self.url_for_display = self.engine.url.render_as_string(hide_password=True)

    # ── writes ────────────────────────────────────────────────────────────────

    def log_query(self, row: Dict[str, Any], client: str = "") -> Optional[str]:
        """Insert one query row; returns its id, or None if the write failed."""
        qid = row.get("id") or uuid.uuid4().hex
        values = {c.name: row.get(c.name) for c in queries.columns if c.name in row}
        values.update(id=qid, created_at=row.get("created_at") or _now(),
                      client_hash=hash_client(client) if client else None)
        values["question"] = (values.get("question") or "")[:4000]
        # Personal data never reaches the log (sage/guards.py, SAGE_PII_REDACTION)
        from sage.guards import redact
        for k in ("question", "answer", "error"):
            if values.get(k):
                values[k] = redact(values[k])
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(queries).values(**values))
            return qid
        except Exception:
            log.exception("could not log query")
            return None

    def add_feedback(self, query_id: str, rating: int, client: str, comment: str = "") -> Optional[Dict]:
        """
        Record 👍 (+1) or 👎 (-1) on an answer. Only the client that asked may rate it;
        rating again replaces the earlier rating. Returns the query row (for its trace
        id), or None if the query is unknown or belongs to someone else.
        """
        if rating not in (1, -1):
            raise ValueError("rating must be +1 or -1")
        ch = hash_client(client)
        from sage.guards import redact
        comment = redact((comment or "").strip()[:MAX_COMMENT_CHARS]) or None
        with self.engine.begin() as conn:
            q = conn.execute(select(queries.c.id, queries.c.trace_id, queries.c.client_hash)
                             .where(queries.c.id == query_id)).mappings().first()
            if q is None or not q["client_hash"] or not secrets.compare_digest(q["client_hash"], ch):
                return None
            existing = conn.execute(select(feedback.c.id).where(
                feedback.c.query_id == query_id, feedback.c.client_hash == ch)).first()
            now = _now()
            if existing:
                conn.execute(update(feedback).where(feedback.c.id == existing[0])
                             .values(rating=rating, comment=comment, updated_at=now))
            else:
                conn.execute(insert(feedback).values(query_id=query_id, client_hash=ch, rating=rating,
                                                     comment=comment, created_at=now, updated_at=now))
        return dict(q)

    # ── reads ─────────────────────────────────────────────────────────────────

    def recent(self, days: int = 7, include_sources: Optional[List[str]] = None) -> List[Dict]:
        """Queries from the last `days` days, each with its latest feedback (if any)."""
        since = _now() - timedelta(days=days)
        j = queries.outerjoin(feedback, feedback.c.query_id == queries.c.id)
        stmt = (select(queries, feedback.c.rating.label("fb_rating"), feedback.c.comment.label("fb_comment"))
                .select_from(j).where(queries.c.created_at >= since)
                .order_by(queries.c.created_at.desc()))
        if include_sources:
            stmt = stmt.where(queries.c.source.in_(include_sources))
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(stmt).mappings()]


class NullStore:
    """Used when SAGE_DATABASE_URL is unset: nothing is written."""
    url_for_display = None

    def log_query(self, row, client=""):
        return None

    def add_feedback(self, query_id, rating, client, comment=""):
        return None

    def recent(self, days=7, include_sources=None):
        return []


_STORE = None
_STORE_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(os.environ.get("SAGE_DATABASE_URL"))


def get_store():
    """Process-wide store from SAGE_DATABASE_URL (NullStore when unset or unreachable)."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            url = os.environ.get("SAGE_DATABASE_URL", "")
            if not url:
                _STORE = NullStore()
            else:
                try:
                    _STORE = QueryStore(url)
                    log.info("query log: %s", _STORE.url_for_display)
                except Exception:
                    log.exception("query log unavailable; answers will not be logged")
                    _STORE = NullStore()
        return _STORE


def reset_store(store=None) -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = store
