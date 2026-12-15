"""Where SAGE keeps state between requests: workflow conversations and reviews (B7) and the answer
cache (B8). One database for all of it: SAGE_DATABASE_URL (Postgres, shared with the query log),
else a local SQLite file (SAGE_STATE_DB, default logs/sage_state.db)."""
from __future__ import annotations

import os
from pathlib import Path


def state_url() -> str:
    url = os.environ.get("SAGE_DATABASE_URL", "").strip()
    if url:
        return url
    path = Path(os.environ.get("SAGE_STATE_DB", "logs/sage_state.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path}"
