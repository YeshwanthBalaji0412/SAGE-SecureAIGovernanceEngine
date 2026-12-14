"""
Who may use SAGE, and how often. Shared by the Streamlit UI and the HTTP API so
the public link gets the same rails as the API.

    SAGE_INVITE_CODES   comma-separated invite codes; unset means open (local development only)
    SAGE_RATE_LIMIT     questions per invite code (or per client without one),
                        e.g. "10/minute;200/day" (the default)
"""
from __future__ import annotations

import os
import secrets
from typing import List, Optional

from limits import parse_many
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter

DEFAULT_RATE_LIMIT = "10/minute;200/day"


def invite_codes() -> List[str]:
    return [c.strip() for c in os.environ.get("SAGE_INVITE_CODES", "").split(",") if c.strip()]


def invites_required() -> bool:
    return bool(invite_codes())


def valid_invite(code: Optional[str]) -> bool:
    """Constant-time comparison against every configured code."""
    # bytes, not str: compare_digest raises TypeError on non-ASCII str input
    return bool(code) and any(secrets.compare_digest(code.encode(), c.encode()) for c in invite_codes())


def rate_limit() -> str:
    return os.environ.get("SAGE_RATE_LIMIT", DEFAULT_RATE_LIMIT)


class RateLimiter:
    """
    In-process moving-window limiter (same limit syntax as slowapi). The limit
    string is read on every hit, so a changed SAGE_RATE_LIMIT applies at once.
    One instance per process is shared by every UI session.
    """

    def __init__(self):
        self._limiter = MovingWindowRateLimiter(MemoryStorage())

    def hit(self, key: str) -> Optional[str]:
        """Count one request for `key`. Returns None if allowed, else the limit that was hit."""
        items = parse_many(rate_limit())
        for item in items:  # check every window before spending, so a refused request costs nothing
            if not self._limiter.test(item, key):
                return str(item)
        for item in items:
            self._limiter.hit(item, key)
        return None


UI_LIMITER = RateLimiter()
