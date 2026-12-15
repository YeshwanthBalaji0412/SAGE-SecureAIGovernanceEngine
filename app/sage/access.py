"""
Who may use SAGE, and how often. Shared by the Streamlit UI and the HTTP API so
the public link gets the same rails as the API.

    SAGE_INVITE_CODES   comma-separated invite codes; unset means open (local development only)
    SAGE_RATE_LIMIT     questions per invite code (or per client without one),
                        e.g. "10/minute;200/day" (the default)
    SAGE_REVIEWER_TOKENS  "name:token,..." people who may release answers held for review
                        (workflow review mode); tokens shorter than 16 characters are ignored
"""
from __future__ import annotations

import os
import secrets
from typing import Dict, List, Optional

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


def reviewer_tokens() -> Dict[str, str]:
    """token -> reviewer name, from SAGE_REVIEWER_TOKENS."""
    out = {}
    for item in os.environ.get("SAGE_REVIEWER_TOKENS", "").split(","):
        name, _, token = item.strip().partition(":")
        if name and len(token) >= 16:
            out[token] = name
    return out


def reviewers_configured() -> bool:
    return bool(reviewer_tokens())


def reviewer_for(token: Optional[str]) -> Optional[str]:
    """The reviewer's name for a token (constant-time comparison against every token), else None."""
    if not token:
        return None
    found = None
    for t, name in reviewer_tokens().items():
        if secrets.compare_digest(t.encode(), token.encode()):
            found = name
    return found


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
