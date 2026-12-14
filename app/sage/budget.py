"""
App-side spending cap on the server's own key.

    SAGE_MAX_DAILY_USD     stop answering for the rest of the UTC day once this is spent
    SAGE_MAX_MONTHLY_USD   stop answering for the rest of the UTC month once this is spent
    SAGE_SPEND_LEDGER      ledger file (default logs/spend_ledger.json)

Unset or 0 means no cap (local development and evals). The Docker image sets
both caps. Every model call made with the server's key (chat, agent, embeddings)
is recorded at LiteLLM's price for the model; a user who enters their own key
pays for it and is not counted.

This is a soft cap: a question that starts under the limit finishes even if it
crosses it, so the overshoot is at most one answer per concurrent user. The hard
backstop is the monthly limit in the LLM provider's billing settings. The ledger
is a local file, so a container restart without persistent storage resets it.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, Optional

log = logging.getLogger("sage.budget")


class BudgetExceeded(RuntimeError):
    """Raised by model wrappers when the server key's spending cap is reached."""


def _cap(name: str) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "0") or 0))
    except ValueError:
        log.warning("%s is not a number; ignoring it", name)
        return 0.0


def caps() -> Dict[str, float]:
    return {"daily": _cap("SAGE_MAX_DAILY_USD"), "monthly": _cap("SAGE_MAX_MONTHLY_USD")}


def enabled() -> bool:
    return any(caps().values())


def applies_to(api_key: Optional[str]) -> bool:
    """True when the call is paid by the server: no user key, or the server's own key."""
    if not enabled():
        return False
    server = os.environ.get("OPENAI_API_KEY", "")
    return not api_key or (bool(server) and secrets.compare_digest(api_key.encode(), server.encode()))


def _path() -> Path:
    return Path(os.environ.get("SAGE_SPEND_LEDGER", "logs/spend_ledger.json"))


def _periods(now: Optional[datetime] = None) -> Dict[str, str]:
    now = now or datetime.now(timezone.utc)
    return {"daily": now.strftime("%Y-%m-%d"), "monthly": now.strftime("%Y-%m")}


@contextmanager
def _locked_ledger() -> Iterator[dict]:
    """Read-modify-write the ledger under an exclusive lock (safe across workers)."""
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            raw = fh.read()
            try:
                data = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                log.error("spend ledger %s is corrupt; starting a new one", path)
                data = {}
            data.setdefault("daily", {})
            data.setdefault("monthly", {})
            yield data
            # bound the file: keep the last 62 days and 24 months
            data["daily"] = dict(sorted(data["daily"].items())[-62:])
            data["monthly"] = dict(sorted(data["monthly"].items())[-24:])
            fh.seek(0)
            fh.truncate()
            json.dump(data, fh)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def spent() -> Dict[str, float]:
    """Spend so far in the current UTC day and month."""
    if not _path().exists():
        return {"daily": 0.0, "monthly": 0.0}
    with _locked_ledger() as data:
        return {p: data[p].get(k, 0.0) for p, k in _periods().items()}


def check(api_key: Optional[str]) -> Optional[str]:
    """None if a call on this key may go ahead, else a user-facing reason."""
    if not applies_to(api_key):
        return None
    limits, so_far = caps(), spent()
    for period, label in (("daily", "today"), ("monthly", "this month")):
        if limits[period] and so_far[period] >= limits[period]:
            log.warning("spending cap reached: %s $%.4f >= $%.2f", period, so_far[period], limits[period])
            return (f"SAGE has reached its spending limit for {label}, so it can't answer right now. "
                    "Please try again later.")
    return None


def record(api_key: Optional[str], usd: Optional[float]) -> None:
    """Add the cost of one call made on this key (ignored for users' own keys)."""
    if not usd or not applies_to(api_key):
        return
    with _locked_ledger() as data:
        for period, key in _periods().items():
            data[period][key] = data[period].get(key, 0.0) + float(usd)
