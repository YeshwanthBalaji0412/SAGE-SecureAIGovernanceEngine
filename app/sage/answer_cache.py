"""
B8 answer cache: a question asked again gets the stored answer, with no retrieval or model call.

    SAGE_ANSWER_CACHE            off | exact (default) | semantic
    SAGE_ANSWER_CACHE_TTL_HOURS  how long an answer is reused (default 168, one week)
    SAGE_ANSWER_CACHE_THRESHOLD  semantic tier: least cosine similarity (default 0.98)

exact     the same question after normalising case, spacing, punctuation and number words
          ("Can I work from Spain for six weeks" = "can i work from spain for 6 weeks?"). Safe:
          nothing about the question changes.
semantic  also a question whose embedding is close to a stored one (SAGE_MODEL_EMBEDDING) and whose
          key terms are identical: numbers, units, negations, names, places, and words that flip a
          policy answer (personal / company, public / private, before / after ...). Experimental and
          opt-in: on the held-out pairs (`make eval-cache`, docs/results.md B8) near-misses are as close
          as paraphrases ("health" vs "travel" insurance, "full-time" vs "part-time"), and at 0.95 the
          tier gave 3 of 28 near-misses another question's answer. 0.98 gave none on either set, and
          reuses about one paraphrase in five. Re-measure with the production embedding model first.

An answer is stored only when it is safe to give again: a first question in a conversation (no
history to depend on), answered (no refusal, error, budget stop or withheld answer), and with no
personal data detected in the question. Entries belong to one corpus fingerprint: the documents'
text, the prompt versions, the models and the answer path, so a new upload, a prompt change or a
model change never reuses an old answer. Input guards, rate limits and the query log still apply
to every question; only the retrieval and model calls are skipped.

Kept in the same database as the workflow state (sage/state.py), pruned by age.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import JSON, Column, DateTime, Integer, MetaData, String, Table, create_engine, delete, select, update

from sage import state

log = logging.getLogger(__name__)

MODES = ("off", "exact", "semantic")
DEFAULT_THRESHOLD = 0.98        # see the module note: 0.95 served wrong answers
DEFAULT_TTL_HOURS = 168
SCAN_LIMIT = 2000            # semantic tier: newest entries compared per lookup

# Fields that belong to one request, not to the answer
_PER_REQUEST = ("query_id", "trace_id", "audit_id", "latency", "timings_ms", "contexts", "usage", "tokens",
                "cost_usd", "cache", "status", "thread_id", "review", "workflow", "route", "route_signals")


def mode() -> str:
    m = os.environ.get("SAGE_ANSWER_CACHE", "exact").strip().lower()
    return m if m in MODES else "exact"


def ttl_hours() -> float:
    try:
        return max(0.0, float(os.environ.get("SAGE_ANSWER_CACHE_TTL_HOURS", DEFAULT_TTL_HOURS)))
    except ValueError:
        return DEFAULT_TTL_HOURS


def threshold() -> float:
    try:
        return float(os.environ.get("SAGE_ANSWER_CACHE_THRESHOLD", DEFAULT_THRESHOLD))
    except ValueError:
        return DEFAULT_THRESHOLD


# ── normalising and key terms ─────────────────────────────────────────────────

_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
                      "eighty": "80", "ninety": "90", "hundred": "100", "a couple of": "2", "a dozen": "12",
                      "once": "1", "twice": "2"})
_UNITS = {"second", "minute", "hour", "day", "week", "fortnight", "month", "quarter", "year", "percent",
          "gb", "mb", "tb", "dollar", "usd", "eur", "euro", "pound", "time", "page"}
_NEGATIONS = {"not", "no", "never", "without", "cannot", "nor", "none", "neither", "nobody", "nothing",
              "except", "unless", "forbidden", "prohibited", "banned"}
# Words whose swap usually flips a policy answer
_POLARITY = {"personal", "company", "corporate", "work", "private", "public", "home", "office", "internal",
             "external", "before", "after", "more", "less", "over", "under", "above", "below", "first",
             "last", "inside", "outside", "domestic", "international", "abroad", "contractor", "employee",
             "manager", "customer", "client", "vendor", "third", "sensitive", "confidential", "restricted",
             "encrypted", "unencrypted", "approved", "unapproved", "temporary", "permanent", "full", "part",
             "own", "their", "his", "her", "someone", "colleague", "team", "everyone",
             "delete", "keep", "share", "store", "send", "print", "install", "remove", "upload", "download",
             "uninstall", "off", "enable", "enabled", "disable", "disabled", "allow", "block",
             "laptop", "phone", "tablet", "usb", "email", "cloud", "wifi", "vpn", "proxy",
             "minimum", "maximum", "least", "most", "earliest", "latest", "early", "late", "max", "min"}
_PLACES = set("""
afghanistan albania algeria argentina armenia australia austria azerbaijan bahrain bangladesh belarus
belgium bolivia bosnia brazil bulgaria cambodia cameroon canada chile china colombia croatia cuba cyprus
czech czechia denmark ecuador egypt estonia ethiopia finland france georgia germany ghana greece guatemala
hong kong hungary iceland india indonesia iran iraq ireland israel italy jamaica japan jordan kazakhstan
kenya korea kosovo kuwait latvia lebanon lithuania luxembourg malaysia malta mexico moldova monaco mongolia
montenegro morocco nepal netherlands holland nigeria norway oman pakistan panama paraguay peru philippines
poland portugal qatar romania russia rwanda saudi senegal serbia singapore slovakia slovenia spain
sri lanka sweden switzerland syria taiwan tanzania thailand tunisia turkey turkiye uganda ukraine uae
emirates uk britain england scotland wales usa us america uruguay uzbekistan venezuela vietnam yemen
zambia zimbabwe eu eea europe asia africa london paris berlin dubai tokyo
""".split())
_STOP = set("""a an the i me my we our you your it its is are am be been being was were do does did can
could may might must shall should will would to of in on at for from by with as about into than then and or
if so that this these those there here what which who whom whose when where why how any some all each
please hi hello hey just also still allowed permitted ok okay fine""".split()) - _NEGATIONS - _POLARITY


def normalise(question: str) -> str:
    """Case, accents, punctuation, spacing and number words normalised."""
    q = unicodedata.normalize("NFKC", question).lower()
    q = q.replace("’", "'").replace("can't", "cannot").replace("n't", " not")
    for phrase in ("a couple of", "a dozen"):
        q = q.replace(phrase, _NUMBER_WORDS[phrase])
    q = re.sub(r"[^\w\s$%.€£-]", " ", q)
    q = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", q)                    # sentence dots, not decimal points
    words = [_NUMBER_WORDS.get(w, w) for w in q.split()]
    return " ".join(words).strip(" -")


def _stem(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


# Same meaning, different word: mapped to one key term so a rewording keeps its key terms
_SYNONYMS = {"corporate": "company", "business": "company", "own": "personal", "disable": "off", "disabled": "off"}
_DEVICES = {"laptop", "computer", "pc", "phone", "mobile", "device", "tablet", "email", "account", "machine"}
_PHRASES = ((r"\b(multi-?factor|two-?factor|2-factor) authentication\b|\b2fa\b", "MFA"),)
_NOT_NAMES = {"i", "i'm", "i'll", "i've", "i'd"}


def key_terms(question: str) -> frozenset:
    """What must be identical for two questions to share an answer: numbers and amounts, units,
    negations, places and names, and words that flip a policy answer."""
    text = unicodedata.normalize("NFKC", question)
    for pattern, repl in _PHRASES:
        text = re.sub(pattern, repl, text, flags=re.I)
    words = [_stem(w) for w in normalise(text).split()]
    out = set()
    for i, w in enumerate(words):
        if w == "work":                       # "work laptop" = "company laptop"; "to work" is no key term
            if i + 1 < len(words) and words[i + 1] in _DEVICES:
                out.add("company")
            continue
        w = _SYNONYMS.get(w, w)
        if re.search(r"\d", w) or w in _UNITS or w in _NEGATIONS or w in _POLARITY or w in _PLACES:
            out.add(w)
    out |= {a + " " + b for a, b in zip(words, words[1:]) if a + " " + b in _PLACES}
    # Names: capitalised words that do not start a sentence ("Spain", "Okta", "Jira"), and acronyms
    for sentence in re.split(r"(?<=[.?!:;])\s+", text):
        for j, w in enumerate(re.findall(r"[A-Za-z][\w'-]*", sentence)):
            lw = w.lower()
            if lw in _NOT_NAMES or lw in _STOP:
                continue
            if (len(w) > 1 and w.isupper()) or (j > 0 and w[0].isupper()):
                out.add(_SYNONYMS.get(lw, lw))
    return frozenset(out)


def content_terms(question: str) -> frozenset:
    return frozenset(_stem(w) for w in normalise(question).split() if w not in _STOP)


# ── storage ───────────────────────────────────────────────────────────────────

_meta = MetaData()
cache_table = Table(
    "sage_answer_cache", _meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("fingerprint", String(64), nullable=False, index=True),
    Column("norm", String(1300), nullable=False, index=True),
    Column("terms", JSON, nullable=False),
    Column("embed_model", String(120)),
    Column("embedding", JSON),
    Column("result", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("hits", Integer, nullable=False, default=0),
)


class AnswerCache:
    def __init__(self, url: Optional[str] = None):
        self.engine = create_engine(url or state.state_url(), pool_pre_ping=True, future=True)
        _meta.create_all(self.engine)
        self._last_prune = 0.0

    def _cutoff(self) -> datetime:
        return datetime.now(timezone.utc) - timedelta(hours=ttl_hours())

    def lookup(self, fingerprint: str, question: str, embed=None, embed_model: str = "") -> Optional[Dict]:
        """The stored answer for this question, or None. `embed(text) -> vector` enables the semantic tier."""
        norm = normalise(question)
        with self.engine.connect() as c:
            row = c.execute(select(cache_table).where(cache_table.c.fingerprint == fingerprint,
                                                      cache_table.c.norm == norm,
                                                      cache_table.c.created_at >= self._cutoff())
                            .order_by(cache_table.c.created_at.desc()).limit(1)).mappings().first()
        if row is not None:
            return self._hit(row, "exact", 1.0)
        if embed is None:
            return None
        terms = key_terms(question)
        try:
            vec = embed(question)
        except Exception as e:
            log.info("answer cache: no embedding (%s); exact matches only", type(e).__name__)
            return None
        with self.engine.connect() as c:
            rows = c.execute(select(cache_table).where(cache_table.c.fingerprint == fingerprint,
                                                       cache_table.c.embed_model == embed_model,
                                                       cache_table.c.created_at >= self._cutoff())
                             .order_by(cache_table.c.created_at.desc()).limit(SCAN_LIMIT)).mappings().all()
        best, best_sim = None, -1.0
        for r in rows:
            if r["embedding"] is None or frozenset(r["terms"]) != terms:
                continue
            sim = cosine(vec, r["embedding"])
            if sim > best_sim:
                best, best_sim = r, sim
        if best is not None and best_sim >= threshold():
            return self._hit(best, "semantic", best_sim)
        return None

    def _hit(self, row, tier: str, similarity: float) -> Dict:
        with self.engine.begin() as c:
            c.execute(update(cache_table).where(cache_table.c.id == row["id"]).values(hits=cache_table.c.hits + 1))
        age = (datetime.now(timezone.utc) - _aware(row["created_at"])).total_seconds()
        return {"result": dict(row["result"]), "tier": tier, "similarity": round(similarity, 4),
                "age_s": round(age), "entry": row["id"]}

    def store(self, fingerprint: str, question: str, result: Dict, embedding: Optional[Sequence[float]] = None,
              embed_model: str = "") -> None:
        kept = {k: v for k, v in result.items() if k not in _PER_REQUEST}
        with self.engine.begin() as c:
            c.execute(cache_table.insert().values(
                fingerprint=fingerprint, norm=normalise(question)[:1300], terms=sorted(key_terms(question)),
                embed_model=embed_model or None, embedding=list(embedding) if embedding is not None else None,
                result=json.loads(json.dumps(kept, default=str)), created_at=datetime.now(timezone.utc), hits=0))
        if time.time() - self._last_prune > 3600:
            self.prune()

    def prune(self) -> int:
        self._last_prune = time.time()
        with self.engine.begin() as c:
            return c.execute(delete(cache_table).where(cache_table.c.created_at < self._cutoff())).rowcount


def _aware(d: datetime) -> datetime:
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def cacheable(result: Dict[str, Any], had_history: bool) -> bool:
    """Only a plain answer to a first question is reused."""
    return (not had_history and result.get("refused_reason") is None and not result.get("blocked")
            and not result.get("budget_exceeded") and not result.get("rate_limited")
            and not result.get("abstained") and result.get("status", "answered") == "answered"
            and bool(result.get("response")))


def fingerprint(chunks: List[Dict], *parts: str) -> str:
    """The corpus text plus everything else that shapes an answer (prompt versions, models, path)."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.get("text", "").encode())
        h.update(b"\x00")
    for p in parts:
        h.update(str(p).encode())
        h.update(b"\x01")
    return h.hexdigest()


_DEFAULT: Optional[AnswerCache] = None
_FAILED_AT = float("-inf")
RETRY_AFTER_S = 300
_LOCK = threading.Lock()


def get_cache() -> Optional[AnswerCache]:
    """The process-wide cache, or None when SAGE_ANSWER_CACHE=off or the store cannot be opened."""
    global _DEFAULT
    if mode() == "off":
        return None
    global _FAILED_AT
    with _LOCK:
        if _DEFAULT is None:
            if time.monotonic() - _FAILED_AT < RETRY_AFTER_S:
                return None              # failed recently: answer without the cache, quietly
            try:
                _DEFAULT = AnswerCache()
            except Exception:
                _FAILED_AT = time.monotonic()
                log.exception("answer cache unavailable; answering without it, retry in %d s", RETRY_AFTER_S)
                return None
        return _DEFAULT


def reset(cache: Optional[AnswerCache] = None) -> None:
    global _DEFAULT, _FAILED_AT
    _FAILED_AT = float("-inf")
    with _LOCK:
        _DEFAULT = cache
