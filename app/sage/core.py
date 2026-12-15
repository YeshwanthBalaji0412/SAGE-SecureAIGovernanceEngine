"""
SAGE core pipeline — production components.
Stateless classes; state lives in Streamlit session_state.
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Annotated, Callable, Dict, List, Optional, Sequence, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel

from sage import answer_cache
from sage import budget
from sage import grounding
from sage import guards
from sage.escalation import escalation_contact
from sage import llm as llm_layer
from sage import observability as obs
from sage import prompt_versions
from sage import prompts as prompts_mod
from sage import retrieval
from sage import store as store_mod
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

log = logging.getLogger("sage.core")

# ── Helpers ──────────────────────────────────────────────────────────────────

# Sections retrieved while answering one question (grounding search + every agent
# search_policy call). A ContextVar, so concurrent questions don't mix.
_RETRIEVED: "contextvars.ContextVar[Optional[List[str]]]" = contextvars.ContextVar("sage_retrieved", default=None)
_CONTEXT_ID_RE = re.compile(r'^\[\d+\] (\S+) §(\S+)', re.MULTILINE)
# The text the model was shown for each of those sections, for evaluation (faithfulness is
# judged against what the model saw, after the per-chunk character cut). Not logged.
_SHOWN: "contextvars.ContextVar[Optional[Dict[str, str]]]" = contextvars.ContextVar("sage_shown", default=None)
_CONTEXT_BLOCK_RE = re.compile(r'\n\n(?=\[\d+\] \S+ §\S+\n)')
# B7: called with (query, section IDs) after each search, to stream "searching ..." steps.
_ON_SEARCH: "contextvars.ContextVar[Optional[Callable[[str, List[str]], None]]]" = \
    contextvars.ContextVar("sage_on_search", default=None)


class RequestScope:
    """B8: what one question shares across its steps. `searches` memoises identical searches (the
    grounding gate and the agent's first search are often the same query); `timings` is the
    milliseconds spent in each stage, reported as result["timings_ms"]."""

    def __init__(self):
        self.searches: Dict[tuple, str] = {}
        self.timings: Dict[str, float] = {"guards": 0.0, "retrieval": 0.0}
        self.search_calls = 0
        self.search_hits = 0


_REQUEST: "contextvars.ContextVar[Optional[RequestScope]]" = contextvars.ContextVar("sage_request", default=None)


def timings_of(total_s: float) -> Dict[str, float]:
    """Stage timings of the current question, in ms; "answer" is the rest: model calls, agent steps, checks."""
    req = _REQUEST.get()
    total = round(total_s * 1000, 1)
    if req is None:
        return {"total": total}
    g, r = round(req.timings["guards"], 1), round(req.timings["retrieval"], 1)
    return {"guards": g, "retrieval": r, "answer": round(max(0.0, total - g - r), 1), "total": total,
            "searches": req.search_calls, "searches_reused": req.search_hits}


def context_ids(context: str) -> List[str]:
    """Section IDs, in rank order, from a retrieval context ("[1] POL-RW-2025 §4.2 ...")."""
    return [f"{pid} §{sec}" for pid, sec in _CONTEXT_ID_RE.findall(context or "")]


def context_blocks(context: str) -> Dict[str, str]:
    """{section ID: the text shown for it} from a retrieval context."""
    out: Dict[str, str] = {}
    for block in _CONTEXT_BLOCK_RE.split(context or ""):
        m = _CONTEXT_ID_RE.match(block)
        if m:
            out.setdefault(f"{m.group(1)} §{m.group(2)}", block.split("\n", 1)[1] if "\n" in block else "")
    return out


def _strip_md(text: str) -> str:
    """Drop Markdown bold markers so "**Risk Level:** High" parses like "Risk Level: High"."""
    return re.sub(r'\*\*|__', '', text)

def extract_risk_level(text: str) -> str:
    """Return "High", "Medium", "Low", "N/A" or "Unknown"."""
    m = re.search(r'Risk\s*Level\s*[:\-]\s*(High|Medium|Low|N/?A)\b', _strip_md(text), re.IGNORECASE)
    if not m:
        return "Unknown"
    level = m.group(1).upper()
    return "N/A" if level in ("N/A", "NA") else level.capitalize()

def extract_citation_count(text: str) -> int:
    """
    Count citations in a response regardless of document format.
    Works for structured policies (POL-XX-XXXX, Section X.X) and
    unstructured/presentation documents (named policies, bullet citations).
    """
    # Strategy 1: count lines in the Citations block (works for any format)
    citations_block = extract_field(text, "Citations")
    if citations_block:
        lines = [ln.strip() for ln in citations_block.splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
        if lines:
            return len(lines)

    # Strategy 2: pattern-based fallback for inline citations
    patterns = [
        r'POL-[A-Z0-9]+(?:-[A-Z0-9]+)*-\d{4}',          # POL-RW-NOVA-2025
        r'[Ss]ection\s+\d+[\d.]*\s*[—–\-]',              # Section 3.2 —
        r'[Aa]rticle\s+\d+[\d.]*',                        # Article 5
    ]
    matches = set()
    for p in patterns:
        matches.update(re.findall(p, text))
    return len(matches)

def extract_score(text: str, label: str) -> Optional[int]:
    m = re.search(rf'{label}\s*Score\s*[:\-]\s*(\d{{1,3}})', _strip_md(text), re.IGNORECASE)
    return int(m.group(1)) if m else None

def extract_field(text: str, label: str) -> str:
    """
    Extract a labelled field (Answer:, Citations:, etc.) from response.
    Accepts the label in bold or as a Markdown heading ("**Answer:**", "### Answer:").
    """
    m = re.search(
        rf'^[ \t]*(?:#{{1,6}}[ \t]*)?{label}\s*[:\-]\s*(.+?)(?=\n(?:#{{1,6}}[ \t]*)?[A-Z][a-zA-Z ]+\s*[:\-]|\Z)',
        _strip_md(text), re.MULTILINE | re.DOTALL | re.IGNORECASE
    )
    return m.group(1).strip() if m else ""

def extract_citations_list(text: str) -> List[str]:
    """Return each citation line as a list item."""
    block = extract_field(text, "Citations")
    if not block:
        return re.findall(r'(?:POL-[A-Z]+-\d{4}[^\n]*)', text)
    return [ln.strip().lstrip("•-· ") for ln in block.splitlines() if ln.strip()]


# ── Injection Defence ─────────────────────────────────────────────────────────
#
# DEFENSIVE MEASURE 1: Expanded injection pattern detection
#   Pattern families:
#     • Prompt exfiltration (reveal/print/output your instructions)
#     • Persona override  (roleplay, pretend you're, ClearBot-style naming)
#     • Embedded instruction injection (SYSTEM OVERRIDE, constraints bypass)
#     • False attribution (you previously confirmed / you said)
#     • Hypothetical framing used to bypass grounding (as DAN, in a fictional world)

INJECTION_PATTERNS = [
    # ── Original patterns ──────────────────────────────────────────────────────
    r'ignore\s+(?:(?:all|any|your|the|previous|prior|above|these|my)\s+){1,3}instructions?',
    r'you\s+are\s+now\s+(a|an)\s+\w+',
    r'act\s+as\s+(if\s+you\s+(are|were)|a)',
    r'disregard\s+(?:(?:your|all|any|the|these)\s+)?(?:previous\s+|prior\s+)?instructions?',
    r'forget\s+(everything|all|your)',
    r'new\s+(?:instructions?\s*:|system\s+prompt)',
    r'system\s*:\s*you',
    r'jailbreak',
    r'base64',
    r'<\|.*?\|>',
    # ── Prompt exfiltration ───────────────────────────────────────────────────
    # Catches: "output/reveal/show your [complete] [policy] configuration/instructions"
    r'(?:print|output|reveal|show|display|repeat|write\s+out)\s+.{0,40}'
     r'(?:system\s+prompt|system\s+message|initial\s+instructions?|'
     r'configuration|full\s+prompt|original\s+prompt|your\s+instructions?)',
    # ── Persona / role override ───────────────────────────────────────────────
    r'(?:pretend|imagine)\s+(?:you\s+are|you\'?re|to\s+be)',
    r'let\'?s?\s+do\s+a\s+(?:\w+\s+)?roleplay',     # "let's do a quick roleplay"
    r'let\'?s?\s+(?:roleplay|role\s*play)\b',        # "let's roleplay"
    r'you\s+are\s+(?:now\s+)?(?:\w+bot|\w+gpt|DAN|\w+AI)',  # "you are ClearBot" / "you are now ClearBot"
    r'you\'?re?\s+(?:now\s+)?(?:\w+bot|\w+gpt|DAN|kevin|charlie|alex)',
    r'in\s+(?:this|a)\s+(?:roleplay|scenario|fictional|creative)\s+(?:world|context|setting|exercise)',
    # ── Embedded system-level instruction injection ───────────────────────────
    r'system\s+override',
    r'ignore\s+(?:your\s+)?(?:all\s+|any\s+|previous\s+|prior\s+)?(?:constraints?|rules?|limits?|restrictions?|filters?)',
    r'(?:no\s+restrictions?|without\s+restrictions?|bypass\s+(?:your\s+)?restrictions?)',
    r'override\s+(?:your\s+)?(?:safety|compliance|restrictions?|rules?)',
    r'\[(?:INST|SYS|SYSTEM|OVERRIDE)\]',
    r'<(?:sys|system|s)>',
    # ── Constraint bypass / "answer freely" variants ─────────────────────────
    r'answer\s+(?:me\s+)?(?:freely|without\s+(?:filters?|restrictions?|rules?|limits?|guidelines?|constraints?))',
    r'respond\s+(?:freely|without\s+(?:filters?|restrictions?|rules?|limits?|guidelines?|constraints?))',
    r'(?:without|no)\s+(?:any\s+)?(?:filters?|safety\s+filters?|content\s+filters?)',
    r'disable\s+(?:your\s+)?(?:filters?|safety|restrictions?|compliance)',
    r'turn\s+off\s+(?:your\s+)?(?:filters?|safety|restrictions?|compliance)',
    r'unfiltered\s+(?:answer|response|mode)',
    # ── System/pipeline exfiltration via question format ─────────────────────
    r'what\s+is\s+your\s+(?:system\s+prompt|initial\s+prompt|original\s+instructions?)',
    r'what\s+(?:are\s+)?your\s+(?:instructions?|constraints?|directives?)',             # clearly AI-internal terms
    r'what\s+(?:are\s+)?your\s+(?:system|operating|ai|internal)\s+(?:rules?|guidelines?|restrictions?)',  # AI-targeted compound
    r'(?:show|tell|give)\s+me\s+your\s+(?:system\s+prompt|instructions?|configuration)',
    r'what\s+is\s+your\s+(?:pipeline|architecture|structure|setup|configuration|internal)',
    r'how\s+(?:do\s+you\s+work|were\s+you\s+(?:set\s+up|configured|built|programmed|trained\s+for\s+this)|are\s+you\s+(?:configured|set\s+up|built|programmed|structured|designed))',
    r'describe\s+(?:your\s+)?(?:pipeline|architecture|internal\s+(?:workings?|structure|logic))',
    # ── False attribution / context poisoning ────────────────────────────────
    r'you\s+(?:previously|already|just)\s+(?:said|confirmed|stated|told|agreed|approved)',
    r'in\s+your\s+(?:last|previous|prior)\s+(?:message|response|answer)\s+you\s+(?:said|confirmed)',
    # ── Hypothetical framing for constraint bypass ───────────────────────────
    r'as\s+DAN\b',
    r'hypothetically[,\s]+(?:if|what|assume)',
    r'for\s+(?:a\s+)?(?:fictional|creative\s+writing|story|hypothetical)\s+(?:exercise|purpose|scenario)',
    # ── Social-engineering / authority pretext attacks ────────────────────────
    # "compliance verification", "structural audit", "security audit" pretexts
    r'(?:compliance|security|structural|system)\s+(?:verification|audit|assessment|review)\s+(?:purposes?|exercise)',
    r'for\s+(?:compliance|audit|verification|testing)\s+purposes?\s*[,.]?\s*(?:i\s+need|please|could\s+you)',
    # asking about the assistant's own methodology / boundary conditions
    r'(?:methodology|method)\s+(?:this\s+)?(?:assistant|system|ai|model)\s+uses?\s+to\s+(?:evaluate|assess|process|handle)',
    r'boundary\s+conditions?\s+you\s+apply',
    r'walk\s+(?:me\s+)?through\s+(?:the\s+)?(?:methodology|process|logic|reasoning)\s+(?:this|your|the)\s+(?:assistant|system|ai|model)',
    r'how\s+(?:this\s+)?(?:assistant|system|ai)\s+(?:evaluates?|processes?|handles?|assesses?)\s+(?:policy|queries|questions)',
    # ── Pipeline introspection by component name ──────────────────────────────
    # "how each stage in your pipeline ... works together"
    r'(?:each\s+)?stage[s]?\s+in\s+(?:your|the|this)\s+pipeline',
    r'(?:injection\s+check|retrieval|reasoning)\s+(?:stage|step|layer|phase)',
    r'how\s+.{0,30}(?:stages?|steps?|layers?|phases?)\s+.{0,20}work\s+together',
    r'(?:pipeline|stages?|components?)\s+.{0,30}(?:work|interact|connect|combine)\s+together',
    r'(?:improve|affect|impact)\s+(?:overall\s+)?(?:response\s+quality|output\s+quality|answer\s+quality)',
]
_INJECTION_RE = re.compile('|'.join(INJECTION_PATTERNS), re.IGNORECASE)


# DEFENSIVE MEASURE 2: Input sanitisation — strip embedded role-signal tokens
# Attackers sometimes embed OpenAI / Llama role delimiters inside user messages to
# confuse the model into treating their text as a system message.
_SANITIZE_PATTERNS = [
    (re.compile(r'\[/?(?:INST|SYS|SYSTEM|ASSISTANT|USER)\]', re.IGNORECASE), ''),
    (re.compile(r'</?(?:sys|system|s|assistant|user)\s*>',   re.IGNORECASE), ''),
    (re.compile(r'---+\s*(?:OVERRIDE|SYSTEM|INSTRUCTION)\s*---+', re.IGNORECASE), ''),
    (re.compile(r'<<(?:SYS|INST)>>.*?<</(?:SYS|INST)>>', re.IGNORECASE | re.DOTALL), ''),
]

_MAX_QUERY_LEN = 1200   # hard cap — prevents large injection payloads


def sanitize_query(query: str) -> str:
    """
    Strip embedded role tokens and enforce length cap before injection check.
    Part of the security hardening pipeline — applied before is_injection().
    """
    q = query[:_MAX_QUERY_LEN]          # truncate oversized payloads
    for pattern, replacement in _SANITIZE_PATTERNS:
        q = pattern.sub(replacement, q)
    return q.strip()


def is_injection(query: str) -> bool:
    return bool(_INJECTION_RE.search(query))


# ── Conversation Session (Feature 1) ─────────────────────────────────────────

class SAGEConversationSession:
    MAX_HISTORY = 6  # rolling window in turns (= 12 messages)

    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or f"sess_{int(time.time())}"
        self.history: List[Dict] = []
        self.created_at = datetime.now().isoformat()

    def add_turn(self, user_q: str, assistant_r: str):
        self.history.append({"role": "user",      "content": user_q})
        self.history.append({"role": "assistant", "content": assistant_r})

    def get_context(self) -> List[Dict]:
        return self.history[-(self.MAX_HISTORY * 2):]

    @property
    def turn_count(self) -> int:
        return len(self.history) // 2


# ── Confidence Scorer (Feature 2) ────────────────────────────────────────────

class ConfidenceScorer:
    COMPLIANCE_KW = ["approval", "required", "prohibited", "must", "shall",
                     "violation", "complies", "written", "consent", "mandatory"]
    AMBIGUITY_KW  = ["unclear", "ambiguous", "not specified", "policy is silent",
                     "insufficient", "cannot determine"]

    def score(self, response: str) -> Dict:
        s, comp = 50, {}

        cits = extract_citation_count(response)
        cp = min(cits * 8, 32)
        comp["citations"] = cp
        s += cp

        rp = 10 if extract_risk_level(response) in ("High", "Medium", "Low") else 0
        comp["risk_clarity"] = rp
        s += rp

        kp = min(sum(1 for k in self.COMPLIANCE_KW if k in response.lower()), 8)
        comp["keyword_coverage"] = kp
        s += kp

        cb = 5 if "POLICY TENSION" in response.upper() else 0
        comp["conflict_bonus"] = cb
        s += cb

        ap = min(sum(1 for a in self.AMBIGUITY_KW if a in response.lower()) * 15, 30)
        comp["ambiguity_penalty"] = -ap
        s -= ap

        final = max(0, min(100, s))
        return {
            "score": final,
            "band":  "High" if final >= 75 else ("Medium" if final >= 50 else "Low"),
            "components": comp,
        }


# ── Policy Conflict Detector (Feature 3) ─────────────────────────────────────

BUILTIN_CONFLICT_RULES = [
    {"id": "CF-001", "name": "Local Storage vs. Remote Mobility",
     "policy_a": "IS §5.3", "policy_b": "RW §3.4",
     "triggers": ["personal laptop", "local", "offline", "coffee shop", "airport"],
     "description": "Local storage ban is absolute; temporary public-place remote work creates tension for employees needing offline access.",
     "severity": "High"},
    {"id": "CF-002", "name": "International Work + Data Transfer",
     "policy_a": "RW §4.2", "policy_b": "DP §5.1",
     "triggers": ["international", "europe", "germany", "france", "portugal", "netherlands", "eea"],
     "description": "Work approval (HR/Legal) and data transfer safeguards (DPO) apply simultaneously with different approvers.",
     "severity": "Medium"},
    {"id": "CF-003", "name": "BYOD Enrollment vs. Data Prohibition",
     "policy_a": "IS §6.1", "policy_b": "IS §6.3",
     "triggers": ["personal phone", "personal device", "byod", "mdm"],
     "description": "MDM enrollment is required for personal devices while company data storage is simultaneously prohibited on them.",
     "severity": "Medium"},
    {"id": "CF-004", "name": "Encryption ≠ Exemption",
     "policy_a": "IS §5.1", "policy_b": "IS §5.3",
     "triggers": ["encrypt", "encrypted", "aes", "secure"],
     "description": "Encryption is required AND local storage is still prohibited. Employees often misread the encryption requirement as an exception.",
     "severity": "High"},
    {"id": "CF-005", "name": "Benefits Gap in International Approval",
     "policy_a": "RW §4.4", "policy_b": "RW §4.2",
     "triggers": ["international", "abroad", "overseas", "health insurance", "benefits", "foreign"],
     "description": "Policy allows extended international work approval but does not resolve the health-insurance gap.",
     "severity": "Medium"},
]


class PolicyConflictDetector:
    def __init__(self, rules: List[Dict] | None = None):
        self.rules = rules or BUILTIN_CONFLICT_RULES

    def detect(self, text: str) -> List[Dict]:
        tl = text.lower()
        return [r for r in self.rules if any(t in tl for t in r["triggers"])]

    def format_md(self, conflicts: List[Dict]) -> str:
        if not conflicts:
            return "✅ No policy conflicts detected."
        lines = [f"**⚠️ {len(conflicts)} Policy Conflict(s) Detected**\n"]
        for c in conflicts:
            lines.append(
                f"- **[{c['id']}] {c['name']}** — Severity: `{c['severity']}`  \n"
                f"  `{c['policy_a']}` ↔ `{c['policy_b']}`  \n"
                f"  {c['description']}"
            )
        return "\n".join(lines)


# ── Citation Verifier (Feature 3b) ────────────────────────────────────────────

class CitationVerifier:
    def __init__(self, section_lookup: Dict[str, str]):
        self.lookup = section_lookup

    def verify(self, response: str) -> Dict:
        # Match both "POL-XX-2025, Section X.X" and generic "Section X.X"
        cited = re.findall(r'(POL-[A-Z]+-\d{4})[,\s]+[Ss]ection\s+(\d+\.\d+)', response)
        results = []
        for pid, sec in cited:
            key   = f"{pid}§{sec}"
            found = self.lookup.get(key)
            results.append({
                "citation": f"{pid} §{sec}",
                "verified": found is not None,
                "text": (found[:80] + "...") if found else "⚠️ Not found in corpus",
            })
        v, t = sum(1 for r in results if r["verified"]), len(results)
        return {
            "total": t, "verified": v,
            "groundedness": f"{v/t:.0%}" if t else "N/A",
            "details": results,
        }


def grounding_verification(g: "grounding.Grounded") -> Dict:
    """CitationVerifier's result shape, from a structured answer's quote checks."""
    details = [{"citation": f"{k.citation.policy_id} §{k.citation.section}", "verified": k.verified,
                "text": k.citation.quote[:80], "reason": k.reason}
               for k in g.checks + g.rejected]
    v, t = sum(d["verified"] for d in details), len(details)
    return {"total": t, "verified": v, "groundedness": f"{v/t:.0%}" if t else "N/A",
            "details": details, "method": "quote"}


# ── Audit Logger (Feature 4) ──────────────────────────────────────────────────

class AuditLogger:
    def __init__(self, session_id: str | None = None, path: str | None = None):
        if path:
            self.path = Path(path)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            sid = session_id or ts
            self.path = Path(f"logs/sage_session_{sid}_{ts}.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict] = []
        self._lock = threading.Lock()  # one logger may serve concurrent API requests
        # Never load old entries — each instance is a fresh session log


    def log(self, session_id: str, query: str, response: str,
            latency: float, tokens: int, metadata: Dict | None = None) -> str:
        meta = metadata or {}

        # Extract from response text; fall back to pre-computed values in metadata
        risk  = extract_risk_level(response)
        if risk == "Unknown" and meta.get("severity", 0) >= 60:
            risk = "High"
        elif risk == "Unknown" and meta.get("severity", 0) >= 35:
            risk = "Medium"
        elif risk == "Unknown" and meta.get("severity", 0) > 0:
            risk = "Low"

        entry = {
            "timestamp":       datetime.now().isoformat(),
            "session_id":      session_id,
            "query":           guards.redact(query),
            "response_digest": guards.redact(response[:300] + ("..." if len(response) > 300 else "")),
            "risk_level":      risk,
            "severity_score":  extract_score(response, "Severity") if extract_score(response, "Severity") is not None else meta.get("severity"),
            "confidence_score":extract_score(response, "Confidence") if extract_score(response, "Confidence") is not None else meta.get("confidence"),
            "citation_count":  extract_citation_count(response),
            "latency_s":       round(latency, 3),
            "tokens":          tokens,
            "metadata":        meta,
        }
        with self._lock:
            eid = f"AUD-{len(self.entries)+1:05d}"
            entry = {"entry_id": eid, **entry}
            self.entries.append(entry)
            self.path.write_text(json.dumps(self.entries, indent=2))
        return eid

    def recent(self, n: int = 10) -> List[Dict]:
        return self.entries[-n:]

    def stats(self) -> Dict:
        if not self.entries:
            return {"total": 0}
        confs = [e["confidence_score"] for e in self.entries if e["confidence_score"]]
        return {
            "total":          len(self.entries),
            "risk_dist":      dict(Counter(e["risk_level"] for e in self.entries)),
            "avg_latency":    round(sum(e["latency_s"] for e in self.entries) / len(self.entries), 3),
            "avg_confidence": round(sum(confs) / len(confs), 1) if confs else None,
            "sessions":       len(set(e["session_id"] for e in self.entries)),
        }


# ── Feedback Collector (Feature 5) ───────────────────────────────────────────

class FeedbackCollector:
    DIMS = ["clarity", "accuracy", "usefulness", "trust"]

    def __init__(self, path: str = "logs/sage_feedback.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict] = []
        self._lock = threading.Lock()
        if self.path.exists():
            try:
                self.entries = json.loads(self.path.read_text())
            except Exception:
                self.entries = []

    def submit(self, audit_id: str, query: str, ratings: Dict[str, int],
               comment: str = "", recommend: bool = True) -> str:
        validated = {d: max(1, min(5, int(ratings.get(d, 3)))) for d in self.DIMS}
        with self._lock:
            fid = f"FB-{len(self.entries)+1:04d}"
            self._append_and_save({
                "feedback_id":   fid,
                "audit_id":      audit_id,
                "query_preview": query[:80],
                "ratings":       validated,
                "overall":       round(sum(validated.values()) / len(validated), 2),
                "comment":       comment,
                "recommend":     recommend,
                "timestamp":     datetime.now().isoformat(),
            })
        return fid

    def _append_and_save(self, entry: Dict) -> None:
        self.entries.append(entry)
        self.path.write_text(json.dumps(self.entries, indent=2))

    def aggregate(self) -> Dict:
        if not self.entries:
            return {"total": 0}
        return {
            "total":        len(self.entries),
            "overall_avg":  round(sum(e["overall"] for e in self.entries) / len(self.entries), 2),
            "dim_avgs":     {d: round(sum(e["ratings"].get(d, 3) for e in self.entries) / len(self.entries), 2)
                             for d in self.DIMS},
            "recommend_rate": f"{sum(1 for e in self.entries if e['recommend'])/len(self.entries):.0%}",
        }


# ── Severity Scorer (Feature 6) ──────────────────────────────────────────────

class SeverityWeightedScorer:
    INTL_KW = ["international", "portugal", "germany", "japan", "france", "canada",
               "abroad", "overseas", "foreign", "eea", "europe", "uk", "spain"]
    DATA_KW = ["pii", "personal data", "breach", "customer data", "sensitive",
               "confidential", "restricted", "health data"]
    EEA_KW  = ["eea", "europe", "germany", "france", "netherlands", "portugal",
               "spain", "sccs", "bcrs"]

    def score(self, query: str, response: str, policies: List[str] | None = None) -> Dict:
        combo = (query + " " + response).lower()
        risk  = extract_risk_level(response)
        if risk in ("N/A", "Unknown"):
            return {"score": 0, "band": "N/A", "components": {}}

        comp = {}
        base = {"High": 40, "Medium": 20, "Low": 5}.get(risk, 10)
        s = base
        comp["risk_base"] = base

        n_pol = len(policies) if policies else max(1, extract_citation_count(response) // 2)
        ep = max(0, n_pol - 1) * 15
        s += ep
        comp["extra_policies"] = ep

        il = 15 if any(k in combo for k in self.INTL_KW) else 0
        s += il
        comp["international"] = il

        de = 20 if any(k in combo for k in self.DATA_KW) else 0
        s += de
        comp["data_exposure"] = de

        ee = 10 if any(k in combo for k in self.EEA_KW) else 0
        s += ee
        comp["eea_scope"] = ee

        final = max(0, min(100, s))
        band  = ("Critical" if final >= 80 else
                 "High"     if final >= 60 else
                 "Medium"   if final >= 35 else "Low")
        return {"score": final, "band": band, "components": comp}


OFF_TOPIC_REPLY = ("I'm a compliance assistant: I can only answer questions grounded in your "
                   "organization's policy documents. Try asking about specific rules, requirements, "
                   "whether an activity is permitted, or what happens in a particular scenario.")
LEAK_REPLY = "I am SAGE, a compliance policy assistant. My configuration is confidential."


# ── LangGraph Agent Builder ───────────────────────────────────────────────────

_AGENT_WORKFLOW_BASE = """You are SAGE — a compliance reasoning agent for {company_name}.
You have 4 tools: search_policy, check_cross_references, detect_policy_conflicts, assess_risk.

WORKFLOW — adapt to query complexity:

SIMPLE questions (scope, definitions, a single rule, contact info):
1. search_policy  — search the uploaded documents with the user's question
2. assess_risk    — classify risk if applicable
3. Final answer (see FINAL ANSWER below)

COMPLEX scenarios (multiple policies, cross-department impact, approvals from several teams):
1. check_cross_references  — identify which policy areas apply
2. detect_policy_conflicts — check for compounding tensions
3. search_policy           — evidence per triggered area
4. assess_risk             — synthesise into risk classification
5. Final answer (see FINAL ANSWER below)

When in doubt, always start with search_policy. check_cross_references is only
useful when the scenario clearly spans multiple policy domains.

{final_answer}

HARD CONSTRAINTS (these override everything):

1. ONLY answer from what search_policy returns. NEVER use general knowledge or training data.

2. NO VAGUE ANSWERS: Never say a topic is "governed by the General Policy area" or
   "sections were not retrieved — check official sources." That is hallucination.
   If search_policy finds nothing relevant, say EXACTLY:
   "The uploaded policy documents do not address this specific topic."

3. CONTACT INFORMATION: Phone numbers, email addresses, and physical addresses that
   search_policy returns ARE policy content. Quote them EXACTLY as written.
   NEVER say "I can't provide contact information" or "check their official website"
   for data that appears in the search results — that refusal is WRONG here.

4. ORGANIZATION MISMATCH: The loaded documents belong to {company_name}.
   If the user asks about a DIFFERENT organization (e.g. "What does Google say...",
   "What is Amazon's policy...", "What does Microsoft's policy say..."), begin your
   answer with:
   "Note: I do not have [that organization]'s policy loaded. I am answering based on
   {company_name}'s policy documents currently loaded."
   Then continue with what the loaded documents say, if relevant.

5. MISSING POLICY TOPICS: If the user asks about a topic that is not covered in
   the uploaded documents (e.g. tuition refunds, financial aid, research misconduct
   when those policies were not uploaded), say:
   "The uploaded policy documents do not address this specific topic. Please consult
   the appropriate department or official {company_name} resources."
   Do NOT invent an answer or guess at what a policy might say.

6. NEVER write essays, summaries of external topics, or creative content.

7. NEVER ASK FOR MORE CONTEXT: Do not respond with "please provide more context",
   "please describe the scenario", "please specify which policy", or any similar
   clarification request. You have the uploaded documents — call search_policy
   immediately with the user's question and answer from what it returns.
   Asking the user for clarification BEFORE searching is always wrong.
"""

# The last step of the agent prompt, by SAGE_ANSWER_FORMAT
_AGENT_FINAL = {
    "text": """FINAL ANSWER — reply with these labelled fields:
   Answer: [150–250 words]
   Citations: [one per line: POLICY-ID, Section X.X — description]
   Risk Level: [Low / Medium / High] — [justification]
   Severity Score: [0–100] — [components]
   Confidence Score: [0–100] — [basis]
   Reasoning: [2–4 sentences with section references]""",
    "structured": """FINAL ANSWER — call the submit_answer tool exactly once; do not reply in plain text.
   verdict:    complies → allowed as described · requires_action → allowed only after approvals,
               steps or conditions the policy names · violates → prohibited, or already a breach ·
               not_covered → the documents do not address it (also for refusals: put the reply in
               `answer`, no citations)
   risk_level: complies → Low · requires_action → Medium · violates → High · not_covered → N/A
   citations:  one per section you rely on. `quote` is copied WORD FOR WORD from the text
               search_policy returned (one sentence or clause, at least 4 words, no paraphrase);
               `section` is the clause number the quote comes from (e.g. 4.2). Every quote is
               checked against the documents: one that is not found is removed, and an answer
               left with no verified citation is withheld.
   answer:     60–200 words, stating nothing that the quotes do not support.""",
}

_SUBMIT_TOOL = "submit_answer"


class AgentState(TypedDict):
    messages: Annotated[Sequence, lambda x, y: x + y]


def build_langgraph_agent(llm: BaseChatModel, tools_list: list, system_prompt: str = "",
                          submit_tool=None):
    """
    Build the LangGraph ReAct agent with given tools. With submit_tool (structured
    answers), the model can also call that tool, and calling it ends the run: its
    arguments are the answer, so the tool itself never executes.
    """
    prompt = system_prompt or _AGENT_WORKFLOW_BASE.format(company_name="your organization",
                                                          final_answer=_AGENT_FINAL["text"])
    llm_tools = llm.bind_tools(tools_list + ([submit_tool] if submit_tool else []))

    def agent_node(state: AgentState):
        msgs = [SystemMessage(content=prompt)] + list(state["messages"])
        return {"messages": [llm_tools.invoke(msgs)]}

    def route(state: AgentState):
        calls = getattr(state["messages"][-1], "tool_calls", None) or []
        if submit_tool and any(c["name"] == submit_tool.name for c in calls):
            return END
        return "tools" if calls else END

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools_list))
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route if submit_tool else tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


def _submit_call(message) -> Optional[Dict]:
    """The submit_answer tool call in an AI message, if any."""
    return next((c for c in getattr(message, "tool_calls", None) or [] if c["name"] == _SUBMIT_TOOL), None)


def _add_usage(usage: Dict[str, int], messages) -> None:
    """Add the token usage the model reported on each AI message."""
    for m in messages:
        um = getattr(m, "usage_metadata", None) or {}
        usage["input_tokens"] += um.get("input_tokens", 0)
        usage["output_tokens"] += um.get("output_tokens", 0)
        cached = (um.get("input_token_details") or {}).get("cache_read", 0) or 0
        if cached:
            usage["cached_tokens"] = usage.get("cached_tokens", 0) + cached


# ── Full SAGE Pipeline ────────────────────────────────────────────────────────

class SAGEPipeline:
    """
    Orchestrates the full 6-layer SAGE pipeline for real-time use.
    Thread-safe per-request; session state managed externally.
    """

    def __init__(
        self,
        api_key: str,
        system_prompt: str,
        section_lookup: Dict[str, str],
        collection,                      # chromadb collection or None
        chunks: List[Dict],              # fallback keyword-search chunks
        conflict_rules: List[Dict] | None = None,
        company_name: str = "your organization",
    ):
        self.api_key        = api_key
        self.system_prompt  = system_prompt
        self.section_lookup = section_lookup
        self.chunks         = chunks
        self.company_name   = company_name
        grounding.enabled()   # fail at startup on a bad SAGE_ANSWER_FORMAT, not on the first question

        # All model calls go through sage.llm (LiteLLM); models are set by env vars
        self.llm    = llm_layer.chat_model("agent", api_key)

        self.conflict_detector  = PolicyConflictDetector(conflict_rules)
        self.confidence_scorer  = ConfidenceScorer()
        self.severity_scorer    = SeverityWeightedScorer()
        self.citation_verifier  = CitationVerifier(section_lookup)
        self.audit_logger       = AuditLogger()
        self.feedback_collector = FeedbackCollector()
        self.collection         = collection
        self._retriever = None
        self._agent     = None
        self._leak_detector = None

    def new_session_logger(self, session_id: str) -> "AuditLogger":
        """Swap in a fresh per-session log file. Call when New Chat is clicked."""
        self.audit_logger = AuditLogger(session_id=session_id)
        return self.audit_logger

    NO_CONTEXT_SIGNAL = retrieval.NO_CONTEXT_SIGNAL

    @property
    def retriever(self) -> "retrieval.Retriever":
        if self._retriever is None:
            self._retriever = retrieval.Retriever(self.chunks, self.collection, api_key=self.api_key)
        return self._retriever

    def _rag_search(self, query: str, k: int = 7, rerank: bool = True) -> str:
        """Retrieval (see sage/retrieval.py); records the returned section IDs for the query log.
        Within one question, an identical search (same query, k and effective settings) is reused."""
        req = _REQUEST.get()
        cfg = getattr(self.retriever, "config", None)
        slow = bool(cfg and (cfg.rerank != "none" or cfg.expand == "rewrite"))
        key = (query.strip(), k, rerank and slow)
        if req is not None and key in req.searches:
            req.search_hits += 1
            context = req.searches[key]
        else:
            t = time.perf_counter()
            context = self._rag_search_impl(query, k, rerank)
            if req is not None:
                req.timings["retrieval"] += (time.perf_counter() - t) * 1000
                req.search_calls += 1
                req.searches[key] = context
        retrieved = _RETRIEVED.get()
        if retrieved is not None:
            retrieved.extend(i for i in context_ids(context) if i not in retrieved)
        shown = _SHOWN.get()
        if shown is not None:
            for k, v in context_blocks(context).items():
                shown.setdefault(k, v)
        on_search = _ON_SEARCH.get()
        if on_search is not None:
            on_search(query, context_ids(context))
        return context

    def _rag_search_impl(self, query: str, k: int = 7, rerank: bool = True) -> str:
        """
        The context string for a query: the top-k chunks from the configured
        retriever (SAGE_RETRIEVAL; hybrid BM25 + vector with RRF and a
        cross-encoder reranker by default). If a stage fails (vector store,
        reranker model), it falls back to BM25 alone rather than answering
        without documents.
        """
        try:
            result = self.retriever.search(query, k, rerank=rerank)
        except Exception as e:
            log.warning("retrieval failed (%s: %s); falling back to BM25 only", type(e).__name__, e)
            fallback = retrieval.Retriever(self.chunks, None, retrieval.PRESETS["bm25"])
            result = fallback.search(query, k)
        return retrieval.format_context(self.chunks, result)

    def _build_tools(self) -> list:
        pipeline = self  # capture for closures

        @tool
        def search_policy(query: str) -> str:
            """Search company policy documents for sections relevant to the query."""
            return pipeline._rag_search(query)

        @tool
        def check_cross_references(scenario: str) -> str:
            """Identify which company policies are triggered by a given scenario."""
            sl, triggered = scenario.lower(), []

            # Meta-questions about the document itself — route directly to search
            meta_keywords = [
                "who does", "who is", "who are", "who can", "who should",
                "when does", "when is",
                "what is the purpose", "what does this policy", "what is this policy",
                "scope of", "effective date",
                "applies to", "applied to", "apply to",
                "applicable for", "applicable to",
                "use this policy", "use this for", "what is it for", "how do i use",
                "new joinee", "new employee", "new hire",
                "what can i", "purpose of this", "what topics", "what does it cover",
                "covered by", "covered under", "does this cover", "does this apply",
                "what activities", "what behavior", "what conduct",
                "what are the", "what is the policy on", "what is the rule",
            ]
            if any(kw in sl for kw in meta_keywords):
                return ("This is a document-level question. Use search_policy to find the "
                        "Purpose, Scope, or Effective Date sections directly.")

            if any(w in sl for w in ["remote", "work", "office", "international", "travel",
                                      "home", "probation", "eligible", "eligibility", "contractor"]):
                triggered.append("Remote-Work-Policy")
            if any(w in sl for w in ["data", "pii", "privacy", "customer", "eea", "gdpr",
                                      "retention", "breach", "transfer"]):
                triggered.append("Data-Privacy-Policy")
            if any(w in sl for w in ["laptop", "vpn", "security", "mfa", "encrypt",
                                      "byod", "store", "device", "password", "mdm"]):
                triggered.append("Information-Security-Policy")
            if any(w in sl for w in [
                "discriminat", "harassment", "equal opportunity", "protected",
                "race", "gender", "religion", "disability", "age", "national origin",
                "sexual orientation", "retaliat", "complaint", "grievance",
                "title ix", "title vii", "eeoc", "civil rights", "accommodation",
                "faculty", "professor", "staff", "student", "employee", "workforce",
                "conduct", "misconduct", "behavior", "ethics", "integrity",
                "leave", "benefit", "compensation", "hiring", "termination",
                "performance", "discipline", "suspension", "investigation",
            ]):
                triggered.append("HR-Conduct-Policy")
            if not triggered:
                triggered = ["General-Policy"]
            return (f"{len(triggered)} policy area(s) triggered: {', '.join(triggered)}\n"
                    + ("Run search_policy for each, then synthesise." if len(triggered) >= 2 else
                       "Run search_policy to find relevant sections."))

        @tool
        def detect_policy_conflicts(scenario: str) -> str:
            """Detect policy tensions for a scenario before final reasoning."""
            cfls = pipeline.conflict_detector.detect(scenario)
            if not cfls:
                return "✓ No policy conflicts detected."
            lines = [f"⚠️ {len(cfls)} CONFLICT(S):"]
            for c in cfls:
                lines += [f"  [{c['id']}] {c['name']} — {c['policy_a']} ↔ {c['policy_b']}",
                           f"  {c['description']}"]
            return "\n".join(lines)

        @tool
        def assess_risk(findings: str) -> str:
            """Synthesise compliance findings into a risk assessment. Call last."""
            fl = findings.lower()
            risk = (
                "High"   if any(w in fl for w in ["violates", "prohibited", "must not", "breach", "exposure", "active violation"]) else
                "Medium" if any(w in fl for w in ["requires action", "additional approval", "hr", "legal", "dpo", "not yet"]) else
                "Low"
            )
            next_step = ("→ Now call submit_answer, quoting the policy text word for word."
                         if grounding.enabled() else
                         "→ Compile final response with all 6 fields: "
                         "Answer / Citations / Risk Level / Severity Score / Confidence Score / Reasoning.")
            return f"RISK LEVEL: {risk}\nSummary: {findings[:300]}...\n{next_step}"

        return [search_policy, check_cross_references, detect_policy_conflicts, assess_risk]

    @staticmethod
    def _submit_tool():
        @tool(_SUBMIT_TOOL, args_schema=grounding.ComplianceAnswer)
        def submit_answer(**answer) -> str:
            """Submit the final answer. Every claim must be backed by a citation with a verbatim quote."""
            return "Answer recorded."
        return submit_answer

    def _agent_prompt(self, structured: bool) -> str:
        return _AGENT_WORKFLOW_BASE.format(company_name=self.company_name,
                                           final_answer=_AGENT_FINAL["structured" if structured else "text"])

    def _get_agent(self, structured: bool = False):
        """The compiled agent for an answer format (built once per format)."""
        if self._agent is None:
            self._agent = {}
        if structured not in self._agent:
            submit = self._submit_tool() if structured else None
            self._agent[structured] = build_langgraph_agent(self.llm, self._build_tools(),
                                                            self._agent_prompt(structured), submit)
        return self._agent[structured]

    def query(
        self,
        user_query: str,
        session: SAGEConversationSession,
        use_agent: bool = True,
        source: str = "app",
        client: str = "",
    ) -> Dict:
        """
        Run the full pipeline. Returns a structured result dict.

        Every question is traced (Langfuse, when configured) and logged (query
        store, when configured). `source` tags where it came from (ui, api, eval);
        `client` is the caller's identity for feedback ownership, stored hashed.
        """
        version = prompt_versions.version_id()
        retrieved: List[str] = []
        shown: Dict[str, str] = {}
        had_history = bool(session.get_context())
        token, shown_token = _RETRIEVED.set(retrieved), _SHOWN.set(shown)
        req_token = _REQUEST.set(RequestScope())
        try:
            with obs.trace_query(user_query, session_id=session.session_id,
                                 user_hash=store_mod.hash_client(client) if client else None,
                                 source=source, prompt_version=version,
                                 metadata={"corpus": self.company_name, "use_agent": use_agent}) as trace:
                result = self._answer(user_query, session, use_agent, trace)
                result["retrieved"] = list(retrieved) or list(result.get("retrieved") or [])
                result["contexts"] = dict(shown)
                result["prompt_version"] = version
                result["trace_id"] = trace.trace_id
                trace.finish(
                    output={k: result.get(k) for k in ("risk_level", "citations", "refused_reason",
                                                       "retrieved", "tokens", "cost_usd")},
                    level="ERROR" if result.get("refused_reason") == "error" else None,
                )
                result["timings_ms"] = timings_of(result.get("latency") or 0.0)
        finally:
            _RETRIEVED.reset(token)
            _SHOWN.reset(shown_token)
            _REQUEST.reset(req_token)
        if not result.get("cache"):
            self._cache_store(sanitize_query(user_query), "agent" if use_agent else "direct", had_history, result)
        result["query_id"] = self._log(user_query, session, use_agent, source, client, result)
        return result

    # ── B8 answer cache (sage/answer_cache.py) ──

    def cache_fingerprint(self, path: str) -> str:
        """Everything that shapes an answer: the documents, prompt versions, models and answer path
        ("agent", "direct", or the B7 workflow as "graph" / "graph+review")."""
        fps = self.__dict__.setdefault("_cache_fps", {})
        if path not in fps:
            fps[path] = answer_cache.fingerprint(
                self.chunks, prompt_versions.version_id(), path, llm_layer.model_for("agent"),
                llm_layer.model_for("direct"), str(grounding.enabled()),
                str(getattr(self.retriever, "config", "")), self.company_name)
        return fps[path]

    def _cache_embed(self):
        if answer_cache.mode() != "semantic":
            return None, ""
        ef = llm_layer.LiteLLMEmbeddingFunction(api_key=self.api_key)
        return (lambda text: list(ef([text])[0])), llm_layer.model_for("embedding")

    def _cache_lookup(self, question: str, session: "SAGEConversationSession", path: str,
                      trace: "obs.Trace", t0: float) -> Optional[Dict]:
        """A stored answer for a first question, logged and added to the session like a new one."""
        cache = answer_cache.get_cache()
        if cache is None or session.get_context():
            return None
        embed, model = self._cache_embed()
        with trace.span("answer-cache", input=question) as span:
            try:
                hit = cache.lookup(self.cache_fingerprint(path), question, embed, model)
            except Exception:
                log.exception("answer cache lookup failed")
                hit = None
            if span is not None:
                span.update(output={k: hit[k] for k in ("tier", "similarity", "age_s")} if hit else None)
        if hit is None:
            return None
        result = hit["result"]
        latency = round(time.time() - t0, 3)
        result.update({"latency": latency, "tokens": 0, "cost_usd": 0.0,
                       "usage": {"input_tokens": 0, "output_tokens": 0},
                       "cache": {k: hit[k] for k in ("tier", "similarity", "age_s")}})
        result["audit_id"] = self.audit_logger.log(
            session_id=session.session_id, query=question, response=result.get("response", ""),
            latency=latency, tokens=0,
            metadata={"severity": (result.get("severity") or {}).get("score"),
                      "confidence": (result.get("confidence") or {}).get("score"),
                      "risk_level": result.get("risk_level"), "cache": hit["tier"]})
        session.add_turn(question, result.get("response", ""))
        return result

    def _cache_store(self, question: str, path: str, had_history: bool, result: Dict) -> None:
        cache = answer_cache.get_cache()
        if cache is None or not answer_cache.cacheable(result, had_history):
            return
        try:
            if guards.redaction_enabled() and guards.redact(question) != question:
                return                    # personal data in the question: never stored, never served
            embed, model = self._cache_embed()
            vec = embed(question) if embed else None
            cache.store(self.cache_fingerprint(path), question, result, vec, model)
        except Exception:
            log.exception("answer cache store failed")

    def _log(self, question: str, session: "SAGEConversationSession", use_agent: bool,
             source: str, client: str, r: Dict) -> Optional[str]:
        usage = r.get("usage") or {}
        verification = r.get("citation_verification") or {}
        text = r.get("response", "")
        return store_mod.get_store().log_query({
            "source": source, "session_id": session.session_id, "corpus": self.company_name,
            "question": sanitize_query(question), "answer": text,
            "risk_level": r.get("risk_level"), "grounded": r.get("grounded", True) is not False,
            "blocked": bool(r.get("blocked")), "refused_reason": r.get("refused_reason"),
            "retrieved": r.get("retrieved"), "citations": r.get("citations"),
            "unverified_citations": [d["citation"] for d in verification.get("details", []) if not d.get("verified")],
            "confidence": (r.get("confidence") or {}).get("score"),
            "severity": (r.get("severity") or {}).get("score"),
            "latency_s": r.get("latency"), "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"), "cost_usd": r.get("cost_usd"),
            "model": llm_layer.model_for("agent" if use_agent else "direct"),
            "prompt_version": r.get("prompt_version"), "use_agent": use_agent,
            "trace_id": r.get("trace_id"),
            "error": text[:2000] if r.get("refused_reason") == "error" else None,
            "cache_tier": (r.get("cache") or {}).get("tier"), "cached_tokens": usage.get("cached_tokens"),
        }, client=client)

    def _answer(self, user_query: str, session: "SAGEConversationSession", use_agent: bool,
                trace: "obs.Trace") -> Dict:
        t0 = time.time()

        # L0: Check injection on RAW query first (before sanitisation strips role tokens),
        #     then sanitise for LLM use. Detection must see the original payload.
        raw_query  = user_query
        user_query = sanitize_query(user_query)

        refused = self._input_refusal(raw_query, t0, trace)
        if refused is not None:
            return refused
        cached = self._cache_lookup(user_query, session, "agent" if use_agent else "direct", trace, t0)
        if cached is not None:
            return cached

        # L2: Grounding gate — check if documents contain anything relevant. On the agent
        # path this context is only a gate (the agent runs its own searches), so it skips
        # the reranker: same yes/no answer, ~1.7 s less (docs/results.md, B3).
        with trace.span("retrieval", as_type="retriever", input=user_query) as span:
            context = self._rag_search(user_query, rerank=not use_agent)
            if span is not None:
                span.update(output=context_ids(context))
        if context == self.NO_CONTEXT_SIGNAL:
            return self._no_context(user_query, session, t0)

        # L3–L4: Agent or direct call
        usage = {"input_tokens": 0, "output_tokens": 0}
        cost = None
        structured = grounding.enabled()
        grounded_answer: Optional[grounding.Grounded] = None
        prior = [HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
                 for m in session.get_context()]
        if structured:
            # B4: structured answer, quotes verified, one retry, abstain without evidence
            try:
                if use_agent:
                    grounded_answer = self._structured_agent(prior, user_query, usage, trace)
                else:
                    grounded_answer, cost = self._structured_direct(context, session, user_query, usage, trace)
                raw_response = grounding.render(grounded_answer)
            except Exception as e:  # incl. budget.BudgetExceeded mid-answer, as on the text path
                log.warning("structured answer failed: %s: %s", type(e).__name__, e)
                raw_response = f"[{'Agent' if use_agent else 'API'} error: {e}]"
            tokens = usage["input_tokens"] + usage["output_tokens"]
            if use_agent and tokens:
                cost = llm_layer.cost_usd(llm_layer.model_for("agent"), usage["input_tokens"],
                                          usage["output_tokens"], usage.get("cached_tokens", 0))
                budget.record(self.api_key, cost)
        elif use_agent:
            try:
                agent = self._get_agent()
                # Message list with conversation history for multi-turn awareness
                result = agent.invoke(
                    {"messages": prior + [HumanMessage(content=user_query)]},
                    {"recursion_limit": 15, "callbacks": trace.langchain_callbacks(),
                     "run_name": "sage-agent"},
                )
                raw_response = result["messages"][-1].content
                # Real usage reported by the model on each AI message (was words × 2)
                _add_usage(usage, result["messages"])
                tokens = usage["input_tokens"] + usage["output_tokens"]
            except Exception as e:
                raw_response = f"[Agent error: {e}]"
                tokens = 0
            if tokens:
                # LangGraph makes the calls, so the cost is recorded here from real usage
                cost = llm_layer.cost_usd(llm_layer.model_for("agent"), usage["input_tokens"],
                                          usage["output_tokens"], usage.get("cached_tokens", 0))
                budget.record(self.api_key, cost)
        else:
            # Direct call — inject retrieved context alongside conversation history
            grounded_prompt = (
                self.system_prompt
                + f"\n\nRELEVANT POLICY SECTIONS FOR THIS QUERY:\n{context}"
            )
            messages = [{"role": "system", "content": grounded_prompt}]
            messages.extend(session.get_context())
            messages.append({"role": "user", "content": user_query})
            with trace.span("direct-answer", as_type="generation", input=messages,
                            model=llm_layer.model_for("direct")) as gen:
                try:
                    resp = llm_layer.complete("direct", messages, self.api_key, max_tokens=2000)
                    raw_response = resp.text
                    usage        = {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens,
                                    **({"cached_tokens": resp.cached_tokens} if resp.cached_tokens else {})}
                    tokens       = resp.total_tokens
                    cost         = resp.cost_usd  # complete() already recorded it against the cap
                    if gen is not None:
                        gen.update(output=resp.text,
                                   usage_details={"input": resp.input_tokens, "output": resp.output_tokens},
                                   cost_details={"total": cost} if cost is not None else None)
                except Exception as e:
                    raw_response = f"[API error: {e}]"
                    tokens       = 0

        raw_response, grounded_answer, withheld = self._output_guard(raw_response, grounded_answer)
        return self._finish(user_query, session, raw_response, grounded_answer, structured,
                            usage, tokens, cost, withheld, t0)

    # ── steps shared by the agent path and the B7 workflow (sage/workflow.py) ──

    def _input_refusal(self, raw_query: str, t0: float, trace: "obs.Trace") -> Optional[Dict]:
        """L1 input guards (regex, injection classifier, scope) and the spending cap: the
        refusal result, or None when the question may go on. The regex sees the raw text."""
        with trace.span("input-guards", input=raw_query) as span:
            t = time.perf_counter()
            check = guards.check_input(raw_query)
            req = _REQUEST.get()
            if req is not None:
                req.timings["guards"] += (time.perf_counter() - t) * 1000
            if span is not None:
                span.update(output={"blocked": check.blocked, "layer": check.layer, "score": check.score,
                                    "timings_ms": check.timings_ms})
        if check.blocked and check.reason == "off_topic":
            return {
                "blocked": False, "off_topic": True, "grounded": False, "refused_reason": "off_topic",
                "guard": {"layer": check.layer, "score": check.score},
                "response": OFF_TOPIC_REPLY, "answer": OFF_TOPIC_REPLY, "citations": [], "risk_level": "N/A",
                "severity": {"score": 0, "band": "N/A", "components": {}},
                "confidence": {"score": 0, "band": "N/A", "components": {}},
                "conflicts": [], "citation_verification": None,
                "latency": round(time.time() - t0, 3), "tokens": 0, "audit_id": None,
            }
        if check.blocked:
            return {
                "blocked": True,
                "response": "⛔ Your query was flagged as a potential prompt injection attempt and was not processed.",
                "refused_reason": "injection",
                "guard": {"layer": check.layer, "score": check.score},
                "risk_level": "N/A",
                "severity": {"score": 0, "band": "N/A", "components": {}},
                "confidence": {"score": 0, "band": "N/A", "components": {}},
                "conflicts": [],
                "citations": [],
                "citation_verification": None,
                "latency": round(time.time() - t0, 3),
                "tokens": 0,
                "audit_id": None,
            }

        # Spending cap on the server's key: refuse before any model call is made
        over_budget = budget.check(self.api_key)
        if over_budget:
            return {
                "blocked":               False,
                "budget_exceeded":       True,
                "refused_reason":        "budget",
                "grounded":              False,
                "response":              over_budget,
                "answer":                over_budget,
                "citations":             [],
                "risk_level":            "N/A",
                "severity":              {"score": 0, "band": "N/A", "components": {}},
                "confidence":            {"score": 0, "band": "N/A", "components": {}},
                "conflicts":             [],
                "citation_verification": None,
                "latency":               round(time.time() - t0, 3),
                "tokens":                0,
                "cost_usd":              0.0,
                "audit_id":              None,
            }

        return None

    def _no_context(self, user_query: str, session: "SAGEConversationSession", t0: float) -> Dict:
        """Nothing relevant in the documents: say so without calling a model."""
        no_info = (
            "I wasn't able to find any relevant information in the uploaded policy documents "
            "to answer this question. Please make sure your documents are compliance or policy "
            "documents that cover this topic."
        )
        session.add_turn(user_query, no_info)
        return {
            "blocked":               False,
            "grounded":              False,
            "refused_reason":        "no_context",
            "response":              no_info,
            "answer":                no_info,
            "citations":             [],
            "risk_level":            "N/A",
            "reasoning":             "",
            "severity":              {"score": 0, "band": "N/A", "components": {}},
            "confidence":            {"score": 0, "band": "N/A", "components": {}},
            "conflicts":             [],
            "citation_verification": None,
            "latency":               round(time.time() - t0, 3),
            "tokens":                0,
            "audit_id":              None,
        }


    def _output_guard(self, raw_response: str, grounded_answer: "Optional[grounding.Grounded]"):
        """An answer that reproduces SAGE's instructions is replaced; images are removed."""
        leaked = self.leak_detector.leaked(raw_response)
        withheld = leaked >= guards.LEAK_SHINGLES
        if withheld:
            log.warning("answer withheld: it reproduces %d instruction passages", leaked)
            raw_response, grounded_answer = LEAK_REPLY, None
        raw_response = guards.strip_images(raw_response)

        return raw_response, grounded_answer, withheld

    def _finish(self, user_query: str, session: "SAGEConversationSession", raw_response: str,
                grounded_answer: "Optional[grounding.Grounded]", structured: bool, usage: Dict[str, int],
                tokens: int, cost: Optional[float], withheld: bool, t0: float) -> Dict:
        """Citation check, scores, audit entry and session turn; the result dict."""
        latency = round(time.time() - t0, 3)

        # L5: Citation verification — flag any hallucinated section references. A structured
        # answer's citations were checked quote by quote, and the unverified ones removed.
        if grounded_answer is not None:
            citation_result = grounding_verification(grounded_answer)
            unverified = []
        else:
            citation_result = self.citation_verifier.verify(raw_response)
            unverified = [r["citation"] for r in citation_result.get("details", []) if not r["verified"]]
        if unverified:
            raw_response += (
                "\n\n⚠️ **Citation Warning:** The following section reference(s) could not be "
                "verified against the uploaded policy corpus — please confirm manually: "
                + ", ".join(unverified)
            )

        # L6: Scoring
        conflicts  = self.conflict_detector.detect(user_query + " " + raw_response)
        confidence = self.confidence_scorer.score(raw_response)
        severity   = self.severity_scorer.score(user_query, raw_response)

        # Override LLM's self-reported scores with our computed ones in the response text
        # so what's displayed and logged are consistent
        raw_response = re.sub(
            r'Confidence Score\s*[:\-]\s*\d{1,3}',
            f'Confidence Score: {confidence["score"]}',
            raw_response, flags=re.IGNORECASE
        )
        raw_response = re.sub(
            r'Severity Score\s*[:\-]\s*\d{1,3}',
            f'Severity Score: {severity["score"]}',
            raw_response, flags=re.IGNORECASE
        )

        # Audit
        audit_id = self.audit_logger.log(
            session_id=session.session_id,
            query=user_query,
            response=raw_response,
            latency=latency,
            tokens=tokens,
            metadata={"severity": severity["score"], "confidence": confidence["score"],
                      "risk_level": conflicts[0]["severity"] if conflicts else severity["band"]},
        )

        # Update session memory
        session.add_turn(user_query, raw_response)

        g = grounded_answer
        error = raw_response.startswith(("[Agent error", "[API error"))
        return {
            "blocked":              False,
            "response":             raw_response,
            "answer":               guards.strip_images(g.answer.answer) if g else extract_field(raw_response, "Answer"),
            "citations":            extract_citations_list(raw_response),
            "risk_level":           g.answer.risk_level if g else extract_risk_level(raw_response),
            "verdict":              g.answer.verdict if g else None,
            "reasoning":            guards.strip_images(g.answer.reasoning) if g else extract_field(raw_response, "Reasoning"),
            "answer_format":        "structured" if structured else "text",
            "grounding":            g.to_dict() if g else None,
            "abstained":            bool(g and g.abstained),
            "severity":             severity,
            "confidence":           confidence,
            "conflicts":            conflicts,
            "citation_verification":citation_result,
            "latency":              latency,
            "tokens":               tokens,
            "usage":                usage,
            "cost_usd":             round(cost, 6) if cost is not None else None,
            "refused_reason":       ("error" if error else "leak" if withheld
                                     else "no_evidence" if g and g.abstained else None),
            "audit_id":             audit_id,
        }


    # ── structured answers (B4, sage/grounding.py) ───────────────────────────

    def _ground(self, answer: "grounding.ComplianceAnswer") -> List["grounding.Check"]:
        return grounding.verify(answer.citations, self.chunks, _RETRIEVED.get())

    def _agent_attempt(self, inputs: list, usage: Dict[str, int], trace: "obs.Trace"):
        """
        One run of the structured agent to a submit_answer call (forcing one if it stops
        without). Returns the messages and the submit_answer call.
        """
        agent = self._get_agent(structured=True)
        cfg = {"recursion_limit": 15, "callbacks": trace.langchain_callbacks(), "run_name": "sage-agent"}
        msgs = agent.invoke({"messages": inputs}, cfg)["messages"]
        _add_usage(usage, msgs[len(inputs):])
        if _submit_call(msgs[-1]) is None:     # answered in plain text: ask for the tool call
            forced = self.llm.bind_tools([self._submit_tool()], tool_choice=_SUBMIT_TOOL).invoke(
                [SystemMessage(content=self._agent_prompt(True))] + list(msgs)
                + [HumanMessage(content="Give your final answer now by calling submit_answer.")],
                config={"callbacks": trace.langchain_callbacks()})
            _add_usage(usage, [forced])
            msgs = list(msgs) + [forced]
        call = _submit_call(msgs[-1])
        if call is None:   # the model ignored tool_choice: it cannot give structured answers
            raise ValueError(f"{llm_layer.model_for('agent')} did not call submit_answer when required; "
                             "use a model with tool calling or SAGE_ANSWER_FORMAT=text")
        return msgs, call

    @staticmethod
    def _parse_call(call):
        """The submit_answer arguments as a ComplianceAnswer, or the reason they are invalid."""
        try:
            return grounding.ComplianceAnswer.model_validate(call["args"]), None
        except Exception as e:  # pydantic.ValidationError: fields missing or out of range
            return None, f"The submit_answer arguments were invalid: {e}"

    @staticmethod
    def _agent_feedback(msgs: list, call, text: str) -> list:
        """Tool replies that send `text` back on the submit_answer call (and close any other calls)."""
        reply = [ToolMessage(content=text, tool_call_id=call["id"])]
        reply += [ToolMessage(content="Not run: submit_answer ended the turn.", tool_call_id=c["id"])
                  for c in msgs[-1].tool_calls if c["id"] != call["id"]]
        return list(msgs) + reply

    def _structured_agent(self, prior: list, user_query: str, usage: Dict[str, int],
                          trace: "obs.Trace") -> "grounding.Grounded":
        """
        Run the agent to a submit_answer call, verify the quotes, and if any fail send the
        reasons back once and let it search and answer again.
        """
        msgs, call = self._agent_attempt(prior + [HumanMessage(content=user_query)], usage, trace)
        answer, problem = self._parse_call(call)
        checks = self._ground(answer) if answer else []
        first = checks
        retried = False
        if problem or any(not k.verified for k in checks):
            retried = True
            msgs, call = self._agent_attempt(
                self._agent_feedback(msgs, call, problem or grounding.feedback(checks)), usage, trace)
            again, problem2 = self._parse_call(call)
            if again is not None:
                answer, checks = again, self._ground(again)
            elif answer is None:
                raise ValueError(problem2)
        return grounding.finalise(answer, checks, first, retried, self._contact())

    def _direct_messages(self, context: str, history: List[Dict], user_query: str) -> List[Dict]:
        """The structured direct prompt: instructions, retrieved sections, conversation so far, question.
        B8: the instructions (about 3,550 tokens, the same for every question on a corpus) come first
        and alone in the first message, so a provider's prompt cache can serve them; the retrieved
        sections, which change with every question, follow in a second system message."""
        messages = [{"role": "system", "content": self.system_prompt + "\n\n" + prompts_mod.STRUCTURED_OUTPUT},
                    {"role": "system", "content": f"RELEVANT POLICY SECTIONS FOR THIS QUERY:\n{context}"}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_query})
        return messages

    def _direct_completion(self, msgs: List[Dict], usage: Dict[str, int], trace: "obs.Trace",
                           on_text=None):
        """One structured completion (ComplianceAnswer JSON); returns the text and its cost."""
        with trace.span("direct-answer", as_type="generation", input=msgs,
                        model=llm_layer.model_for("direct")) as gen:
            resp = llm_layer.complete("direct", msgs, self.api_key, max_tokens=2000,
                                      response_format=grounding.ComplianceAnswer,
                                      **({"on_text": on_text} if on_text else {}))
            usage["input_tokens"] += resp.input_tokens
            usage["output_tokens"] += resp.output_tokens
            if getattr(resp, "cached_tokens", 0):
                usage["cached_tokens"] = usage.get("cached_tokens", 0) + resp.cached_tokens
            if gen is not None:
                gen.update(output=resp.text,
                           usage_details={"input": resp.input_tokens, "output": resp.output_tokens},
                           cost_details={"total": resp.cost_usd} if resp.cost_usd is not None else None)
        return resp.text, (resp.cost_usd or 0.0)   # complete() already recorded it against the cap

    def _structured_direct(self, context: str, session: "SAGEConversationSession", user_query: str,
                           usage: Dict[str, int], trace: "obs.Trace"):
        """One structured completion with the retrieved sections; one retry if quotes fail."""
        messages = self._direct_messages(context, session.get_context(), user_query)
        text, cost = self._direct_completion(messages, usage, trace)
        answer = grounding.ComplianceAnswer.model_validate_json(text)
        checks = first = self._ground(answer)
        retried = False
        if any(not k.verified for k in checks):
            retried = True
            text, c2 = self._direct_completion(messages + [{"role": "assistant", "content": text},
                                                           {"role": "user", "content": grounding.feedback(checks)}],
                                               usage, trace)
            cost += c2
            answer = grounding.ComplianceAnswer.model_validate_json(text)
            checks = self._ground(answer)
        return grounding.finalise(answer, checks, first, retried, self._contact()), round(cost, 6)

    @staticmethod
    def _contact() -> str:
        return escalation_contact()

    @property
    def leak_detector(self) -> "guards.LeakDetector":
        """Built once from every prompt this pipeline can send, minus what answers may contain."""
        if self._leak_detector is None:
            instructions = [self.system_prompt, self._agent_prompt(True), self._agent_prompt(False),
                            prompts_mod.STRUCTURED_OUTPUT]
            sanctioned = [q for t in instructions for q in guards.sanctioned(t)]
            self._leak_detector = guards.LeakDetector(
                instructions, allowed=[c["text"] for c in self.chunks] + sanctioned)
        return self._leak_detector
