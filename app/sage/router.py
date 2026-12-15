"""
B7 router: does a question need the full agent (several searches), or does one search answer it?

The fast path retrieves once and answers once. The full path is the tool-using agent, which can
search several times. A question whose rules sit in two or more sections of the documents loses
evidence on the fast path: on eval set v1.2 one search covered every expected section for 60 of
70 one-section questions but only 11 of 21 multi-section ones (docs/results.md, B7).

The router uses no model call. It sends a question to the full path when any of these holds:
  - it asks two things ("... and who approves it?", two question marks);
  - it touches two or more facets of a compliance scenario (place, data, device, network,
    time, other parties), each of which tends to bring in its own rule;
  - the top three retrieved sections come from two or more documents.
On v1.2 this caught 20 of 21 multi-section questions and sent 84 of 111 to the full path. An
LLM router (qwen2.5:7b, local) caught 12 of 21; it is not used. The facet words are general
compliance vocabulary, not tied to the demo corpus.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

FAST, FULL = "fast", "full"

FACETS = {
    "place": re.compile(r"\b(abroad|international(ly)?|overseas|travel(l?ing)?|countr(y|ies)|"
                        r"subsidiary|office in|relocat\w*|moving to)\b", re.I),
    "data": re.compile(r"\b(personal data|pii|customer (data|records?|list|emails?|report)|health data|"
                       r"financial data|sensitive|restricted|confidential)\b", re.I),
    "device": re.compile(r"\b(laptop|phone|tablet|device|usb|drive|desktop|personal (cloud|computer|account))\b",
                         re.I),
    "network": re.compile(r"\b(vpn|wi-?fi|caf[eé]|coffee shop|airport|hotel|public network)\b", re.I),
    "time": re.compile(r"\b(\d+\s*(days?|weeks?|months?|hours?)|deadline|by when|how soon|within)\b", re.I),
    "parties": re.compile(r"\b(vendor|partner|contractor|colleague|third[- ]party|external|supplier)\b", re.I),
}
# "from Germany", "in Japan": a capitalised place after from/in/to (not sentence-initial words)
_PLACE_NAME = re.compile(r"\b(?:from|in|to) (?!I\b|My\b|Our\b|The\b)[A-Z][a-z]{2,}")
_SECOND_ASK = re.compile(r"\b(and|also)\b,? (who|what|when|how|whose|which|will|do|does|can|must|should)\b", re.I)
_CONTEXT_HEAD = re.compile(r"^\[\d+\] (\S+) §\S+$", re.M)


@dataclass
class Route:
    path: str
    signals: List[str] = field(default_factory=list)


def facets(question: str) -> List[str]:
    found = [name for name, rx in FACETS.items() if rx.search(question)]
    if "place" not in found and _PLACE_NAME.search(question):
        found.append("place")
    return found


def decide(question: str, context: str = "") -> Route:
    """Route a question; `context` is the retrieval gate's ranked context (core.format_context)."""
    signals = []
    if question.count("?") >= 2 or _SECOND_ASK.search(question):
        signals.append("asks two things")
    f = facets(question)
    if len(f) >= 2:
        signals.append("facets: " + ", ".join(f))
    top_docs = _CONTEXT_HEAD.findall(context)[:3]
    if len(set(top_docs)) >= 2:
        signals.append("top results from " + ", ".join(sorted(set(top_docs))))
    return Route(FULL if signals else FAST, signals)
