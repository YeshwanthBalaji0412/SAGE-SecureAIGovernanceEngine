"""
Grounded answers (B4): a structured answer, citations proved by verbatim quotes,
and abstention when nothing could be proved.

1. The model returns a ComplianceAnswer (provider structured output on the direct
   path; a `submit_answer` tool call on the agent path), so no regex parsing of
   free text decides the verdict.
2. verify() checks every citation: its quote must appear word for word (after
   normalising case, whitespace, quotes and dashes) in the text of the section it
   cites. A citation that fails is sent back to the model once with the reason;
   whatever still fails is removed from the answer and reported.
3. If no citation survives and the model claimed the documents cover the
   question, SAGE abstains: "not enough evidence", REQUIRES ACTION, and a pointer
   to a person, instead of a verdict nobody can check.
4. render() writes the answer back in the six labelled fields v1 used
   (Answer / Citations / Risk Level / Severity / Confidence / Reasoning), so the
   UI, the audit log and the evals read one format.

SAGE_ANSWER_FORMAT=text restores v1's free-text answers (kept for the A/B).
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

Verdict = Literal["complies", "violates", "requires_action", "not_covered"]
RiskLevel = Literal["Low", "Medium", "High", "N/A"]

MIN_QUOTE_WORDS = 4
NOT_COVERED_TEXT = "The uploaded policy documents do not address this specific topic."
ABSTAIN_TEXT = ("SAGE could not find text in the loaded documents that settles this question, "
                "so it is not giving a verdict. Treat it as REQUIRES ACTION: confirm with {contact} "
                "before you proceed.")


class Citation(BaseModel):
    policy_id: str = Field(description="Policy ID exactly as shown in the search results, e.g. POL-RW-2025")
    section: str = Field(description="Section number as shown in the search results, e.g. 4 or 4.2")
    quote: str = Field(description="The exact words from that section that support the answer, copied "
                                   "verbatim from the search results (one sentence or clause, at least "
                                   "4 words). Do not paraphrase.")


class ComplianceAnswer(BaseModel):
    """Final answer. Every claim in `answer` must be supported by a citation's quote."""
    answer: str = Field(description="Direct answer to the user's question, grounded only in the quoted "
                                    "policy text (60-200 words).")
    verdict: Verdict = Field(description="complies: allowed as described. requires_action: allowed only "
                                         "after approvals or steps the policy names. violates: prohibited "
                                         "or already a breach. not_covered: the documents do not address it.")
    risk_level: RiskLevel = Field(description="Low for complies, Medium for requires_action, High for "
                                              "violates or data exposure, N/A for not_covered.")
    risk_justification: str = Field(description="One sentence: why this risk level.")
    citations: List[Citation] = Field(description="Every policy section the answer relies on, each with "
                                                  "a verbatim quote. Empty only for not_covered.")
    reasoning: str = Field(description="2-4 sentences connecting the quoted rules to the user's situation.")
    confidence: int = Field(ge=0, le=100, description="How certain the verdict is, 0-100.")


def enabled() -> bool:
    """SAGE_ANSWER_FORMAT: "structured" (default) or "text" (v1 free text)."""
    mode = os.environ.get("SAGE_ANSWER_FORMAT", "structured")
    if mode not in ("structured", "text"):
        raise ValueError(f"SAGE_ANSWER_FORMAT={mode!r}: choose structured or text")
    return mode == "structured"


# ── verification ─────────────────────────────────────────────────────────────

_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                        "—": "-", "−": "-", " ": " ", "§": " "})


def normalise(text: str) -> str:
    """Lowercase, NFKC, straight quotes and dashes, one space between words."""
    t = unicodedata.normalize("NFKC", text).translate(_TRANS).lower()
    return re.sub(r"\s+", " ", t).strip()


def _fragments(quote: str) -> List[str]:
    """A quote may elide text with "..." : each fragment must be found, in order."""
    q = normalise(quote).strip(" \"'")
    parts = [p.strip(" \"'.,;:") for p in re.split(r"\.\.\.|…|\[\.\.\.\]", q)]
    return [p for p in parts if p]


def clean_section(section: str) -> str:
    """"§ 4.2", "Section 4.2", "Sec. 4.2." -> "4.2"."""
    return re.sub(r"^(?:section|sec\.?|article|art\.?|§)\s*", "", section.strip(), flags=re.IGNORECASE).strip().rstrip(".")


def _policy_matches(cited: str, chunk_pid: str) -> bool:
    """Exact ID, or the ID as a whole token inside what the model wrote ("POL-RW-2025 (Remote Work)")."""
    cited, pid = cited.strip().upper(), chunk_pid.upper()
    return cited == pid or re.search(rf"(?<![\w-]){re.escape(pid)}(?![\w-])", cited) is not None


def _section_matches(cited: str, chunk_section: str) -> bool:
    """§4.2 is inside the chunk for section 4, and a chunk for 4.2 is inside a citation of §4."""
    cited, chunk_section = cited.strip().rstrip("."), chunk_section.strip().rstrip(".")
    return (cited == chunk_section or cited.startswith(chunk_section + ".")
            or chunk_section.startswith(cited + "."))


@dataclass
class Check:
    citation: Citation
    verified: bool
    reason: str                     # verified | quote_too_short | section_not_found | quote_not_found | quote_in_other_section
    source: Optional[str] = None    # source file of the chunk the quote was found in
    page: Optional[int] = None
    context: str = ""               # the chunk text around the quote, for display
    retrieved: bool = False         # the chunk was among those retrieved for this question

    def to_dict(self) -> Dict:
        return {"policy_id": self.citation.policy_id, "section": self.citation.section,
                "quote": self.citation.quote, "verified": self.verified, "reason": self.reason,
                "source": self.source, "page": self.page, "context": self.context,
                "retrieved": self.retrieved}


def _find(frags: List[str], text: str) -> int:
    """Position of the first fragment if all fragments occur in order, else -1."""
    t = normalise(text)
    pos, first = 0, -1
    for f in frags:
        i = t.find(f, pos)
        if i < 0:
            return -1
        if first < 0:
            first = i
        pos = i + len(f)
    return first


def section_text(chunk: Dict, section: str) -> str:
    """
    The text of `section` inside a chunk: a citation of §4.2 must quote clause 4.2,
    not any line of the §4 chunk. Falls back to the whole chunk when the clause
    numbering cannot be found (unnumbered documents, or the chunk is that section).
    """
    sec = section.strip().rstrip(".")
    if sec == chunk["section"].strip().rstrip(".") or "." not in sec:
        return chunk["text"]
    m = re.search(rf"^[ \t]*(?:Section[ \t]+)?{re.escape(sec)}(?![\d])(.*?)"
                  rf"(?=^[ \t]*(?:Section[ \t]+)?\d+(?:\.\d+)*(?![\d])[ \t.:]|\Z)",
                  chunk["text"], re.MULTILINE | re.DOTALL | re.IGNORECASE)
    return m.group(0) if m else chunk["text"]


def verify(citations: List[Citation], chunks: List[Dict], retrieved_ids: Optional[List[str]] = None) -> List[Check]:
    """Check each citation's quote against the text of the section it cites."""
    retrieved = set(retrieved_ids or [])
    out: List[Check] = []
    for c in citations:
        frags = _fragments(c.quote)
        if sum(len(f.split()) for f in frags) < MIN_QUOTE_WORDS:
            out.append(Check(c, False, "quote_too_short"))
            continue
        sec = clean_section(c.section)
        same = [ch for ch in chunks
                if _policy_matches(c.policy_id, ch["policy_id"]) and _section_matches(sec, ch["section"])]
        hit = next((ch for ch in same if _find(frags, section_text(ch, sec)) >= 0), None)
        if hit is not None:
            at = _find(frags, hit["text"])
            norm = normalise(hit["text"])
            # Keep the verified citation in the document's own form: its policy ID, a bare
            # section number, the quote on one line
            c = c.model_copy(update={"policy_id": hit["policy_id"], "section": sec,
                                     "quote": " ".join(c.quote.split())})
            out.append(Check(c, True, "verified", hit.get("source"), hit.get("page"),
                             norm[max(0, at - 80): at + len(" ".join(frags)) + 80],
                             f"{hit['policy_id']} §{hit['section']}" in retrieved))
        elif not same:
            out.append(Check(c, False, "section_not_found"))
        elif any(_find(frags, ch["text"]) >= 0 for ch in chunks):
            out.append(Check(c, False, "quote_in_other_section"))
        else:
            out.append(Check(c, False, "quote_not_found"))
    return out


def feedback(checks: List[Check]) -> str:
    """The message sent back to the model when citations fail."""
    lines = ["Some citations could not be verified. A quote must be copied word for word from the "
             "section it cites, as shown in the search results."]
    why = {"quote_too_short": "quote is shorter than 4 words",
           "section_not_found": "no such section in that policy",
           "quote_in_other_section": "the quote exists, but in a different section",
           "quote_not_found": "these words do not appear in that section"}
    for k in checks:
        if not k.verified:
            lines.append(f'- {k.citation.policy_id} §{k.citation.section}: "{k.citation.quote}" ({why[k.reason]})')
    lines.append("Fix them: search again if needed, then give your final answer with exact quotes, "
                 "or remove citations you cannot support.")
    return "\n".join(lines)


# ── result ───────────────────────────────────────────────────────────────────

@dataclass
class Grounded:
    answer: ComplianceAnswer          # after unverified citations were removed
    checks: List[Check]               # final checks (all verified unless abstained)
    first_checks: List[Check]         # checks of the model's first answer
    rejected: List[Check] = field(default_factory=list)
    retried: bool = False
    abstained: bool = False

    def to_dict(self) -> Dict:
        return {"verdict": self.answer.verdict, "risk_level": self.answer.risk_level,
                "model_confidence": self.answer.confidence, "abstained": self.abstained,
                "retried": self.retried,
                "citations": [k.to_dict() for k in self.checks],
                "rejected_citations": [k.to_dict() for k in self.rejected],
                "first_attempt": {"citations": len(self.first_checks),
                                  "verified": sum(k.verified for k in self.first_checks)}}


def finalise(answer: ComplianceAnswer, checks: List[Check], first_checks: List[Check],
             retried: bool, contact: str) -> Grounded:
    """Drop unverified citations; abstain if a covered-topic answer has no verified evidence."""
    good = [k for k in checks if k.verified]
    bad = [k for k in checks if not k.verified]
    kept = answer.model_copy(update={"citations": [k.citation for k in good]})
    if answer.verdict != "not_covered" and not good:
        kept = kept.model_copy(update={
            "answer": ABSTAIN_TEXT.format(contact=contact),
            "verdict": "requires_action", "risk_level": "N/A",
            "risk_justification": "No verifiable evidence in the loaded documents.",
            "reasoning": (answer.reasoning + " (Withdrawn: none of its citations could be verified.)").strip()})
        return Grounded(kept, good, first_checks, bad, retried, abstained=True)
    if answer.verdict == "not_covered":
        kept = kept.model_copy(update={"risk_level": "N/A"})
    return Grounded(kept, good, first_checks, bad, retried)


VERDICT_LABEL = {"complies": "COMPLIES", "violates": "VIOLATES",
                 "requires_action": "REQUIRES ACTION", "not_covered": "NOT COVERED"}


def render(g: Grounded) -> str:
    """The six labelled fields of v1 (plus Verdict), from the structured answer."""
    a = g.answer
    body = a.answer.strip() or NOT_COVERED_TEXT
    cites = "\n".join(f'- {k.citation.policy_id}, Section {k.citation.section} — "{k.citation.quote}"'
                      for k in g.checks) or "- None"
    return (f"Answer: {body}\n\n"
            f"Citations:\n{cites}\n\n"
            f"Verdict: {VERDICT_LABEL[a.verdict]}{' (abstained: no verified evidence)' if g.abstained else ''}\n"
            f"Risk Level: {a.risk_level} — {a.risk_justification}\n"
            f"Severity Score: 0\n"
            f"Confidence Score: {a.confidence}\n"
            f"Reasoning: {a.reasoning}")
