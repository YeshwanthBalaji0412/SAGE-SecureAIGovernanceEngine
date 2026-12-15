"""
B7 risk scorer: checks a structured answer's verdict and risk level, and flags answers whose
own text contradicts their verdict. It changes nothing; in reviewer mode a flag sends the
answer to a person (sage/workflow.py).

Measured on the three B6 gpt-4o runs (docs/results.md, B7):
  - risk level vs verdict, under the eval set's rule (complies → Low, requires action → Medium,
    violates → High, not covered → N/A; High with requires action allowed where data may already
    be exposed): 0 inconsistent of 306 answers. The structured output already keeps them in step.
  - "complies" with prohibition or obligation wording in the answer: 30 of 147 answered v1.2
    verdicts flagged, 15 of them wrong, and those 15 are every wrong "complies". Changing the
    flagged verdicts automatically lowered verdict accuracy (77.8% → 76.5%), so a person decides.
The wording lists were written after reading B6's errors, so the 15/15 is an in-sample number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

RISK_FOR_VERDICT = {"complies": "Low", "requires_action": "Medium", "violates": "High", "not_covered": "N/A"}
ALLOWED_RISK = {"complies": {"Low"}, "requires_action": {"Medium", "High"}, "violates": {"High"},
                "not_covered": {"N/A"}}

PROHIBITION = re.compile(r"\b(not (allowed|permitted|in compliance)|prohibited|must not|may not|cannot|can't|"
                         r"violat\w*|does not comply|exceeds?)\b", re.I)
OBLIGATION = re.compile(r"\b(you (need|must|have) to|you (will )?need|required to|requires?|"
                        r"must (obtain|get|be|complete|consult|notify|report)|approval (is )?required)\b", re.I)


@dataclass
class RiskCheck:
    verdict: str
    risk_level: str
    flags: List[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "risk_level": self.risk_level, "flags": list(self.flags)}


def check(verdict: str, risk_level: str, answer_text: str) -> RiskCheck:
    flags = []
    if risk_level not in ALLOWED_RISK.get(verdict, {risk_level}):
        flags.append(f"risk {risk_level} does not fit verdict {verdict} "
                     f"(expected {RISK_FOR_VERDICT.get(verdict)})")
    if verdict == "complies":
        m = PROHIBITION.search(answer_text) or OBLIGATION.search(answer_text)
        if m:
            flags.append(f"verdict 'complies' but the answer says \"{m.group(0)}\"")
    return RiskCheck(verdict, risk_level, flags)
