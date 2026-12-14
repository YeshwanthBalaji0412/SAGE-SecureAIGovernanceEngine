"""
Disclaimer and "talk to a human" escalation, shared by the API and the Streamlit UI.

    SAGE_ESCALATION_CONTACT  who to confirm with before acting (default: your compliance team)
    SAGE_DISCLAIMER          text shown with every answer
"""
from __future__ import annotations

import os
from typing import Any, Dict

DEFAULT_DISCLAIMER = (
    "SAGE gives general guidance from the loaded policy documents. It is not legal advice. "
    "Confirm with the responsible person before you act."
)


def escalation_contact() -> str:
    return os.environ.get("SAGE_ESCALATION_CONTACT", "your compliance team")


def disclaimer() -> str:
    return os.environ.get("SAGE_DISCLAIMER", DEFAULT_DISCLAIMER)


def escalation(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Whether to send the user to a person before they act on this answer.
    Recommended for Medium (approval/action required), High (violation),
    unknown risk, and questions the documents don't cover. Not for blocked
    requests or Low / N/A answers.
    """
    contact = escalation_contact()

    def out(recommended: bool, reason: str) -> Dict[str, Any]:
        return {"recommended": recommended, "contact": contact, "reason": reason}

    if result.get("blocked"):
        return out(False, "Request was blocked.")
    if result.get("budget_exceeded") or result.get("rate_limited"):
        return out(False, "No answer was given.")
    if result.get("grounded") is False:
        return out(True, "The policy documents do not cover this question.")
    risk = result.get("risk_level", "Unknown")
    if risk in ("High", "Medium"):
        return out(True, f"{risk} risk: approval or action is required before you proceed.")
    if risk not in ("Low", "N/A"):
        return out(True, "SAGE could not determine a risk level for this answer.")
    return out(False, f"{risk} risk.")
