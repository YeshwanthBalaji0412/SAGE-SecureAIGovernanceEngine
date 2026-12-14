"""Headless render of the Streamlit UI (streamlit.testing). Fake pipeline: no network."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from streamlit.testing.v1 import AppTest

from sage.core import SAGEConversationSession

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


class FakePipeline:
    company_name = "TechNova Inc."

    def __init__(self, risk):
        self.risk = risk

    def query(self, user_query, session, use_agent=True):
        session.add_turn(user_query, "x")
        return {"blocked": False, "response": f"Answer: ok.\nRisk Level: {self.risk}", "answer": "ok.",
                "risk_level": self.risk, "citations": [], "confidence": {"score": 80},
                "severity": {"score": 40, "band": self.risk}, "conflicts": [],
                "latency": 1.0, "tokens": 10, "audit_id": "AUD-00001"}


def loaded_app(risk):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["pipeline"] = FakePipeline(risk)
    at.session_state["session"] = SAGEConversationSession()
    at.session_state["corpus_loaded"] = True
    at.session_state["company_name"] = "TechNova Inc."
    return at.run()


def test_welcome_screen_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception


def test_disclaimer_and_escalation_on_medium_risk():
    at = loaded_app("Medium")
    assert any("not legal advice" in c.value for c in at.caption)
    at.chat_input[0].set_value("Can I work from Germany for 6 weeks?").run()
    assert not at.exception
    assert any("Before you act" in w.value for w in at.warning)


def test_no_escalation_on_low_risk():
    at = loaded_app("Low")
    at.chat_input[0].set_value("Is MFA required for remote access?").run()
    assert not at.exception
    assert not any("Before you act" in w.value for w in at.warning)
