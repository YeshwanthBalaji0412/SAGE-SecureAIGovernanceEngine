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

    def query(self, user_query, session, use_agent=True, **kw):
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


class CountingPipeline(FakePipeline):
    def __init__(self, risk="Low"):
        super().__init__(risk)
        self.calls = 0

    def query(self, user_query, session, use_agent=True, **kw):
        self.calls += 1
        return super().query(user_query, session, use_agent, **kw)


def test_server_key_never_reaches_the_browser(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-secret-123")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert all("sk-server-secret-123" not in str(t.value) for t in at.text_input)
    assert at.session_state["api_key"] == ""
    at.selectbox[0].select("technova").run()
    load = [b for b in at.button if "Load Demo" in b.label][0]
    assert not load.disabled                     # usable on the server key, without showing it


def test_invite_code_gates_loading_and_questions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server")
    monkeypatch.setenv("SAGE_INVITE_CODES", "alpha")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[0].select("technova").run()
    assert [b for b in at.button if "Load Demo" in b.label][0].disabled
    invite = [t for t in at.text_input if t.label == "invite_code"][0]
    invite.set_value("wrong").run()
    assert any("isn't valid" in e.value for e in at.error)
    [t for t in at.text_input if t.label == "invite_code"][0].set_value("alpha").run()
    assert at.session_state["invite_ok"] is True
    assert not [b for b in at.button if "Load Demo" in b.label][0].disabled


def test_ui_rate_limit(monkeypatch):
    monkeypatch.setenv("SAGE_RATE_LIMIT", "1/minute")
    at = AppTest.from_file(APP, default_timeout=60)
    pipeline = CountingPipeline()
    at.session_state["pipeline"] = pipeline
    at.session_state["session"] = SAGEConversationSession()
    at.session_state["corpus_loaded"] = True
    at.session_state["company_name"] = "TechNova Inc."
    at.run()
    at.chat_input[0].set_value("Is MFA required for remote access?").run()
    at.chat_input[0].set_value("Who approves exceptions?").run()
    assert not at.exception
    assert pipeline.calls == 1
    assert any("question limit" in w.value for w in at.warning)


def test_spending_cap_reply_is_a_notice_without_escalation():
    at = AppTest.from_file(APP, default_timeout=60)

    class OverBudget(FakePipeline):
        def query(self, user_query, session, use_agent=True, **kw):
            return {"blocked": False, "budget_exceeded": True, "grounded": False,
                    "response": "SAGE has reached its spending limit for today.", "risk_level": "N/A"}

    at.session_state["pipeline"] = OverBudget("N/A")
    at.session_state["session"] = SAGEConversationSession()
    at.session_state["corpus_loaded"] = True
    at.session_state["company_name"] = "TechNova Inc."
    at.run()
    at.chat_input[0].set_value("Can I work from Germany?").run()
    assert any("spending limit" in w.value for w in at.warning)
    assert not any("Before you act" in w.value for w in at.warning)


def test_without_a_server_key_the_page_asks_for_the_visitors_own(monkeypatch):
    # bring-your-own-key deployment (no OPENAI_API_KEY on the server): say so, and nothing loads without one
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("your own OpenAI key" in c.value and "never stored" in c.value for c in at.caption)
    assert any("Enter your OpenAI API key" in m.value for m in at.markdown)


def test_with_a_server_key_no_byok_note(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-server-key")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not any("your own OpenAI key" in c.value for c in at.caption)
