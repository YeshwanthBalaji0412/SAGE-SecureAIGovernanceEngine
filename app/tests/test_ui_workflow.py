"""B7 in the Streamlit UI: streamed workflow answers and the reviewer queue. Scripted model: no network."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

from sage import router, workflow
from sage.core import SAGEConversationSession
from test_grounding import GOOD, _pipeline, answer, corpus  # noqa: F401
from test_workflow import _scripted

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")
TOKEN = "r" * 24


@pytest.fixture
def env(monkeypatch, tmp_path):
    db = tmp_path / "state.db"
    monkeypatch.setenv("SAGE_WORKFLOW", "graph")
    monkeypatch.setenv("SAGE_STATE_DB", str(db))
    monkeypatch.delenv("SAGE_DATABASE_URL", raising=False)
    monkeypatch.setattr(router, "decide", lambda q, ctx="": router.Route(router.FAST, ["test"]))
    return db


def _asker(corpus, db):
    pipeline = _pipeline(corpus)
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["pipeline"] = pipeline
    at.session_state["workflow"] = workflow.Workflow(pipeline, checkpointer=InMemorySaver(), state_db=f"sqlite:///{db}")
    at.session_state["session"] = SAGEConversationSession()
    at.session_state["corpus_loaded"] = True
    at.session_state["company_name"] = "TechNova Inc."
    return at.run()


def _texts(at):
    return " ".join(m.value for m in at.markdown) + " ".join(i.value for i in at.info)


def test_ui_answers_through_the_workflow(corpus, env, monkeypatch):
    calls = _scripted(monkeypatch, [answer([GOOD])])
    at = _asker(corpus, env)
    at.chat_input[0].set_value("Can I work from Germany for 6 weeks?").run()
    assert not at.exception and len(calls) == 1
    assert "Six weeks abroad needs manager, HR and Legal approval." in _texts(at)
    assert "Fast path" in _texts(at)
    assert at.session_state["session"].turn_count == 1
    assert at.session_state["chat_history"][-1]["result"]["workflow"] == "graph"


def test_ui_reports_a_workflow_failure_without_details(corpus, env, monkeypatch):
    from sage import llm as llm_layer

    def boom(*a, **k):
        raise RuntimeError("secret upstream detail")
    monkeypatch.setattr(llm_layer, "complete", boom)
    at = _asker(corpus, env)
    at.chat_input[0].set_value("Can I work from Germany for 6 weeks?").run()
    assert not at.exception
    shown = " ".join(e.value for e in at.error) + _texts(at)
    assert "secret upstream detail" not in shown


def test_reviewer_panel_needs_review_mode_and_a_valid_token(corpus, env, monkeypatch):
    monkeypatch.setenv("SAGE_REVIEWER_TOKENS", f"dana:{TOKEN}")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not [t for t in at.text_input if t.label == "reviewer_token"]        # review mode off
    monkeypatch.setenv("SAGE_REVIEW_MODE", "1")
    at = AppTest.from_file(APP, default_timeout=60).run()
    box = [t for t in at.text_input if t.label == "reviewer_token"][0]
    box.set_value("not-the-token-at-all").run()
    assert any("not valid" in e.value for e in at.error) and not at.session_state["reviewer"]
    [t for t in at.text_input if t.label == "reviewer_token"][0].set_value(TOKEN).run()
    assert at.session_state["reviewer"] == "dana"
    assert any("Waiting for review (0)" in m.value for m in at.markdown)


def test_violates_answer_waits_until_a_reviewer_releases_it(corpus, env, monkeypatch):
    monkeypatch.setenv("SAGE_REVIEW_MODE", "1")
    monkeypatch.setenv("SAGE_REVIEWER_TOKENS", f"dana:{TOKEN}")
    _scripted(monkeypatch, [answer([GOOD], verdict="violates", risk="High",
                                   answer="Not allowed without HR and Legal approval.")])
    asker = _asker(corpus, env)
    asker.chat_input[0].set_value("Can I work from Germany for 6 weeks?").run()
    assert not asker.exception
    assert any("needs a reviewer's approval" in i.value for i in asker.info)
    assert "Not allowed without" not in " ".join(m.value for m in asker.markdown)    # held back

    reviewer = AppTest.from_file(APP, default_timeout=60)                           # another browser session
    reviewer.session_state["reviewer"] = "dana"
    reviewer.run()
    assert any("Waiting for review (1)" in m.value for m in reviewer.markdown)
    reviewer.radio[0].set_value("override")
    reviewer.selectbox[1].set_value("Medium")
    reviewer.text_area[0].set_value("Exception on file.")
    [b for b in reviewer.button if b.label == "Submit decision"][0].click().run()
    assert not reviewer.exception
    assert any("released" in s.value for s in reviewer.success)

    asker.run()                                                                     # the asker's next rerun
    texts = " ".join(m.value for m in [*asker.markdown, *asker.caption])
    assert "Not allowed without HR and Legal approval." in texts
    assert "Reviewed by dana: changed the verdict. Exception on file." in texts
    entry = asker.session_state["chat_history"][-1]
    assert entry["result"]["risk_level"] == "Medium" and "type" not in entry
