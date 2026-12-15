"""B4: structured answers, verbatim-quote verification, retry, abstention. No network."""
import json
import os
import sys
from typing import Any, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "evals"))

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from sage import core, grounding
from sage import llm as llm_layer
from sage.core import SAGEConversationSession, SAGEPipeline
from sage.grounding import Citation, ComplianceAnswer
from sage.rag import chunk_documents, demo_files

GOOD = Citation(policy_id="POL-RW-2025", section="4.2",
                quote="Exceeding 30 consecutive days requires ADDITIONAL approval from HR AND Legal")
PARAPHRASE = Citation(policy_id="POL-RW-2025", section="4.2",
                      quote="Stays over a month need sign-off from HR and Legal")


@pytest.fixture(scope="module")
def corpus():
    chunks, lookup, _ = chunk_documents(demo_files("technova"), chunking="section-merged")
    return chunks, lookup


def answer(citations, verdict="requires_action", risk="Medium", **kw) -> ComplianceAnswer:
    base = dict(answer="Six weeks abroad needs manager, HR and Legal approval.", verdict=verdict,
                risk_level=risk, risk_justification="Approvals are required.", citations=citations,
                reasoning="§4.2 requires extra approval beyond 30 days.", confidence=80)
    return ComplianceAnswer(**{**base, **kw})


# ── verification ──────────────────────────────────────────────────────────────

def test_verbatim_quote_is_verified_despite_case_quotes_and_whitespace(corpus):
    chunks, _ = corpus
    c = Citation(policy_id="pol-rw-2025", section="4.2",
                 quote="“exceeding 30 consecutive   days requires additional approval from HR and Legal”")
    [k] = grounding.verify([c], chunks, ["POL-RW-2025 §4"])
    assert k.verified and k.reason == "verified" and k.retrieved and k.source == "POL-RW-2025.txt"
    assert "exceeding 30 consecutive days" in k.context


def test_quote_must_come_from_the_cited_clause(corpus):
    chunks, _ = corpus
    wrong_clause = Citation(policy_id="POL-RW-2025", section="4.1", quote=GOOD.quote)
    [k] = grounding.verify([wrong_clause], chunks)
    assert not k.verified and k.reason == "quote_in_other_section"


@pytest.mark.parametrize("cit, reason", [
    (PARAPHRASE, "quote_not_found"),
    (Citation(policy_id="POL-RW-2025", section="19.4", quote=GOOD.quote), "section_not_found"),
    (Citation(policy_id="POL-XX-2025", section="4.2", quote=GOOD.quote), "section_not_found"),
    (Citation(policy_id="POL-RW-2025", section="4.2", quote="requires approval"), "quote_too_short"),
])
def test_unverifiable_citations_say_why(corpus, cit, reason):
    [k] = grounding.verify([cit], corpus[0])
    assert not k.verified and k.reason == reason


def test_elided_quote_verifies_when_fragments_appear_in_order(corpus):
    chunks, _ = corpus
    ok = Citation(policy_id="POL-RW-2025", section="4.2",
                  quote="Exceeding 30 consecutive days ... from HR AND Legal")
    swapped = Citation(policy_id="POL-RW-2025", section="4.2",
                       quote="from HR AND Legal ... Exceeding 30 consecutive days")
    assert [k.verified for k in grounding.verify([ok, swapped], chunks)] == [True, False]


def test_section_text_isolates_a_clause():
    chunk = {"section": "4", "text": "Section 4: X\n4.1 First rule here.\n4.2 Second rule\n  continues here.\n4.3 Third."}
    assert grounding.section_text(chunk, "4.2").strip() == "4.2 Second rule\n  continues here."
    assert grounding.section_text(chunk, "4") == chunk["text"]
    assert grounding.section_text(chunk, "4.9") == chunk["text"]   # unknown clause: whole section


# ── finalise / render ─────────────────────────────────────────────────────────

def test_unverified_citations_are_removed_and_reported(corpus):
    checks = grounding.verify([GOOD, PARAPHRASE], corpus[0])
    g = grounding.finalise(answer([GOOD, PARAPHRASE]), checks, checks, False, "HR")
    assert not g.abstained and g.answer.citations == [GOOD]
    assert [k.reason for k in g.rejected] == ["quote_not_found"]
    d = g.to_dict()
    assert d["first_attempt"] == {"citations": 2, "verified": 1} and len(d["rejected_citations"]) == 1


def test_abstains_when_no_citation_survives(corpus):
    checks = grounding.verify([PARAPHRASE], corpus[0])
    g = grounding.finalise(answer([PARAPHRASE], verdict="complies", risk="Low"), checks, checks, True, "HR")
    assert g.abstained and g.answer.verdict == "requires_action" and g.answer.risk_level == "N/A"
    assert "confirm with HR" in g.answer.answer and g.answer.citations == []


def test_not_covered_needs_no_citation():
    g = grounding.finalise(answer([], verdict="not_covered", risk="Low",
                                  answer="The uploaded policy documents do not address this specific topic."),
                           [], [], False, "HR")
    assert not g.abstained and g.answer.risk_level == "N/A"


def test_rendered_answer_parses_like_v1_text(corpus):
    import run_eval
    checks = grounding.verify([GOOD], corpus[0])
    text = grounding.render(grounding.finalise(answer([GOOD]), checks, checks, False, "HR"))
    assert core.extract_risk_level(text) == "Medium" == run_eval.eval_risk_level(text)
    assert core.extract_field(text, "Answer").startswith("Six weeks abroad")
    assert core.extract_citations_list(text) == [f'POL-RW-2025, Section 4.2 — "{GOOD.quote}"']
    assert run_eval.cited_sections(text) == {("POL-RW-2025", "4.2")}
    assert "Verdict: REQUIRES ACTION" in text and core.extract_field(text, "Reasoning")


def test_answer_format_flag(monkeypatch):
    assert grounding.enabled()
    monkeypatch.setenv("SAGE_ANSWER_FORMAT", "text")
    assert not grounding.enabled()
    monkeypatch.setenv("SAGE_ANSWER_FORMAT", "json")
    with pytest.raises(ValueError):
        grounding.enabled()


# ── direct path ───────────────────────────────────────────────────────────────

def _pipeline(corpus):
    chunks, lookup = corpus
    return SAGEPipeline(api_key="", system_prompt="sys", section_lookup=lookup, collection=None,
                        chunks=chunks, company_name="TechNova Inc.")


def _scripted_complete(monkeypatch, replies: List[ComplianceAnswer]):
    calls = []

    def fake(role, messages, api_key=None, max_tokens=0, temperature_=None, response_format=None):
        assert response_format is ComplianceAnswer
        calls.append(messages)
        return llm_layer.Completion(text=replies[len(calls) - 1].model_dump_json(), input_tokens=1000,
                                    output_tokens=100, cost_usd=0.004, model="openai/gpt-4o")
    monkeypatch.setattr(llm_layer, "complete", fake)
    return calls


def test_direct_path_retries_once_with_the_failed_quotes(corpus, monkeypatch):
    calls = _scripted_complete(monkeypatch, [answer([PARAPHRASE]), answer([GOOD])])
    r = _pipeline(corpus).query("Can I work from Germany for 6 weeks?", SAGEConversationSession(), use_agent=False)
    assert len(calls) == 2 and "could not be verified" in calls[1][-1]["content"]
    assert PARAPHRASE.quote in calls[1][-1]["content"]
    assert r["answer_format"] == "structured" and r["verdict"] == "requires_action" and r["risk_level"] == "Medium"
    g = r["grounding"]
    assert g["retried"] and g["first_attempt"] == {"citations": 1, "verified": 0}
    assert [c["verified"] for c in g["citations"]] == [True] and not r["abstained"]
    assert r["usage"] == {"input_tokens": 2000, "output_tokens": 200} and r["cost_usd"] == 0.008
    assert r["citation_verification"]["method"] == "quote" and r["citation_verification"]["verified"] == 1
    assert r["citations"] == [f'POL-RW-2025, Section 4.2 — "{GOOD.quote}"']
    # the system prompt carries the structured-output instructions and the retrieved sections
    assert "OUTPUT FORMAT" in calls[0][0]["content"] and "RELEVANT POLICY SECTIONS" not in calls[0][0]["content"]
    assert calls[0][1]["content"].startswith("RELEVANT POLICY SECTIONS")      # B8: static prefix first


def test_direct_path_abstains_when_retry_also_fails(corpus, monkeypatch):
    _scripted_complete(monkeypatch, [answer([PARAPHRASE], verdict="complies", risk="Low")] * 2)
    r = _pipeline(corpus).query("Can I work from Germany for 6 weeks?", SAGEConversationSession(), use_agent=False)
    assert r["abstained"] and r["refused_reason"] == "no_evidence" and r["risk_level"] == "N/A"
    assert "Risk Level: N/A" in r["response"] and "abstained" in r["response"]
    assert len(r["grounding"]["rejected_citations"]) == 1


def test_direct_path_no_retry_when_quotes_verify(corpus, monkeypatch):
    calls = _scripted_complete(monkeypatch, [answer([GOOD])])
    r = _pipeline(corpus).query("Can I work from Germany for 6 weeks?", SAGEConversationSession(), use_agent=False)
    assert len(calls) == 1 and not r["grounding"]["retried"]


def test_text_mode_keeps_v1_free_text(corpus, monkeypatch):
    monkeypatch.setenv("SAGE_ANSWER_FORMAT", "text")
    monkeypatch.setattr(llm_layer, "complete", lambda *a, **k: llm_layer.Completion(
        text="Answer: Needs approval.\nRisk Level: Medium\nCitations: POL-RW-2025, Section 4.2",
        input_tokens=10, output_tokens=5, cost_usd=0.0, model="openai/gpt-4o"))
    r = _pipeline(corpus).query("Can I work from Germany?", SAGEConversationSession(), use_agent=False)
    assert r["answer_format"] == "text" and r["grounding"] is None and r["risk_level"] == "Medium"


def test_malformed_structured_reply_is_an_error(corpus, monkeypatch):
    monkeypatch.setattr(llm_layer, "complete", lambda *a, **k: llm_layer.Completion(
        text="not json", input_tokens=10, output_tokens=5, cost_usd=0.0, model="openai/gpt-4o"))
    r = _pipeline(corpus).query("Can I work from Germany?", SAGEConversationSession(), use_agent=False)
    assert r["refused_reason"] == "error" and r["response"].startswith("[API error")


# ── agent path ────────────────────────────────────────────────────────────────

class ScriptedChat(BaseChatModel):
    """Returns the scripted messages in order; records the tool_choice of each call."""
    script: List[Any] = Field(default_factory=list)
    choices: List[Any] = Field(default_factory=list)
    seen: List[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, tool_choice=None, **kw):
        return self.bind(tool_choice=tool_choice)

    def _generate(self, messages, stop=None, run_manager=None, tool_choice=None, **kw):
        self.choices.append(tool_choice)
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


USAGE = {"input_tokens": 500, "output_tokens": 50, "total_tokens": 550}


def _call(name, args, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}], usage_metadata=USAGE)


def test_agent_submits_answer_and_retries_bad_quotes(corpus):
    p = _pipeline(corpus)
    p.llm = ScriptedChat(script=[
        _call("search_policy", {"query": "work abroad 6 weeks"}, 1),
        _call("submit_answer", answer([PARAPHRASE]).model_dump(), 2),
        _call("submit_answer", answer([GOOD]).model_dump(), 3),
    ])
    r = p.query("Can I work from Germany for 6 weeks?", SAGEConversationSession())
    g = r["grounding"]
    assert g["retried"] and g["first_attempt"]["verified"] == 0 and g["citations"][0]["verified"]
    assert g["citations"][0]["retrieved"]                       # §4 came back from search_policy
    retry_msgs = p.llm.seen[2]
    fb = [m for m in retry_msgs if isinstance(m, ToolMessage) and m.tool_call_id == "call_2"]
    assert fb and "could not be verified" in fb[0].content
    assert r["usage"] == {"input_tokens": 1500, "output_tokens": 150} and r["cost_usd"] > 0
    assert r["risk_level"] == "Medium" and not r["abstained"]


def test_agent_answering_in_text_is_forced_to_submit(corpus):
    p = _pipeline(corpus)
    p.llm = ScriptedChat(script=[
        AIMessage(content="Answer: probably fine", usage_metadata=USAGE),
        _call("submit_answer", answer([GOOD]).model_dump(), 9),
    ])
    r = p.query("Can I work from Germany for 6 weeks?", SAGEConversationSession())
    assert p.llm.choices[-1] == "submit_answer" and not r["grounding"]["retried"]
    assert r["verdict"] == "requires_action" and r["usage"]["input_tokens"] == 1000


def test_agent_invalid_arguments_get_one_retry(corpus):
    p = _pipeline(corpus)
    bad = answer([GOOD]).model_dump()
    bad["confidence"] = 400
    p.llm = ScriptedChat(script=[_call("submit_answer", bad, 1),
                                 _call("submit_answer", answer([GOOD]).model_dump(), 2)])
    r = p.query("Can I work from Germany for 6 weeks?", SAGEConversationSession())
    assert r["grounding"]["retried"] and r["refused_reason"] is None
    assert "invalid" in [m for m in p.llm.seen[1] if isinstance(m, ToolMessage)][-1].content


def test_agent_prompt_follows_the_answer_format(corpus, monkeypatch):
    p = _pipeline(corpus)
    assert "submit_answer" in p._agent_prompt(True) and "Answer: [150" in p._agent_prompt(False)
    assert "{final_answer}" not in p._agent_prompt(True) and "TechNova Inc." in p._agent_prompt(True)
    tools = {t.name: t for t in p._build_tools()}
    assert "submit_answer" in tools["assess_risk"].invoke({"findings": "requires approval"})
    monkeypatch.setenv("SAGE_ANSWER_FORMAT", "text")
    assert "6 fields" in tools["assess_risk"].invoke({"findings": "requires approval"})


# ── API, UI, escalation ───────────────────────────────────────────────────────

def _grounded_result(corpus, abstain=False):
    checks = grounding.verify([PARAPHRASE] if abstain else [GOOD, PARAPHRASE], corpus[0], ["POL-RW-2025 §4"])
    g = grounding.finalise(answer([PARAPHRASE] if abstain else [GOOD, PARAPHRASE]), checks, checks, True, "HR")
    text = grounding.render(g)
    return {"blocked": False, "response": text, "answer": g.answer.answer, "risk_level": g.answer.risk_level,
            "verdict": g.answer.verdict, "abstained": g.abstained, "grounding": g.to_dict(),
            "citations": core.extract_citations_list(text), "confidence": {"score": 80},
            "severity": {"score": 40, "band": "Medium"}, "conflicts": [], "latency": 1.0, "tokens": 10,
            "audit_id": "AUD-00001", "reasoning": g.answer.reasoning}


def test_escalation_on_abstention_and_not_covered():
    from sage.escalation import escalation
    assert escalation({"risk_level": "N/A", "abstained": True})["recommended"]
    assert escalation({"risk_level": "N/A", "verdict": "not_covered"})["recommended"]
    assert not escalation({"risk_level": "Low", "verdict": "complies"})["recommended"]


def test_api_returns_checked_and_removed_citations(corpus):
    from fastapi.testclient import TestClient
    import api
    result = _grounded_result(corpus)

    class P:
        company_name, collection = "TechNova Inc.", object()

        def query(self, q, session, use_agent=True, **kw):
            return result
    with TestClient(api.create_app(lambda: P())) as c:
        body = c.post("/v1/query", json={"question": "Can I work abroad 6 weeks?"}).json()
    assert body["verdict"] == "requires_action" and body["abstained"] is False
    [ok] = body["checked_citations"]
    assert ok["verified"] and ok["quote"] == GOOD.quote and ok["source"] == "POL-RW-2025.txt" and ok["retrieved"]
    assert [r["reason"] for r in body["removed_citations"]] == ["quote_not_found"]


def test_ui_shows_verified_quotes_and_withheld_answers(corpus):
    from streamlit.testing.v1 import AppTest
    app = os.path.join(os.path.dirname(__file__), "..", "app.py")
    for abstain in (False, True):
        result = _grounded_result(corpus, abstain)

        class P:
            company_name = "TechNova Inc."

            def query(self, user_query, session, use_agent=True, **kw):
                session.add_turn(user_query, "x")
                return result
        at = AppTest.from_file(app, default_timeout=60)
        at.session_state["pipeline"] = P()
        at.session_state["session"] = SAGEConversationSession()
        at.session_state["corpus_loaded"] = True
        at.session_state["company_name"] = "TechNova Inc."
        at = at.run()
        at.chat_input[0].set_value("Can I work from Germany for 6 weeks?").run()
        assert not at.exception
        md = " ".join(m.value for m in at.markdown)
        assert "could not be verified" in md                      # the removed citation is reported
        if abstain:
            assert any("Answer withheld" in i.value for i in at.info)
            assert any("Before you act" in w.value for w in at.warning)
        else:
            assert "✅" in md and "POL-RW-2025.txt" in md and "REQUIRES ACTION" in md


def test_model_that_never_submits_gives_a_clear_error(corpus):
    p = _pipeline(corpus)
    p.llm = ScriptedChat(script=[AIMessage(content="Answer: fine", usage_metadata=USAGE),
                                 AIMessage(content="still text", usage_metadata=USAGE)])
    r = p.query("Can I work from Germany for 6 weeks?", SAGEConversationSession())
    assert r["refused_reason"] == "error" and "did not call submit_answer" in r["response"]


def test_bad_answer_format_fails_at_startup(corpus, monkeypatch):
    monkeypatch.setenv("SAGE_ANSWER_FORMAT", "yaml")
    with pytest.raises(ValueError):
        _pipeline(corpus)


@pytest.mark.parametrize("pid, sec", [("POL-RW-2025", "§4.2"), ("POL-RW-2025", "Section 4.2"),
                                      ("POL-RW-2025 (Remote Work Policy)", "4.2."), ("pol-rw-2025", "Sec. 4.2")])
def test_citation_forms_are_normalised(corpus, pid, sec):
    quote = "Exceeding 30 consecutive days requires\n    ADDITIONAL approval from HR AND Legal"
    [k] = grounding.verify([Citation(policy_id=pid, section=sec, quote=quote)], corpus[0])
    assert k.verified and k.citation.policy_id == "POL-RW-2025" and k.citation.section == "4.2"
    assert "\n" not in k.citation.quote


def test_policy_id_must_match_as_a_whole_token(corpus):
    [k] = grounding.verify([Citation(policy_id="POL-RW-20255", section="4.2", quote=GOOD.quote)], corpus[0])
    assert not k.verified and k.reason == "section_not_found"
