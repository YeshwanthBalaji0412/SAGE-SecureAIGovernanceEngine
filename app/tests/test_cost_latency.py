"""B8: search reuse within a question, stage timings, cached-token cost on the agent path. No network."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from langchain_core.messages import AIMessage

from sage.core import SAGEConversationSession
from test_grounding import GOOD, ScriptedChat, _call, _pipeline, answer, corpus  # noqa: F401

Q = "Can I work from Germany for 6 weeks?"


def _count_searches(p, monkeypatch):
    calls = []
    real = p._rag_search_impl

    def counted(query, k=7, rerank=True):
        calls.append(query)
        return real(query, k, rerank)
    monkeypatch.setattr(p, "_rag_search_impl", counted)
    return calls


def test_the_agents_search_for_the_question_reuses_the_gate_search(corpus, monkeypatch):
    p = _pipeline(corpus)
    searches = _count_searches(p, monkeypatch)
    p.llm = ScriptedChat(script=[_call("search_policy", {"query": Q}, 1),
                                 _call("submit_answer", answer([GOOD]).model_dump(), 2)])
    r = p.query(Q, SAGEConversationSession())
    assert searches == [Q]                                         # the gate ran it; the agent reused it
    t = r["timings_ms"]
    assert t["searches"] == 1 and t["searches_reused"] == 1
    assert set(t) == {"guards", "retrieval", "answer", "total", "searches", "searches_reused"}
    assert abs(t["guards"] + t["retrieval"] + t["answer"] - t["total"]) < 1.0


def test_a_different_query_is_searched(corpus, monkeypatch):
    p = _pipeline(corpus)
    searches = _count_searches(p, monkeypatch)
    p.llm = ScriptedChat(script=[_call("search_policy", {"query": "international remote work approval"}, 1),
                                 _call("submit_answer", answer([GOOD]).model_dump(), 2)])
    r = p.query(Q, SAGEConversationSession())
    assert searches == [Q, "international remote work approval"] and r["timings_ms"]["searches_reused"] == 0


def test_searches_are_not_shared_between_questions(corpus, monkeypatch):
    p = _pipeline(corpus)
    searches = _count_searches(p, monkeypatch)
    for i in (1, 3):
        p.llm = ScriptedChat(script=[_call("submit_answer", answer([GOOD]).model_dump(), i)])
        p.query(Q, SAGEConversationSession())
    assert searches == [Q, Q]


def test_cached_prompt_tokens_lower_the_agent_cost(corpus):
    def run(cache_read):
        p = _pipeline(corpus)
        usage = {"input_tokens": 4000, "output_tokens": 300, "total_tokens": 4300,
                 "input_token_details": {"cache_read": cache_read}}
        p.llm = ScriptedChat(script=[AIMessage(content="", usage_metadata=usage, tool_calls=[
            {"name": "submit_answer", "args": answer([GOOD]).model_dump(), "id": "call_1"}])])
        return p.query(Q, SAGEConversationSession())
    plain, cached = run(0), run(3584)
    assert "cached_tokens" not in plain["usage"] and cached["usage"]["cached_tokens"] == 3584
    assert round(plain["cost_usd"] - cached["cost_usd"], 6) == round(3584 * 1.25e-6, 6)
