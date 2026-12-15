"""Tests for sage.llm, the LiteLLM model layer. No network: LiteLLM calls are mocked."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from sage import llm


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for role in llm.DEFAULT_MODELS:
        monkeypatch.delenv(f"SAGE_MODEL_{role.upper()}", raising=False)
    monkeypatch.delenv("SAGE_TEMPERATURE", raising=False)


def test_defaults_match_v1_models():
    assert llm.model_for("agent") == "openai/gpt-4o"
    assert llm.model_for("direct") == "openai/gpt-4o"
    assert llm.model_for("embedding") == "openai/text-embedding-3-small"
    assert llm.temperature() == 0.3


def test_env_overrides_model(monkeypatch):
    monkeypatch.setenv("SAGE_MODEL_AGENT", "anthropic/some-model")
    assert llm.model_for("agent") == "anthropic/some-model"
    assert llm.chat_model("agent", "sk-test").model == "anthropic/some-model"


def test_user_key_only_sent_to_openai_models():
    assert llm._key_for("openai/gpt-4o", "sk-test") == "sk-test"
    assert llm._key_for("anthropic/some-model", "sk-test") is None
    assert llm._key_for("openai/gpt-4o", "") is None


def test_embedding_function_matches_v1_space_and_hides_key():
    ef = llm.LiteLLMEmbeddingFunction(api_key="sk-secret")
    assert ef.default_space() == "cosine"
    assert ef.get_config() == {"model": "openai/text-embedding-3-small"}
    assert "sk-secret" not in repr(ef.get_config())


def test_embedding_function_orders_by_index(monkeypatch):
    fake = SimpleNamespace(data=[{"index": 1, "embedding": [0.0, 1.0]},
                                 {"index": 0, "embedding": [1.0, 0.0]}])
    monkeypatch.setattr(llm.litellm, "embedding", lambda **kw: fake)
    out = llm.LiteLLMEmbeddingFunction(api_key="sk-test")(["a", "b"])
    assert [list(v) for v in out] == [[1.0, 0.0], [0.0, 1.0]]


def test_complete_returns_text_usage_and_cost(monkeypatch):
    seen = {}

    def fake_completion(**kw):
        seen.update(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Risk Level: Low"))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )

    monkeypatch.setattr(llm.litellm, "completion", fake_completion)
    monkeypatch.setattr(llm.litellm, "completion_cost", lambda **kw: 0.00045)
    out = llm.complete("direct", [{"role": "user", "content": "hi"}], api_key="sk-test")
    assert out.text == "Risk Level: Low"
    assert (out.input_tokens, out.output_tokens, out.total_tokens) == (100, 20, 120)
    assert out.cost_usd == 0.00045
    assert seen["model"] == "openai/gpt-4o" and seen["api_key"] == "sk-test"
    assert seen["temperature"] == 0.3


def test_complete_survives_unpriced_model(monkeypatch):
    monkeypatch.setattr(llm.litellm, "completion", lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="x"))], usage=None))

    def no_price(**kw):
        raise ValueError("model not mapped")

    monkeypatch.setattr(llm.litellm, "completion_cost", no_price)
    out = llm.complete("direct", [], api_key=None)
    assert out.cost_usd is None and out.total_tokens == 0


# ── B8: prompt caching ────────────────────────────────────────────────────────

def test_cached_input_tokens_are_priced_at_the_cache_rate():
    full = llm.cost_usd("openai/gpt-4o", 4000, 300)
    cached = llm.cost_usd("openai/gpt-4o", 4000, 300, cached_tokens=3584)
    assert cached < full and round(full - cached, 6) == round(3584 * 1.25e-6, 6)   # gpt-4o: half price


def test_cached_tokens_read_from_openai_and_anthropic_usage():
    assert llm.cached_of(SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=3584))) == 3584
    assert llm.cached_of(SimpleNamespace(prompt_tokens_details=None, cache_read_input_tokens=2048)) == 2048
    assert llm.cached_of(SimpleNamespace()) == 0 and llm.cached_of(None) == 0


def test_only_anthropic_system_prompts_are_marked_for_caching():
    msgs = [{"role": "system", "content": "static rules"}, {"role": "user", "content": "q"}]
    assert llm.cache_marked("openai/gpt-4o", msgs) is msgs                # OpenAI caches prefixes itself
    marked = llm.cache_marked("anthropic/some-model", msgs)
    assert marked[0]["content"][0] == {"type": "text", "text": "static rules", "cache_control": {"type": "ephemeral"}}
    assert marked[1] is msgs[1] and msgs[0]["content"] == "static rules"  # the caller's list is not changed


def test_complete_reports_cached_tokens(monkeypatch):
    usage = SimpleNamespace(prompt_tokens=4000, completion_tokens=300,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=3584))
    resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=usage)
    monkeypatch.setattr(llm.litellm, "completion", lambda **kw: resp)
    monkeypatch.setattr(llm.litellm, "completion_cost", lambda completion_response: 0.0057)
    c = llm.complete("direct", [{"role": "user", "content": "q"}], "sk-test")
    assert c.cached_tokens == 3584 and c.input_tokens == 4000
