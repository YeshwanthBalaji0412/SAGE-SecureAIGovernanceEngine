"""
Single entry point for every model call in SAGE, routed through LiteLLM.

Switching provider or model is configuration, not code: each role reads its
model from an environment variable and defaults to the model v1 used, so
behaviour is unchanged until a model is changed deliberately.

    SAGE_MODEL_AGENT      LangGraph ReAct agent            (default openai/gpt-4o)
    SAGE_MODEL_DIRECT     direct, non-agent answer path    (default openai/gpt-4o)
    SAGE_MODEL_EMBEDDING  ChromaDB embeddings              (default openai/text-embedding-3-small)
    SAGE_TEMPERATURE      sampling temperature for chat    (default 0.3)

Model names use LiteLLM's "<provider>/<model>" form, e.g. "anthropic/<model>".
The api_key argument is the key the user entered (or OPENAI_API_KEY). It is
passed only to OpenAI models; other providers read their own key from the
environment (ANTHROPIC_API_KEY, ...) as LiteLLM does by default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import litellm
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from langchain_litellm import ChatLiteLLM

litellm.telemetry = False
litellm.suppress_debug_info = True

DEFAULT_MODELS: Dict[str, str] = {
    "agent":     "openai/gpt-4o",
    "direct":    "openai/gpt-4o",
    "embedding": "openai/text-embedding-3-small",
}


def model_for(role: str) -> str:
    """Configured LiteLLM model name for a role ("agent", "direct", "embedding")."""
    return os.environ.get(f"SAGE_MODEL_{role.upper()}", DEFAULT_MODELS[role])


def temperature() -> float:
    return float(os.environ.get("SAGE_TEMPERATURE", "0.3"))


def _key_for(model: str, api_key: Optional[str]) -> Optional[str]:
    """Pass the user-supplied key only to OpenAI models."""
    return api_key if api_key and model.startswith("openai/") else None


def chat_model(role: str, api_key: Optional[str] = None) -> ChatLiteLLM:
    """LangChain chat model (tool calling supported) for the given role."""
    model = model_for(role)
    return ChatLiteLLM(model=model, temperature=temperature(), api_key=_key_for(model, api_key))


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: Optional[float]
    model: str

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def complete(role: str, messages: List[Dict[str, Any]], api_key: Optional[str] = None,
             max_tokens: int = 2000) -> Completion:
    """One chat completion with real token usage and LiteLLM's cost estimate."""
    model = model_for(role)
    resp = litellm.completion(model=model, messages=messages, temperature=temperature(),
                              max_tokens=max_tokens, api_key=_key_for(model, api_key))
    usage = getattr(resp, "usage", None)
    try:
        cost = litellm.completion_cost(completion_response=resp)
    except Exception:
        cost = None  # model not in LiteLLM's price map
    return Completion(
        text=resp.choices[0].message.content or "",
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cost_usd=cost,
        model=model,
    )


@register_embedding_function
class LiteLLMEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB embedding function backed by litellm.embedding."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        self.model = model or model_for("embedding")
        self._api_key = _key_for(self.model, api_key)

    def __call__(self, input: Documents) -> Embeddings:
        resp = litellm.embedding(model=self.model, input=list(input), api_key=self._api_key)
        return [item["embedding"] for item in sorted(resp.data, key=lambda d: d["index"])]

    @staticmethod
    def name() -> str:
        return "sage_litellm"

    def default_space(self):
        return "cosine"  # same as chromadb's OpenAIEmbeddingFunction, which v1 used

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]

    def get_config(self) -> Dict[str, Any]:
        return {"model": self.model}  # never serialise the key

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "LiteLLMEmbeddingFunction":
        return LiteLLMEmbeddingFunction(model=config.get("model"))
