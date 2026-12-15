"""
Single entry point for every model call in SAGE, routed through LiteLLM.

Switching provider or model is configuration, not code: each role reads its
model from an environment variable and defaults to the model v1 used, so
behaviour is unchanged until a model is changed deliberately.

    SAGE_MODEL_AGENT      LangGraph ReAct agent            (default openai/gpt-4o)
    SAGE_MODEL_DIRECT     direct, non-agent answer path    (default openai/gpt-4o)
    SAGE_MODEL_EMBEDDING  ChromaDB embeddings              (default openai/text-embedding-3-small)
    SAGE_MODEL_REWRITE    query rewriting (retrieval)      (default openai/gpt-4o-mini)
    SAGE_MODEL_CONTEXT    contextual chunk summaries       (default openai/gpt-4o-mini)
    SAGE_TEMPERATURE      sampling temperature for chat    (default 0.3)
    SAGE_EMBED_CACHE      prebuilt embeddings file         (default app/index_cache/embeddings.npz)

Model names use LiteLLM's "<provider>/<model>" form, e.g. "anthropic/<model>".
The api_key argument is the key the user entered (or OPENAI_API_KEY). It is
passed only to OpenAI models; other providers read their own key from the
environment (ANTHROPIC_API_KEY, ...) as LiteLLM does by default.

Calls paid by the server's key count against the spending cap (sage/budget.py):
complete() and embeddings check it first and record the cost after; the agent
path is checked and recorded by SAGEPipeline.query from its token usage.

Embeddings of the built-in demo corpora are computed once at image build time
(build_index.py) and served from SAGE_EMBED_CACHE, so loading a demo needs no
model call. Uploaded documents and questions are always embedded live.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Any, Dict, Iterator, List, Optional

import litellm
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from langchain_litellm import ChatLiteLLM

from sage import budget

log = logging.getLogger("sage.llm")

litellm.telemetry = False
litellm.suppress_debug_info = True

DEFAULT_MODELS: Dict[str, str] = {
    "agent":     "openai/gpt-4o",
    "direct":    "openai/gpt-4o",
    "embedding": "openai/text-embedding-3-small",
    "rewrite":   "openai/gpt-4o-mini",
    "context":   "openai/gpt-4o-mini",
}

# Embedding requests: OpenAI accepts at most 2,048 inputs and 300k tokens per
# request, and 8,192 tokens per input. Texts are sent in batches under both
# limits, and a text longer than EMBED_MAX_CHARS is embedded from its start
# (the full text is still stored and shown). One oversized uploaded section
# used to fail the whole collection build and silently drop to keyword search.
EMBED_BATCH = 256
EMBED_BATCH_CHARS = 400_000      # ~100k tokens at ~4 chars/token
EMBED_MAX_CHARS = 24_000         # ~6k tokens: under the 8,192-token input limit


def model_for(role: str) -> str:
    """Configured LiteLLM model name for a role (see DEFAULT_MODELS)."""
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


def cost_usd(model: str, input_tokens: int, output_tokens: int = 0, cached_tokens: int = 0) -> Optional[float]:
    """LiteLLM's list-price estimate for a call; None if the model has no price entry.
    `cached_tokens` of the input were read from the provider's prompt cache (B8): OpenAI bills them
    at half price for gpt-4o, Anthropic at a tenth."""
    try:
        cin, cout = litellm.cost_per_token(model=model, prompt_tokens=input_tokens,
                                           completion_tokens=output_tokens,
                                           cache_read_input_tokens=cached_tokens or 0)
        return float(cin + cout)
    except Exception:
        log.warning("no price for %s; this call is not counted against the spending cap", model)
        return None


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: Optional[float]
    model: str
    cached_tokens: int = 0          # input tokens served from the provider's prompt cache (B8)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def complete(role: str, messages: List[Dict[str, Any]], api_key: Optional[str] = None,
             max_tokens: int = 2000, temperature_: Optional[float] = None,
             response_format: Any = None, on_text: Optional[Callable[[str], None]] = None) -> Completion:
    """
    One chat completion with real token usage and LiteLLM's cost estimate.
    response_format: a Pydantic model class for a structured (JSON schema) reply;
    the text is then that JSON.
    on_text: streams the reply; called with each new piece of text as it arrives (B7).
    """
    model = model_for(role)
    reason = budget.check(api_key)
    if reason:
        raise budget.BudgetExceeded(reason)
    extra = {"response_format": response_format} if response_format is not None else {}
    messages = cache_marked(model, messages)
    kwargs = dict(model=model, messages=messages,
                  temperature=temperature() if temperature_ is None else temperature_,
                  max_tokens=max_tokens, api_key=_key_for(model, api_key), **extra)
    if on_text is None:
        resp = litellm.completion(**kwargs)
    else:
        chunks = []
        for chunk in litellm.completion(**kwargs, stream=True, stream_options={"include_usage": True}):
            chunks.append(chunk)
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                on_text(delta)
        resp = litellm.stream_chunk_builder(chunks, messages=messages)
    usage = getattr(resp, "usage", None)
    try:
        cost = litellm.completion_cost(completion_response=resp)
    except Exception:
        cost = None  # model not in LiteLLM's price map
    budget.record(api_key, cost)
    return Completion(
        text=resp.choices[0].message.content or "",
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cost_usd=cost,
        model=model,
        cached_tokens=cached_of(usage),
    )


def cached_of(usage: Any) -> int:
    """Input tokens read from the prompt cache, as OpenAI (prompt_tokens_details.cached_tokens) or
    Anthropic (cache_read_input_tokens, through LiteLLM) report them."""
    if usage is None:
        return 0
    details = getattr(usage, "prompt_tokens_details", None)
    n = getattr(details, "cached_tokens", None) if details is not None else None
    if not n:
        n = getattr(usage, "cache_read_input_tokens", None)
    return int(n or 0)


def cache_marked(model: str, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """B8 prompt caching. OpenAI caches a repeated prompt prefix of 1,024+ tokens by itself; SAGE's
    prompts put the long static text first so that it can. Anthropic caches only marked blocks, so
    the system message is marked there. Other providers get the messages unchanged."""
    if not model.startswith("anthropic/") or not messages or messages[0].get("role") != "system":
        return messages
    first = messages[0]
    if not isinstance(first.get("content"), str):
        return messages
    marked = {**first, "content": [{"type": "text", "text": first["content"],
                                    "cache_control": {"type": "ephemeral"}}]}
    return [marked] + list(messages[1:])


def _batches(indices: List[int], texts: List[str]) -> Iterator[List[int]]:
    """Split indices into requests under EMBED_BATCH inputs and EMBED_BATCH_CHARS characters."""
    batch: List[int] = []
    size = 0
    for i in indices:
        n = min(len(texts[i]), EMBED_MAX_CHARS)
        if batch and (len(batch) >= EMBED_BATCH or size + n > EMBED_BATCH_CHARS):
            yield batch
            batch, size = [], 0
        batch.append(i)
        size += n
    if batch:
        yield batch


@register_embedding_function
class LiteLLMEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB embedding function backed by litellm.embedding."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        self.model = model or model_for("embedding")
        self._user_key = api_key  # for the spending cap: is the server paying?
        self._api_key = _key_for(self.model, api_key)

    def __call__(self, input: Documents) -> Embeddings:
        texts = list(input)
        cache = embedding_cache()
        out: List[Optional[List[float]]] = [cache.get(self.model, t) for t in texts]
        missing = [i for i, v in enumerate(out) if v is None]
        for batch in _batches(missing, texts):
            reason = budget.check(self._user_key)
            if reason:
                raise budget.BudgetExceeded(reason)
            resp = litellm.embedding(model=self.model, input=[texts[i][:EMBED_MAX_CHARS] for i in batch],
                                     api_key=self._api_key)
            usage = getattr(resp, "usage", None)
            budget.record(self._user_key, cost_usd(self.model, getattr(usage, "prompt_tokens", 0) or 0))
            for i, item in zip(batch, sorted(resp.data, key=lambda d: d["index"])):
                out[i] = item["embedding"]
                cache.remember(self.model, texts[i], item["embedding"])
        return out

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


# ── prebuilt embeddings ───────────────────────────────────────────────────────

DEFAULT_EMBED_CACHE = Path(__file__).resolve().parent.parent / "index_cache" / "embeddings.npz"


class EmbeddingCache:
    """
    Read-only map (model, text) -> embedding, loaded from an .npz file. While
    recording() is active, live embeddings are also kept so build_index.py can
    save them; otherwise nothing is added at run time, so memory stays bounded.
    """

    def __init__(self, path: Optional[Path] = None, dtype: str = "float64"):
        self.path = Path(path) if path else None
        self.dtype = dtype
        self._index: Dict[str, int] = {}     # key -> row of _matrix (loaded from the file)
        self._matrix = None
        self._new: Dict[str, List[float]] = {}  # recorded since load
        self._recording = False
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            import numpy as np
            with np.load(self.path, allow_pickle=False) as data:
                self._matrix = data["vectors"]
                self._index = {k: i for i, k in enumerate(data["keys"].tolist())}
            log.info("loaded %d prebuilt embeddings from %s", len(self._index), self.path)

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\0{text}".encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        return len(self._index.keys() | self._new.keys())

    def get(self, model: str, text: str) -> Optional[List[float]]:
        k = self.key(model, text)
        v = self._new.get(k)
        if v is not None:
            return v
        row = self._index.get(k)
        return None if row is None else self._matrix[row].tolist()

    def remember(self, model: str, text: str, vector: List[float]) -> None:
        if self._recording:
            with self._lock:
                self._new[self.key(model, text)] = list(vector)

    @contextmanager
    def recording(self) -> Iterator["EmbeddingCache"]:
        self._recording = True
        try:
            yield self
        finally:
            self._recording = False

    def save(self, path: Optional[Path] = None) -> Path:
        import numpy as np
        path = Path(path or self.path or DEFAULT_EMBED_CACHE)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._index.keys() | self._new.keys())
        rows = [self._new[k] if k in self._new else self._matrix[self._index[k]] for k in keys]
        np.savez_compressed(path, keys=np.array(keys), vectors=np.array(rows, dtype=self.dtype))
        return path


_CACHE: Optional[EmbeddingCache] = None
_CACHE_LOCK = threading.Lock()


def embedding_cache() -> EmbeddingCache:
    """Process-wide cache, loaded once from SAGE_EMBED_CACHE (or the default path)."""
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            _CACHE = EmbeddingCache(Path(os.environ.get("SAGE_EMBED_CACHE", DEFAULT_EMBED_CACHE)))
        return _CACHE


def reset_embedding_cache(cache: Optional[EmbeddingCache] = None) -> None:
    """Replace the process-wide cache (tests, build_index.py)."""
    global _CACHE
    with _CACHE_LOCK:
        _CACHE = cache
