"""
Local cross-encoder rerankers, run with onnxruntime (no torch, no API call).

A cross-encoder reads the question and one passage together and returns a
relevance score, which is far more precise than comparing two separately
computed embeddings, but too slow to run over a whole corpus. Retrieval
therefore fetches ~20 candidates cheaply and the reranker orders them.

Models are downloaded from the Hugging Face Hub at a pinned revision on first
use (the Docker image downloads them at build time) into SAGE_MODEL_DIR, or the
Hugging Face cache when that is unset. Set HF_HUB_OFFLINE=1 to forbid downloads.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str                 # pinned commit, so a model update can't change results silently
    onnx_file: str
    max_length: int
    license: str


MODELS: Dict[str, ModelSpec] = {
    # 22M parameters, English, trained on MS MARCO; fastest
    "minilm": ModelSpec("Xenova/ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec", "onnx/model_quantized.onnx",
                        512, "apache-2.0"),
    # 568M parameters, multilingual; the model named in the upgrade plan
    "bge-m3": ModelSpec("onnx-community/bge-reranker-v2-m3-ONNX", "6f5ff65298512715a1e669753bc754d2bc8f367b",
                        "onnx/model_quantized.onnx", 512, "apache-2.0"),
}


class CrossEncoder:
    def __init__(self, spec: ModelSpec, batch_size: int = 16):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        cache_dir = os.environ.get("SAGE_MODEL_DIR") or None
        onnx_path = hf_hub_download(spec.repo, spec.onnx_file, revision=spec.revision, cache_dir=cache_dir)
        tok_path = hf_hub_download(spec.repo, "tokenizer.json", revision=spec.revision, cache_dir=cache_dir)
        self.spec = spec
        self.batch_size = batch_size
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=spec.max_length)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("SAGE_RERANK_THREADS", "0"))  # 0 = onnxruntime default
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self._lock = threading.Lock()

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        """
        One relevance logit per passage (higher = more relevant), in input order.
        Passages are batched shortest first, so a batch is padded only to its own
        longest passage; scores are identical to unsorted batching.
        """
        import numpy as np
        out: List[float] = [0.0] * len(passages)
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            enc = self.tokenizer.encode_batch([(query, passages[i]) for i in idx])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            with self._lock:
                logits = self.session.run(None, feed)[0]
            for i, x in zip(idx, np.asarray(logits).reshape(len(idx), -1)[:, 0]):
                out[i] = float(x)
        return out


_LOADED: Dict[str, CrossEncoder] = {}
_LOCK = threading.Lock()


def get(name: str) -> CrossEncoder:
    """The named reranker, loaded once per process."""
    if name not in MODELS:
        raise ValueError(f"unknown reranker {name!r}: choose one of {sorted(MODELS)}")
    with _LOCK:
        if name not in _LOADED:
            _LOADED[name] = CrossEncoder(MODELS[name])
        return _LOADED[name]


def download_all(names: Sequence[str] = ()) -> None:
    """Fetch model files ahead of time (Docker build)."""
    for name in names or MODELS:
        get(name)
