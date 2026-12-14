"""
Embed every built-in demo corpus once and save the vectors to the embedding
cache, so loading a demo at run time makes no model call (fast cold start, and
it works before any key is entered).

    cd app && OPENAI_API_KEY=... python build_index.py            # writes index_cache/embeddings.npz
    python build_index.py --check                                  # verify coverage, no model call

The Docker build runs this with the key mounted as a build secret, so the key
never lands in an image layer. Only embeddings of the public demo texts are
saved; they hold no secret. Exits non-zero if any demo chunk is left uncovered.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sage import llm  # noqa: E402
from sage.rag import DEMO_ORGANIZATIONS, chunk_documents, demo_files, load_demo  # noqa: E402
from sage.retrieval import index_text  # noqa: E402


def uncovered(cache: llm.EmbeddingCache, model: str) -> dict:
    """Demo chunks (same chunking and context as a real load, so SAGE_CHUNKING and
    SAGE_CONTEXT must match at build and run time) that have no cached embedding, per org."""
    missing = {}
    for org_key in DEMO_ORGANIZATIONS:
        chunks, _, _ = chunk_documents(demo_files(org_key))
        n = sum(cache.get(model, index_text(c)) is None for c in chunks)
        if n:
            missing[org_key] = n
    return missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("SAGE_EMBED_CACHE", llm.DEFAULT_EMBED_CACHE)))
    ap.add_argument("--check", action="store_true", help="only report coverage of the existing cache")
    args = ap.parse_args()
    model = llm.model_for("embedding")
    # A one-off build step, not user traffic: keep it out of the run-time spending ledger
    os.environ["SAGE_MAX_DAILY_USD"] = os.environ["SAGE_MAX_MONTHLY_USD"] = "0"

    if args.check:
        cache = llm.EmbeddingCache(args.out)
        missing = uncovered(cache, model)
        print(f"{len(cache)} cached embeddings for {model} in {args.out}; uncovered chunks: {missing or 'none'}")
        return 1 if missing else 0

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key and model.startswith("openai/"):
        print("OPENAI_API_KEY is not set; nothing built.", file=sys.stderr)
        return 1

    cache = llm.EmbeddingCache()  # start empty: the file holds exactly the current demo chunks
    llm.reset_embedding_cache(cache)
    t0 = time.time()
    with cache.recording():
        for org_key in DEMO_ORGANIZATIONS:
            chunks, _, collection, _ = load_demo(org_key, api_key)
            if collection is None:
                print(f"{org_key}: embedding failed (see the error above)", file=sys.stderr)
                return 1
            print(f"{org_key}: {len(chunks)} chunks")
    missing = uncovered(cache, model)
    if missing:
        print(f"uncovered chunks after build: {missing}", file=sys.stderr)
        return 1
    path = cache.save(args.out)
    print(f"saved {len(cache)} embeddings ({model}) to {path} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
