"""The pipeline a server process answers with (HTTP API, MCP server)."""
from __future__ import annotations

import os

from sage.core import SAGEPipeline


def build_default_pipeline() -> SAGEPipeline:
    """The pipeline the API and the MCP server serve: a bundled corpus (SAGE_CORPUS, default technova)."""
    from sage.prompts import build_system_prompt, detect_org_type
    from sage.rag import DEMO_ORGANIZATIONS, load_demo

    org_key = os.environ.get("SAGE_CORPUS", "technova")
    org = DEMO_ORGANIZATIONS[org_key]
    api_key = os.environ.get("OPENAI_API_KEY", "")
    chunks, lookup, collection, _ = load_demo(org_key, api_key)
    corpus_text = "\n\n".join(c["text"] for c in chunks)
    return SAGEPipeline(
        api_key=api_key,
        system_prompt=build_system_prompt(corpus_text, org["name"], org_type=detect_org_type(corpus_text)),
        section_lookup=lookup,
        collection=collection,
        chunks=chunks,
        company_name=org["name"],
    )
