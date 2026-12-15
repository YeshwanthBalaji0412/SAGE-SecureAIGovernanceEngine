"""
Prompt version IDs. The registered versions live in app/prompts/versions.json;
the fingerprint of each prompt is computed from its source, so a prompt edit
without a version bump fails the test suite.

    python -m sage.prompt_versions      # print current fingerprints vs the registry
"""
from __future__ import annotations

import hashlib
import inspect
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict

REGISTRY = Path(__file__).resolve().parent.parent / "prompts" / "versions.json"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def fingerprints() -> Dict[str, str]:
    """Hash of each prompt's current source text."""
    from sage import core, grounding, prompts
    # The answer schema's field descriptions and the retry message are prompt text too
    schema = "".join(inspect.getsource(o) for o in (grounding.Citation, grounding.ComplianceAnswer,
                                                     grounding.feedback))
    agent_src = (core._AGENT_WORKFLOW_BASE + json.dumps(core._AGENT_FINAL, sort_keys=True)
                 + inspect.getsource(core.SAGEPipeline._build_tools)
                 + inspect.getsource(core.SAGEPipeline._submit_tool) + schema)
    return {
        "system": _sha(inspect.getsource(prompts) + schema),
        "agent": _sha(agent_src),
    }


@lru_cache(maxsize=1)
def registry() -> Dict[str, dict]:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def version_id() -> str:
    """Compact ID logged with every answer, e.g. "system@v1+agent@v1"."""
    return "+".join(f"{name}@{entry['version']}" for name, entry in sorted(registry().items(), reverse=True))


def mismatches() -> Dict[str, Dict[str, str]]:
    """Prompts whose source no longer matches the registered fingerprint."""
    current = fingerprints()
    return {name: {"registered": entry["sha256"], "current": current.get(name, "missing")}
            for name, entry in registry().items() if entry["sha256"] != current.get(name)}


if __name__ == "__main__":
    for name, fp in fingerprints().items():
        entry = registry().get(name, {})
        state = "ok" if entry.get("sha256") == fp else "CHANGED: bump the version and set this sha256"
        print(f"{name:8s} {entry.get('version', '?'):4s} {fp}  {state}")
