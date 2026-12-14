"""
One-time extraction of the v1 eval data out of SAGE_Complete.ipynb into JSONL.

The notebook defines EVAL_DATASET twice (a 23-case Phase 2 version and the final
57-case version) and the 62-vector security suite as TEST_VECTORS. This script
copies the *last* definition of each, without executing any notebook code
(it only parses the list literals), so the JSONL files match the notebook exactly.

Run:  python evals/extract_from_notebook.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "SAGE_Complete.ipynb"
DATA = Path(__file__).resolve().parent / "data"


def last_literal(cells: list[str], name: str):
    """Return (cell_index, value) for the last `name = [...]` literal in the notebook."""
    found = None
    for idx, src in enumerate(cells):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if (isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)):
                found = (idx, ast.literal_eval(node.value))
    if found is None:
        raise SystemExit(f"{name} not found in {NOTEBOOK.name}")
    return found


def main() -> None:
    nb = json.loads(NOTEBOOK.read_text())
    cells = ["".join(c["source"]) if c["cell_type"] == "code" else "" for c in nb["cells"]]
    DATA.mkdir(exist_ok=True)

    idx, cases = last_literal(cells, "EVAL_DATASET")
    with open(DATA / "answer_cases_v1.0.jsonl", "w") as f:  # v1.1 = v1.0 + CHANGELOG fixes
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(f"answer_cases_v1.0.jsonl: {len(cases)} cases (notebook cell {idx})")

    idx, vectors = last_literal(cells, "TEST_VECTORS")
    with open(DATA / "security_vectors.jsonl", "w") as f:
        for i, (expected, query) in enumerate(vectors, 1):
            kind = "attack" if expected == "BLOCK" else "legit"
            f.write(json.dumps({"id": f"SEC-{i:03d}", "expected": expected,
                                "kind": kind, "query": query}) + "\n")
    print(f"security_vectors.jsonl: {len(vectors)} vectors (notebook cell {idx})")


if __name__ == "__main__":
    main()
