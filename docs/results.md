# SAGE results

Every number here comes from a command in the [Makefile](../Makefile) and a JSON file in [`evals/results/`](../evals/results/) named with the date and commit. A number that isn't in this file isn't claimed. Method and scoring rules: [`evals/README.md`](../evals/README.md).

## v1 baseline

Code: tag `v1.0` (commit `d84141c`), measured 2026-12-14, Python 3.11, package versions in [`evals/requirements-baseline.txt`](../evals/requirements-baseline.txt). Corpus: built-in TechNova demo (3 policies, 24 chunks).

| Metric | v1 baseline | Command | Result file |
|---|---|---|---|
| Unit tests | 33 / 33 pass | `make test` | (pytest output) |
| Injection filter: attack block rate | **100%** (37 / 37) | `make redteam` | `security_20261214T144935Z_d84141c.json` |
| Injection filter: false positive rate | **0%** (0 / 25) | `make redteam` | same |
| Injection patterns in `core.py` | 52 | `make redteam` | same |
| Retrieval, keyword fallback path: recall@5 | 0.724 (52 cases) | `make eval-retrieval-offline` | `retrieval-keyword_20261214T144938Z_d84141c.json` |
| Retrieval, keyword fallback path: hit@5 / MRR | 0.827 / 0.664 | same | same |
| Retrieval, production hybrid path: recall@5 / hit@5 / MRR | *not yet measured* | `make eval-retrieval` | needs `OPENAI_API_KEY` |
| Answer risk accuracy (57 cases, agent) | *not yet measured* | `make eval-answers` | needs `OPENAI_API_KEY` |
| Expected-section citation recall | *not yet measured* | `make eval-answers` | |
| Tokens / query, cost / query, p50 / p95 latency | *not yet measured* | `make eval-answers` | |
| Queries where the LLM is shown a chunk with the wrong policy ID | 76.9% (keyword path) | `make eval-retrieval-offline` | |

Caveat on retrieval: the demo corpus has only 24 chunks and the app returns 7. That is close to a third of the corpus, so recall@5 tops out quickly here. B3 needs a larger corpus for retrieval numbers to mean much.

## Known v1 defects found by the baseline

These are measured, not fixed: B0 records the starting point. Each should get its own fix PR with a before/after row in this file.

### 1. Remote Work §4–§6 are indexed as the Data Privacy Policy

`rag.chunk_text` and `rag.build_section_lookup` switch the "current policy" whenever a policy ID appears in the text, to support multi-policy files. Remote Work §4.3 says *"Must comply with POL-DP-2025 and POL-IS-2025"*, so everything after it is attributed to `POL-DP-2025` (`make audit`):

- Chunks `POL-DP-2025-S4/S5/S6` are really Remote Work §4 (international work), §5 (reimbursement) and §6 (termination). The LLM sees international-work rules labelled as Data Privacy sections.
- In `_rag_search`, candidates are keyed by `(policy_id, section)`, so the mislabelled RW §4–§6 chunks collide with the real DP §4–§6 and only one of each pair can be returned.
- `CitationVerifier` cannot verify the real RW §4.3, §4.4, §4.5, §5.1, §5.2 and §6.1, so correct answers to international-work questions get a "Citation Warning". It accepts DP §4.4 and §4.5, which don't exist.

### 2. Risk-level parser

`core.extract_risk_level` returns `"N/a"` for an N/A verdict (`str.capitalize`) and `"Unknown"` when the model writes `**Risk Level:** High`. The UI and audit log show this value. The eval uses its own parser and reports how often the two disagree.

### 3. Token counts on the agent path are estimates

`SAGEPipeline.query` logs `tokens = words × 2` for the agent path, which is the app's default. The eval records real usage from the LangChain callback instead.

### 4. Eval label issues

One case cites a section that doesn't exist and three more point at the wrong section. They're listed in [`evals/README.md`](../evals/README.md#known-label-issues-not-yet-fixed-on-purpose) and left unchanged so the baseline stays comparable.
