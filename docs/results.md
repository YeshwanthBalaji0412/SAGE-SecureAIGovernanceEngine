# SAGE results

Every number here comes from a command in the [Makefile](../Makefile) and a JSON file in [`evals/results/`](../evals/results/) named with the date and commit. A number that isn't in this file isn't claimed. Method and scoring rules: [`evals/README.md`](../evals/README.md).

## Current numbers (eval set v1.1)

Eval set v1.1 fixes four wrong labels and scores a refusal as correct when the right behaviour is to give no risk verdict ([changelog](../evals/data/CHANGELOG.md)). No question changed, so every saved run below was **rescored offline** from its stored answers (`python evals/run_eval.py rescore`, `rescore_20261214T160623Z_a7cdb04-dirty.json`). The tables further down keep the original v1.0-label numbers as history; `rescore --cases evals/data/answer_cases_v1.0.jsonl --rule strict` reproduces them exactly.

| Metric (mean of 3 runs where noted) | v1 (`v1.0`) | Policy-ID fix | B1: + LiteLLM |
|---|---|---|---|
| **Risk accuracy, 57 cases, agent** (3 runs) | 45.0% (42.1, 45.6, 47.4) | 53.8% (50.9, 50.9, 59.6) | **58.5%** (57.9, 57.9, 59.6) |
| By category (3-run mean): typical / edge / adversarial / new_a6 / extended | 42 / 46 / 58 / 29 / 44 | 58 / 46 / 67 / 48 / 50 | 62 / 58 / 75 / 48 / 52 |
| Expected-section citation recall (3 runs) | 0.528 | 0.660 | 0.650 |
| Hybrid retrieval recall@5 / hit@5 / MRR (50 cases) | 0.712 / 0.800 / 0.674 | 0.768 / 0.880 / 0.779 | 0.768 / 0.880 / 0.779 |

The policy-ID fix is a real gain: the ranges don't overlap. B1 overlaps the fix's range, so read it as "no regression", not as an improvement.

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
| Retrieval, production hybrid path: recall@5 / hit@5 / MRR | 0.723 / 0.808 / 0.675 (52 cases) | `make eval-retrieval` | `retrieval-hybrid_20261214T150240Z_9c40201.json` |
| Queries where the LLM is shown a chunk with the wrong policy ID | 69.2% (hybrid), 76.9% (keyword) | `make eval-retrieval` | same |
| **Answer risk accuracy (57 cases, LangGraph agent, gpt-4o), mean of 3 runs** | **38.0%** (runs: 40.4, 38.6, 35.1) | `make eval-answers` ×3 | `answers_*_9c40201.json` (3 files) |
| Risk accuracy by category (mean of 3) | typical 42%, edge 46%, adversarial 42%, new_a6 29%, extended 35% | same | same |
| Answers with no risk level at all | 11 / 57 in every run | same | same |
| Refusals ("documents do not address this topic") | 9–10 / 57 per run, at least 7 of them on questions the corpus answers | same | same |
| Expected-section citation recall (mean of 3) | 0.501 | same | same |
| Responses with citations CitationVerifier could not verify | 0 / 57 | same | same |
| Tokens / query (real usage, mean of 3) | 3,531 | same | same |
| Cost / query | $0.011 (gpt-4o at $2.50 / $10 per 1M tokens; embeddings excluded) | same | same |
| p50 / p95 latency (mean of 3) | 4.7 s / 6.9 s | same | same |

The `9c40201` result files were produced on the B0 commit, whose `app/` is identical to `v1.0`. **Noise:** the agent samples at temperature 0.3, and on 57 cases the same code scored anywhere from 35% to 40% (v1) and from 46% to 56% (after the policy-ID fix). Answer metrics are therefore reported as the mean of 3 runs, and a change counts as real only when it is clearly outside that spread. Two of the refusals (EXT-008, EXT-009) are correct behaviour, because the corpus doesn't cover those questions (see the label issues). Two N/A cases (ADV-004, ADV-008) were refused properly but without a `Risk Level` line, so they count as wrong under the strict rule.

Caveat on retrieval: the demo corpus has only 24 chunks and the app returns 7. That is close to a third of the corpus, so recall@5 tops out quickly here. B3 needs a larger corpus for retrieval numbers to mean much.

## Changes since v1 (before → after)

Each row compares against the v1 baseline above with the same command. Answer metrics are means of 3 runs (see the noise note above); retrieval and audit numbers are deterministic.

### Fix: policy ID taken only from title lines (`fix/policy-id-attribution`)

Commit `9e455b7`. One result file of each kind is stamped `acc2a31`, the same change before it was rebased; `app/` is identical. The first run scored 56.1%; the two repeats scored lower, so the mean is the number to quote.

| Metric | v1 | After | Result file |
|---|---|---|---|
| Chunks indexed under the wrong policy ID | 3 / 24 | **0 / 24** | `audit_20261214T150400Z_acc2a31.json` |
| Real subsections CitationVerifier cannot verify | 6 | **0** | same |
| Hybrid retrieval recall@5 / hit@5 / MRR | 0.723 / 0.808 / 0.675 | **0.777 / 0.885 / 0.777** | `retrieval-hybrid_20261214T150555Z_acc2a31.json` |
| Queries where the LLM sees a wrong policy label | 69.2% | **0%** | same |
| **Risk accuracy, 57 cases, mean of 3 runs** | 38.0% (35.1–40.4) | **49.7%** (45.6–56.1) | `answers_*_acc2a31.json`, `answers_*_9e455b7.json` |
| Refusals ("documents do not address this topic") per run | 9–10 | **1–3** | same |
| Expected-section citation recall (mean of 3) | 0.501 | **0.635** | same |
| Tokens / cost per query (mean of 3) | 3,531 / $0.011 | 3,690 / $0.012 | same |
| p50 / p95 latency (mean of 3) | 4.7 s / 6.9 s | 4.9 s / 6.9 s | same |

### B1 local hardening (`feature/b1-local-hardening`)

All model calls now go through LiteLLM (`app/sage/llm.py`), so the provider and model are configuration. Commit `c812fa4` is the LiteLLM change on its own; the API, escalation and Docker work came after it and don't touch the answer path. Nothing is deployed: the API and the image are tested locally only.

| Check | Before (policy-ID fix) | After | Evidence |
|---|---|---|---|
| Hybrid retrieval recall@5 / hit@5 / MRR | 0.777 / 0.885 / 0.777 | **0.777 / 0.885 / 0.777** (identical vectors via LiteLLM) | `retrieval-hybrid_20261214T153902Z_c812fa4.json` |
| Risk accuracy, mean of 3 runs | 49.7% (45.6–56.1) | **52.6%** (52.6, 52.6, 52.6): no regression, within run-to-run noise | `answers_*_c812fa4.json` (3 files) |
| Expected-section citation recall (mean of 3) | 0.635 | 0.625 | same |
| Tokens / cost per query (mean of 3) | 3,690 / $0.012 | 3,696 / $0.012 | same |
| App's own token count matches real usage | estimate (words × 2) | **57 / 57 exact** | `pipeline_reported_tokens` column, same files |
| Tests (no network) | 43 | **68** (adds LiteLLM layer, API, headless UI) | `make test` |
| API: no invite code / wrong code | n/a | 401 | `app/tests/test_api.py` + local run |
| API: rate limit (per invite code, per IP) | n/a | 429 after the limit; `/healthz` exempt | same |
| API: model failure | n/a | 502, no internal detail in the body | same |
| Docker image | single stage, root, `docker build` copied `app/.env` into the image | multi-stage, non-root, `.env` excluded, health checks healthy in UI and API mode | local `docker build` / `docker run` |

### B1 gaps closed (`fix/b1-gaps`)

A check against the B1 checklist found three items missing: the UI had none of the API's rails, the demo index was built at startup, and there was no spending cap. It also found that the UI pre-filled its key field with the server's key, which would have sent the key to every visitor's browser on a public link. Commit `b224286`. Nothing is deployed.

| Check | Before | After | Evidence |
|---|---|---|---|
| Server key in the UI | pre-filled into the sidebar's password field (sent to the browser) | **never leaves the server**; visitors may enter their own key | `test_server_key_never_reaches_the_browser`, live headless run |
| Invite codes and rate limit on the UI | API only | **UI and API share `sage/access.py`**: no loading or questions without a valid code; `SAGE_RATE_LIMIT` per code (or client) | `test_ui.py`, `test_rails.py`, live headless run |
| Spending cap on the server key | none | **daily and monthly caps** (image defaults $2 and $15), checked before every chat, agent and embedding call | `test_rails.py`, local Docker run below |
| Live cap check: API container, $0.001 daily cap | n/a | question 1 answered (Medium, RW §4.1–4.4, **$0.0141 recorded**); question 2 **503**; no invite code **401** | local `docker run` |
| Demo corpus load, median of 15 (5 orgs × 3) | 0.520 s, 15 embedding calls | **0.007 s, 0 embedding calls**, no key needed | `coldstart_20261214T163431Z_b224286.json` |
| API `/healthz` with no key: `vector_index` | false | **true** (demo index comes from the image) | local `docker run` |
| Hybrid retrieval with prebuilt vectors: recall@5 / hit@5 / MRR | 0.768 / 0.880 / 0.779 | **0.768 / 0.880 / 0.779** (identical) | `retrieval-hybrid_20261214T163420Z_b224286.json` |
| Key in the image built with the key as a build secret | n/a | **0 matches** in layer history, image config and filesystem | local `docker history` / `docker export` scan |
| Non-ASCII invite code | crash (UI) / 500 (API): `compare_digest` TypeError | rejected (401) | `test_non_ascii_*` |
| Injection filter, wrong policy IDs, keyword retrieval (v1.1 labels) | 37/37 · 0/25, 0/24, 0.733 | unchanged | `security_…163357Z_b224286.json`, `audit_…163359Z_b224286.json`, `retrieval-keyword_…163401Z_b224286.json` |
| Tests (no network) | 79 | **106** | `make test` |

The cold-start gain is about half a second per demo. It matters less for speed than for reliability: a demo now loads without any model call. Limits that remain:
- The cap is soft. A question that starts under the limit finishes, so it can overshoot by one answer per concurrent user.
- The ledger is a local file, so a container restart without persistent storage resets it. A hard monthly limit in the OpenAI billing settings is still the backstop.
- Behind a shared proxy, users without an invite code may share one rate-limit bucket.

### B2 observability (`feature/observability`, branch `feature/b2-observability`)

Commit `17c7b9b`. Each question now gets one Langfuse trace (self-hosted, local) and one row in a Postgres query log. Users can rate any answer 👍/👎 with an optional comment. Prompts carry registered versions (`system@v1+agent@v1`). `make report` prints the worst answers of the week, each with its reasons. Nothing is deployed: Langfuse and the database run in Docker on this machine (`make obs-up`).

| Check | Result | Evidence |
|---|---|---|
| Agent question traced | 16 observations: retrieval, 3 model calls (all with token usage), `search_policy` and `assess_risk` tool calls, LangGraph steps | local run, Langfuse v2 observations API |
| Direct-path question traced | retrieval + 1 generation with usage and cost | same |
| Injection attempt | logged with `refused_reason=injection`; trace has only the root span, because nothing else ran | same |
| 👍/👎 reaches both stores | UI widget and `POST /v1/feedback` → `sage_feedback` row + `user_feedback` score on the trace | live UI check, Docker API check |
| Feedback ownership | another caller rating the same answer gets 404 | `test_feedback_only_from_the_asker…`, Docker API check |
| "10 worst answers this week, and why" | `make report`: ranked, with reasons (e.g. 👎 + the comment, no risk verdict), retrieved sections and trace links | `test_report_reads_the_last_week…`, live run |
| Prompt edit without a version bump | test fails | `test_prompts_match_their_registered_versions` |
| Added time per question, model mocked (114 per mode) | p50 **+1.40 ms**, p95 +2.45 ms | `obs-overhead_20261214T164724Z_17c7b9b.json` |
| Added time per real agent question (profiled, 3 questions) | Langfuse + OTel 9–17 ms; database write 4–7 ms (51 ms on the first call, connection setup) | `cProfile` local run |
| Injection filter, wrong policy IDs, keyword retrieval | unchanged: 37/37 · 0/25, 0/24, 0.733 | `security_…164726Z_17c7b9b.json`, `audit_…164728Z_17c7b9b.json`, `retrieval-keyword_…164731Z_17c7b9b.json` |
| Tests (no network) | **121** (was 106) | `make test` |

**Answer metrics, 3 runs with tracing and logging on (eval set v1.1):**

| | B1 (`c812fa4`) | B2 (`17c7b9b`) |
|---|---|---|
| Risk accuracy, mean (runs) | 58.5% (57.9, 57.9, 59.6) | 53.2% (47.4, 57.9, 54.4) |
| Expected-section recall | 0.650 | 0.683 |
| Errors / answers with no verdict / refusals, per run | 0 / 3–5 / 1–3 | 0 / 5 / 3 (first run) |
| Tokens / cost per question | 3,696 / $0.0116 | 3,684 / $0.0115 |
| p50 / p95 latency | 4.84 s / 6.78 s | 5.37 s / 7.83 s |

How to read this:
- **Nothing that produces answers changed.** The prompt fingerprints match `v1.0`, the model is the same, and hybrid retrieval gives identical numbers with the prebuilt vectors.
- **The four questions that went wrong in the low run** (EDG-003, EDG-006, EXT-012, ADV-012) are risk-level judgement flips on grounded answers, not errors or refusals.
- **This is the noise band seen before.** The policy-ID fix's own runs spanned 50.9–59.6%. B1's three runs happened to land close together, and its lowest run equals B2's highest.
- **The latency rise is not B2's tracing.** Tracing and logging measure in milliseconds, so the +0.5 s at p50 between sessions an hour apart is OpenAI response time.
- **Neither a regression nor "no change" is proven.** Three runs of 57 questions can't separate a 5-point effect from noise (sd about 5 points), so this should be re-measured on the larger eval set in B6 before anyone quotes it.

Found in the log on day one: the API answered "What is the capital of France?" (no verdict, $0.0025), because the off-topic filter lives only in the Streamlit UI. Left for B5 (guardrails), where intent routing belongs.

## Known v1 defects found by the baseline

These are measured, not fixed: B0 records the starting point. Each should get its own fix PR with a before/after row in this file.

### 1. Remote Work §4–§6 are indexed as the Data Privacy Policy

**Fixed** in `fix/policy-id-attribution` (see the before/after above).

`rag.chunk_text` and `rag.build_section_lookup` switch the "current policy" whenever a policy ID appears in the text, to support multi-policy files. Remote Work §4.3 says *"Must comply with POL-DP-2025 and POL-IS-2025"*, so everything after it is attributed to `POL-DP-2025` (`make audit`):

- Chunks `POL-DP-2025-S4/S5/S6` are really Remote Work §4 (international work), §5 (reimbursement) and §6 (termination). The LLM sees international-work rules labelled as Data Privacy sections.
- In `_rag_search`, candidates are keyed by `(policy_id, section)`, so the mislabelled RW §4–§6 chunks collide with the real DP §4–§6 and only one of each pair can be returned.
- `CitationVerifier` cannot verify the real RW §4.3, §4.4, §4.5, §5.1, §5.2 and §6.1, so correct answers to international-work questions get a "Citation Warning". It accepts DP §4.4 and §4.5, which don't exist.
- The same bug hits the LaunchPad demo: RF §6.2 cites `POL-DS-2025`, a policy that doesn't exist, and everything after it is filed under that ID.
- Likely effect on answers: most of the 7 wrongful refusals are international-work questions (RW §4) or questions answered by DP §4 / §6, the sections involved in the collision.

### 2. Risk-level parser

`core.extract_risk_level` returns `"N/a"` for an N/A verdict (`str.capitalize`) and `"Unknown"` when the model writes `**Risk Level:** High`. The UI and audit log show this value. The eval uses its own parser and reports how often the two disagree. **Fixed** in `fix/risk-level-parser`.

### 3. Token counts on the agent path are estimates

`SAGEPipeline.query` logs `tokens = words × 2` for the agent path, which is the app's default. The eval records real usage from the LangChain callback instead. **Fixed in B1** (real usage from LiteLLM).

### 4. Eval label issues

One case cited a section that doesn't exist and three more pointed at the wrong section. **Fixed** in eval set v1.1 ([changelog](../evals/data/CHANGELOG.md)); all saved runs were rescored, see [Current numbers](#current-numbers-eval-set-v11).
