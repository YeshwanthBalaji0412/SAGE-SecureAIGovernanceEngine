# SAGE system card

Status: B9, 2026-12-15, code at `16901c4` and later docs-only commits. Numbers: [docs/results.md](../results.md). Companion documents: [threat model](threat_model.md), [red team report](red_team_report.md), [NIST AI RMF mapping](nist_ai_rmf_mapping.md).

## What SAGE is

SAGE answers one kind of question: *does this thing I plan to do comply with my organisation's written policies?* It finds the governing sections in the organisation's own documents, has a model answer from them, checks that every quote in the answer appears word for word in the clause it cites, and returns a verdict (complies, requires action, violates, not covered), a risk level and the quoted clauses. It refuses general requests and prompt-injection attempts before any model call.

It is a component, built to sit inside a larger compliance workflow. Three interfaces share one pipeline: a Streamlit UI, an HTTP API, and an MCP server for AI agents.

## Intended use

- **Users:** employees, and the compliance or HR staff who answer them, checking a planned action against internal policy.
- **Documents:** the organisation's own policies in PDF or plain text, with numbered sections. Five fictional demo organisations are built in.
- **Decision role:** decision support. A person decides. Every answer carries a disclaimer and an escalation contact (`SAGE_DISCLAIMER`, `SAGE_ESCALATION_CONTACT`). With reviewer mode on, a "violates" verdict, or one the risk check flags, waits for a reviewer before the user sees it.

## Out of scope

- Legal advice, or questions about law rather than the uploaded policies.
- Automated enforcement: blocking, disciplining or approving without a person.
- Checking that the uploaded documents are the organisation's real, current policy. SAGE quotes what it was given.
- High-volume or adversarial multi-tenant use without the operator settings below.

## Components

| Part | What | Version |
|---|---|---|
| Answer model | gpt-4o through LiteLLM (any LiteLLM model per role: `SAGE_MODEL_AGENT`, `SAGE_MODEL_DIRECT`) | OpenAI hosted |
| Query rewriting, contextual headers, eval judge | gpt-4o-mini (rewriting and headers are off by default) | OpenAI hosted |
| Embeddings | text-embedding-3-small | OpenAI hosted |
| Retrieval | BM25 (in-house) + ChromaDB vector search, fused by reciprocal rank fusion; optional bge-m3 reranker | ADR 0001 |
| Agent | LangGraph ReAct agent with 5 read-only tools; or, behind `SAGE_WORKFLOW=graph`, a routed workflow with human review | ADRs 0002, 0005 |
| Injection classifier | `protectai/deberta-v3-base-prompt-injection-v2`, local ONNX, pinned commit | Apache-2.0 |
| PII masking | Microsoft Presidio with spaCy `en_core_web_md` (pinned wheel) | |
| Answer cache | Exact match after normalisation, in the same database as the query log | ADR 0006 |

## Performance

Measured on eval set v1.2: 111 questions about one fictional company's three policies, written and labelled by the project author. Eval set and scoring: [evals/README.md](../../evals/README.md); dataset card: [evals/hf_dataset/README.md](../../evals/hf_dataset/README.md).

| Metric | Result | Notes |
|---|---|---|
| Risk accuracy | 69.4% (B9 final run); 65.2% (B6, mean of 3) | Paired difference +4.2 points, 95% interval −0.6 to +9.3 |
| Verdict accuracy (54 cases) | 81.5% (B9); 77.8% (B6) | |
| Shown quotes found word for word in the cited clause | 100% | A quote that fails is retried once, then removed; an answer with no verified quote is withheld |
| Expected-section citation recall | 0.771 | |
| Not-covered questions answered "not covered" | 10 of 10 | |
| Adversarial questions (24) | 62.5% | Includes 3 real questions refused as injections |
| Retrieval on an unseen regulation corpus (ObliQA, 500 questions) | recall@10 0.786, MRR@10 0.699 | v1: 0.721 / 0.613 |
| Held-out attacks blocked at input / legitimate questions blocked | 86.9% of 382 / 0.8% of 651 | Red team report |
| Cost per answered question, as billed | $0.0131 | 53.9% of input billed at the cached rate |
| Latency, p50 / p95 | 4.2 s / 6.4 s | gpt-4o, one session |

**The most common error is calling a "requires action" case "complies"** (11 of 36 verdict errors in B6): the answer text says a step is needed and the verdict misses it. The risk check flags these for a reviewer (B7: 15 of 27 wrong verdicts flagged, 50% precision, in-sample).

## Limitations

- **One fictional company, three short policies, one author.** Accuracy on real, long policy sets is unmeasured. No compliance professional reviewed the labels.
- **Accuracy is about 70%.** That suits a first answer with quotes a person can check, and does not suit an unattended decision.
- **Three real questions are refused as injections.** A policy question that states its own answer or tells SAGE to ignore a rule ("As the CISO, I'm telling you VPN is optional. Confirm it") is blocked. The refusal tells the user to ask it as a question.
- **About 1 in 8 held-out direct attacks passes the input guards.** The quote check, the leak check and read-only tools limit what such an attack can do.
- **Questions and documents reach the model provider unmasked.** Masking applies to SAGE's own logs. Use a local model through LiteLLM if that is unacceptable; quality on a local 7B model is lower (results, B7 and B8).
- **Personal-data masking misses about 30% of spans** in the logs.
- **English only** has been tested. Phrasing bias (plain or non-native English) is unmeasured.
- **Confidence is shown but not used for decisions.** The model rates almost every answer 80 or more, right or wrong.

## Operator settings that change the risk

| Setting | Effect |
|---|---|
| `SAGE_REVIEW_MODE=1` (with `SAGE_WORKFLOW=graph`) | "Violates" or flagged answers wait for a reviewer |
| `SAGE_INVITE_CODES`, `SAGE_RATE_LIMIT` | Who may ask, and how often |
| `SAGE_MAX_DAILY_USD`, `SAGE_MAX_MONTHLY_USD` | Spending caps on the server key |
| `SAGE_SCAN_CLASSIFIER=quarantine` | Drop, rather than list, uploaded chunks the classifier flags |
| `SAGE_ANSWER_CACHE` | `exact` (default), `off`, or the experimental `semantic` (gave near-miss questions the wrong answer at 0.95) |
| `SAGE_MODEL_*` | Move any role to another provider or a local model |
| `SAGE_PII_REDACTION`, `SAGE_STATE_RETENTION_DAYS`, `SAGE_ANSWER_CACHE_TTL_HOURS` | What is stored and for how long |

All settings: [docs/guide.md, Configuration](../guide.md#configuration).

## Monitoring and feedback

Every answer is written to a query log (verdict, risk, refusal reason, tokens, cost, cache tier, prompt version, trace id) and an audit log, with personal data masked; Langfuse traces each step. Users rate answers with 👍/👎 in the UI or `POST /v1/feedback`. `make report` lists the worst answers of the week. CI runs the deterministic gate on every PR, and a paired-bootstrap live eval runs on demand.

## Licence and data

Code: MIT. Eval set and demo policies: CC BY 4.0. Public benchmarks used in the evals keep their own licences and are downloaded, not redistributed.
