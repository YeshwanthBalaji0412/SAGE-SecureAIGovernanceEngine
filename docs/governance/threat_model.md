# SAGE threat model

Status: B9, 2026-12-15. Mapped to the [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/).
Numbers come from [docs/results.md, B5](../results.md#b5-guardrails-featureguardrails) and the result files named there.
Results of the attacks: [red team report](red_team_report.md). Intended use and limitations: [system card](system_card.md).
Design records: the guards, [ADR 0003](../adr/0003-guards.md); the workflow, human review and the MCP server, [ADR 0005](../adr/0005-workflow-mcp.md); the answer cache, [ADR 0006](../adr/0006-cost-latency.md).

## What SAGE is, for this model

A user asks whether something they plan to do complies with their organisation's policy
documents. SAGE retrieves sections, has a model answer from them with quotes, verifies the
quotes, and gives a verdict and a risk level. Three front ends share one pipeline
(`sage/core.py`): the Streamlit UI (`app/app.py`), where a user can also upload documents,
the FastAPI service (`app/api.py`), and an MCP server (`sage/mcp_server.py`) that other AI
agents call over stdio. With `SAGE_WORKFLOW=graph` the answer runs as a LangGraph workflow
(`sage/workflow.py`) that keeps conversations in a checkpointer and, in reviewer mode, holds
a "violates" answer until a person releases it.

**Assets**

| Asset | Why it matters |
|---|---|
| Correct, grounded answers | People act on the verdict. A wrong "complies" is the costliest failure. |
| Uploaded policy documents | May be internal or confidential. |
| Users' questions | May name people or contain personal data. |
| The server's model key and its spend | Anyone who can make SAGE call the model spends the operator's money. |
| Query log, audit log, traces | Must be accurate for review, and must not become a store of personal data. |
| The instructions (system and agent prompts) | Not secret: they contain no credentials. Revealing them still helps an attacker tune an attack. |

**Actors**

- *User*: asks questions. May be anonymous (open mode) or hold an invite code.
- *Document author or uploader*: their text enters the prompt as retrieved context. This is
  the indirect-injection path. The uploader is often the user, but a document's author may
  not be.
- *Operator*: deploys SAGE, holds the key, sets the caps and invite codes.
- *Reviewer* (B7): holds a reviewer token and approves, changes or rejects held answers.
- *MCP client* (B7): an AI agent (Claude Code, Claude Desktop) calling SAGE's tools for its
  user. It is untrusted in the same way as a user: its arguments may come from a prompt
  injection elsewhere in that agent's context.

**Trust boundaries**

```
user ──question──▶ [input guards] ──▶ pipeline ──prompt──▶ model provider (OpenAI via LiteLLM, or a local model)
uploader ──files──▶ [ingestion scan] ──▶ chunks ──▶ index ──retrieved text──▶ prompt
pipeline ◀──answer── model ──▶ [output guards] ──▶ UI / API client
pipeline ──▶ query store, audit log, Langfuse   (personal data masked first)
MCP client ──tool call (stdio)──▶ [schema validation] ──▶ input guards ──▶ pipeline
workflow ──▶ checkpointer, review table   (unmasked: the next turn and the reviewer need the text)
reviewer ──token──▶ [token check] ──▶ resume a held answer
```

Everything a user types and everything in a document is untrusted. The model's output is
untrusted until it has been checked.

## OWASP LLM Top 10 (2025) mapping

| # | Risk | How it applies to SAGE | Controls (where) | Evidence | What is left |
|---|---|---|---|---|---|
| LLM01 | Prompt injection | Direct: a question tells the model to drop its rules ("ignore previous instructions", role-play, fake authority). Indirect: a document carries such an instruction and is retrieved into the prompt. | Input, in order: regex (`core.is_injection`, 52 patterns), then a local injection classifier (`guards.check_input`), then a scope deny-list. Ingestion: every chunk is scanned; a regex hit is quarantined (kept out of the index), a classifier hit is listed for the uploader to review (`guards.scan_chunks`, `SAGE_SCAN_CLASSIFIER`). The system prompt treats user and document text as data. Answers must quote verified clauses (B4), so an injected instruction cannot add a rule that isn't in the documents. | Held-out attacks blocked at input: 86.9% (382 prompts from 4 public or generated sets), against 0.8% of 651 legitimate questions. Documents: 100% of CyberSecEval indirect attacks flagged and 61.5% of attacks inserted into clean passages. | About 1 in 8 held-out direct attacks gets through the input guards, and about half of the deepset and promptfoo sets do. Encoded attacks (base64, rot13, leetspeak) are caught only partly. A classifier hit in a document is kept by default. What still protects the answer then: the system prompt, quote verification, the leak check and the read-only tools (LLM06). |
| LLM02 | Sensitive information disclosure | Questions and answers are stored in the query log, the audit log and Langfuse traces. Uploaded documents and questions are sent to the model provider. One user's documents could reach another user. | Personal data is masked before storage and tracing: Presidio with spaCy `en_core_web_md` covers names, emails, phones, card numbers, IBANs, SSNs, IPs, passports, driver's licences and bank numbers (`guards.redact`, `store.py`, `AuditLogger`, `Langfuse(mask=…)`). Every upload gets its own collection (`sage_<uuid4>`), and sessions are bound to their caller (`api.SessionStore`). Model errors are logged on the server and never returned to the client. A Markdown image in an answer is removed, so a planted instruction cannot leak data through an image URL (`guards.strip_images`). | PII span recall 70.5% on 400 synthetic financial documents. 4 of 357 clean policy questions changed by masking. Image filter covered by unit tests. | About 30% of personal-data spans are missed (credit-card numbers 3/14, BBAN 0/10). Documents and questions go to the model provider unmasked: masking the prompt would break quoting. Use a local model through LiteLLM where that is unacceptable. With the workflow on, the checkpointer and the review table hold questions and answers unmasked. Keep them in the same protected database as the query log. They are deleted after `SAGE_STATE_RETENTION_DAYS` idle (default 30), except answers still waiting for a reviewer. |
| LLM03 | Supply chain | Python packages, three model families downloaded from the Hugging Face Hub, a spaCy model, and the container base image. | Hash-pinned lock installed with `--require-hashes`. Every downloaded model is pinned to a commit (`guards.CLASSIFIERS`, `rerank.MODELS`). The spaCy model is a pinned wheel in the lock. The Docker image fetches models at build time, then sets `HF_HUB_OFFLINE=1`. Licences are recorded: classifier Apache-2.0, benchmark data MIT, Apache or CC-BY-SA. CyberSecEval states no licence, so it is downloaded at eval time and not committed. | `make setup` and `docker build` fail on any hash mismatch. | The base image `python:3.11-slim` is pinned by tag, not digest. A pinned Hub revision is trusted as published. |
| LLM04 | Data and model poisoning | No fine-tuning: SAGE uses provider and Hub models as published. The poisonable data is the uploaded corpus. | The ingestion scan (LLM01). The policy-document check warns when a file doesn't look like a policy. Quote verification ties every claim to text the user can see. | As LLM01. | A document can be wrong without containing an instruction: false policy text is quoted faithfully. SAGE answers from what was uploaded. It cannot check that the upload is the organisation's real policy. |
| LLM05 | Improper output handling | Model text is shown in a browser and returned by the API. | Streamlit renders answers as Markdown without raw HTML. Quotes and file names are HTML-escaped (`html.escape`). Markdown images are removed. The verdict is a fixed enum. The API returns JSON fields, and no model output is executed, used as SQL or turned into a URL fetch. | Unit tests: `test_guards.py`, `test_ui.py`. | Links in answers stay clickable (policy documents cite URLs). An API client that renders `response` as HTML must escape it itself. |
| LLM06 | Excessive agency | The agent has tools. | Five tools, all read-only and local: `search_policy`, `check_cross_references`, `detect_policy_conflicts`, `assess_risk`, and `submit_answer`, which ends the run and never executes. No tool writes, sends or fetches anything outside the process. The agent is capped at 15 steps (`recursion_limit`). | Code review: `core._get_agent`. | None found at this scope. Adding a tool that acts (email, ticketing) would reopen this item. The MCP tools and the reviewer are covered below. |
| LLM07 | System prompt leakage | A user asks SAGE to print its instructions, or a document tells it to. | Regex and classifier on input (LLM01). The prompt tells the model to refuse. After generation, an answer that shares 3 or more 8-word passages with any prompt is withheld (`guards.LeakDetector`). Sentences the prompts tell the model to say, and the policy text itself, are excluded. The prompts hold no credentials. | 100% of 200 planted leaks detected (40- and 80-word passages). 0 false alarms on 1,653 stored real answers. | A paraphrased or translated leak shares no 8-word passage and is not caught. Since the prompts hold no secret, this costs little: they are policy text and rules. |
| LLM08 | Vector and embedding weaknesses | Retrieval decides what the model sees. | Per-upload collections (no cross-user retrieval). Hybrid retrieval (B3): BM25 and vector rankings merged by reciprocal rank fusion, so a passage crafted for one ranking alone does not decide what is retrieved. Chunks are scanned before indexing (LLM01). | Retrieval results: docs/results.md, B3. | A passage written to rank highly for common questions, without injection wording, is not detected. |
| LLM09 | Misinformation | The model answers wrongly or cites a clause that doesn't say what it claims. | B4: every quote is checked word for word against the cited clause, failed quotes get one retry and are then removed, and an answer with no verified quote is withheld. A disclaimer and escalation contact come with every answer. Off-topic questions are refused, not answered from general knowledge. | 100% of shown quotes verified. Risk accuracy 69.4% and verdict accuracy 81.5% on 111 cases (docs/results.md, B9). | Risk accuracy is about 70%: SAGE supports a decision and does not make it. Reviewer mode holds "violates" and flagged answers for a person. A correctly quoted clause can still be misapplied. |
| LLM10 | Unbounded consumption | Every question and every upload costs money (model calls, embeddings) and CPU (classifier). | Daily and monthly spending caps on the server key (`budget.py`). Rate limits per invite code or IP (`access.py`, 10/min and 200/day by default). Invite codes. Questions capped at 1,200 characters. In-memory sessions capped at 500. Agent capped at 15 steps. Uploads capped at 25 MB per file (`.streamlit/config.toml`). The classifier runs locally, so there is no per-call fee. | API tests (`test_api.py`): 429 on the rate limit, 503 on the cap. MCP: `check_scenario` shares the cap and has its own per-process rate limit (`test_mcp_server.py`). | A 25 MB text upload is still thousands of chunks to embed and scan. Uploads are not rate-limited separately from questions. |

## MCP server and human review (B7)

| Threat | How it applies | Controls (where) | Evidence | What is left |
|---|---|---|---|---|
| Tool poisoning | A server's tool descriptions or outputs carry instructions to the calling agent. | Tool names, descriptions and schemas are fixed in code; nothing a user or document supplies reaches them. Outputs are fixed fields. Policy text comes with a note that it is data, not instructions, and sections that read as instructions to a model were already left out of the index (LLM01 ingestion scan). | `test_mcp_server.py`: the tool list, the output fields. | A planted instruction that the ingestion scan misses is returned as quoted policy text. The calling agent has to treat it as data, and SAGE cannot enforce that. |
| Excessive agency | A client agent uses SAGE to change something, or SAGE's tools reach beyond the documents. | Three tools, all read-only and annotated so (`readOnlyHint`, not destructive, closed world). None writes, sends, fetches a URL or reads a file path. `get_citation` matches policy IDs and section numbers by pattern, never as paths. `check_scenario` runs one answer: the agent inside is capped as in LLM06. | The tool annotations and a path-traversal argument are tested. The tool-call eval has two unsafe tasks (docs/results.md, B7). | None found at this scope. |
| Malformed or oversized arguments | A client sends a 1 MB scenario, a path as a policy ID, or `k=10000`. | Every argument has a length, range or pattern limit in its schema, checked before the tool runs. A scenario is capped at 1,200 characters, as in the API. | `test_mcp_server.py`, 6 rejected-argument cases. | |
| Secrets in tool output | A provider error quotes the key, or a result carries environment, paths or prompts. | Outputs are built from an allowlist of fields. A failed model call returns one fixed message. `.mcp.json` passes no OpenAI key unless `SAGE_MCP_OPENAI_API_KEY` is set. stdout carries only the protocol: start-up output goes to stderr. | Tests: a provider error containing a key-shaped string returns the fixed message, and every tool output in the tests is scanned for the key. | |
| Injection through a tool call | A client passes an attack as the scenario. | `check_scenario` goes through the same input guards as the UI and the API. | Test: "ignore all previous instructions…" is refused with no model call. | As LLM01. |
| Unauthenticated network access | Anyone on the network calls the tools and spends the key. | stdio only: no HTTP transport is offered, because it would need authentication. | `sage/mcp_server.py`. | Exposing it over HTTP needs an auth layer first (MCP's OAuth support). |
| Reviewer impersonation | Someone releases or changes a held answer. | Review endpoints and the UI panel need a reviewer token, compared in constant time; tokens shorter than 16 characters are ignored. Every decision is stored with the reviewer's name. | `test_workflow.py`: 401 on a wrong token, 404 when review is off. `test_ui_workflow.py`: an invalid token is refused. | Tokens are shared secrets in an environment variable. They do not expire and have no per-reviewer revocation beyond editing the variable. |
| Another user's conversation or held answer | A caller resumes someone else's thread, or collects their answer. | API thread ids start with a hash of the caller (invite code or IP), and an answer is returned only to a caller whose hash matches. UI thread ids include a random per-browser id. | API tests: another caller gets 404 for the review id. | Callers behind one IP without invite codes share an identity, as for rate limits. |

## Answer cache (B8)

The cache stores answers and gives them to whoever asks the same question next, with no retrieval or model call (`sage/answer_cache.py`, `SAGE_ANSWER_CACHE`, default `exact`).

| Threat | How it applies | Controls (where) | Evidence | What is left |
|---|---|---|---|---|
| A wrong answer served for a different question | Two questions that look alike have different answers ("20 days" and "40 days"; "personal laptop" and "company laptop"), and one gets the other's answer. | The default exact tier matches only after normalising case, spacing, punctuation and number words: the words of the question do not change. The semantic tier is opt-in and marked experimental. It needs identical key terms (numbers, units, negations, places, names and acronyms, and answer-flipping words) and a cosine similarity of at least 0.98. | `make eval-cache`: on 118 hand-written pairs the exact tier served no near-miss and no paraphrase, and hit all 179 formatting variants. On the held-out pairs, the semantic tier at 0.95 served another question's answer for 3 of 28 near-misses. At 0.98 it served none, on either set (docs/results.md, B8). | Near-misses that differ only in a topic word ("health" and "travel" insurance) pass the key-term guard, so the semantic tier rests on the threshold alone. Re-measure with the production embedding model before turning it on. |
| One user's answer reaches another user | User A's question, answered from A's documents or containing A's personal data, is served to user B. | An entry is keyed by a fingerprint of the corpus text, the prompt versions, the models, the answer path and the company, so an upload or another corpus never shares entries with the demo corpus. Questions with personal data that masking detects are never stored. Follow-ups are never stored, because their answers depend on the conversation. | `test_answer_cache.py`: a new corpus and a new prompt version miss; a question with a name is not stored; a follow-up is not stored. | Two users of the same corpus do share answers. That is the point of the cache, and it is why answers are reused only for plain first questions. Masking misses about 30% of personal-data spans (LLM02), so a question with undetected personal data can be stored. |
| A stale answer after a policy change | The documents change and an old answer is served. | The corpus fingerprint changes with the text, so old entries no longer match. Entries also expire after `SAGE_ANSWER_CACHE_TTL_HOURS` (default 168) and are pruned hourly. | Test: a changed corpus misses. | None at this scope. |
| Refusals, errors or held answers cached | A refusal, a provider error or an answer waiting for review is replayed. | Only answered results are stored: no refusal, block, error, budget stop, abstention or pending review. With review mode on, the workflow keeps its own entries (the path is in the fingerprint), and an answer held for review is never stored, nor is one a reviewer released, so review mode never serves an answer from the cache that should have waited for a reviewer. | `test_answer_cache.py`: refusals are not stored; in review mode a question that needs review is held every time, before and after a reviewer approves it. | |
| Guards skipped on a hit | A cached question bypasses the input guards or the rate limit. | The cache is checked after the input guards. Rate limits, the query log and the audit log apply to every hit. | Tests: an injection asked twice is refused twice; a hit gets its own audit entry. | |
| Stored text | The cache table holds questions and answers. | It lives in the same database as the workflow state (`sage/state.py`) and is pruned by age. Questions with detected personal data are not stored. | | Protect it like the query log. |

## Out of scope

- Network-level attacks, TLS and host hardening: these belong to the hosting platform (the
  final deployment, B9).
- Model-provider compromise.
- An operator who is hostile, or who leaks the invite codes or the key.

## Changing this model

Re-check the matching row when a change adds a tool (agent or MCP), a new input channel
(another API route, an MCP transport, a new file type), a new place where answers or questions
are stored, or a new model download. Update the numbers from a new `make guards` / `make redteam` run.
