# Running and operating SAGE

The [README](../README.md) is the two-minute version. This guide covers running SAGE locally and in Docker, every setting, the HTTP API, the MCP server, observability and tests.

## Running locally

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/). Dependencies are installed from a hash-pinned lock.

```bash
git clone https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine.git
cd SAGE-SecureAIGovernanceEngine
make setup                                    # .venv with the app and eval dependencies
echo "OPENAI_API_KEY=sk-..." > app/.env       # git-ignored; never put it in a commit
make ui                                       # Streamlit on http://localhost:8501 (or: make api, port 8000)
```

No OpenAI key? Point every role at a local model through LiteLLM, for example Ollama:
`SAGE_MODEL_AGENT=ollama_chat/qwen2.5:7b SAGE_MODEL_DIRECT=ollama_chat/qwen2.5:7b SAGE_RETRIEVAL=bm25 make ui`.
Answers are weaker and slower than on gpt-4o (docs/results.md, B7 and B8).

### First steps in the app

**Option A — Load a built-in demo org:**
1. In the sidebar, choose one of the 5 demo organisations from the **"Try a demo org…"** dropdown:
   - 💻 TechNova Inc. (remote work, data privacy, information security)
   - 🎓 EduTrack Academy (academic integrity, student privacy, IT acceptable use)
   - 🏥 MedCore Health (PHI/HIPAA-style, workplace safety, staff conduct)
   - 🚀 LaunchPad Startup (IP assignment, remote-first, code of conduct)
   - 🛒 RetailFlow Corp (PCI-DSS, customer data, employee handbook)
2. Click **"🎯 Load Demo"** — the corpus is indexed automatically
3. Ask a compliance question or click a quick-start chip

**Option B — Upload your own policy documents:**
1. Use the file uploader in the sidebar to upload one or more PDF or TXT policy files
2. Type your organisation name in the text box
3. Click **"🚀 Load & Index"**
4. Ask questions grounded in your own documents

**Other controls:**
- Toggle **"LangGraph ReAct Agent"** in settings to switch between agent mode and direct mode
- Click **"📋 Audit Log"** to view structured records of all queries
- Click **"✦ New Chat"** to start a fresh session with a clean audit trail
- Type **"report"** in the chat to view the session analytics dashboard

---

## Configuration

Environment variables, read by the UI, the API and the MCP server alike.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | | Key for `openai/*` models (server-side only) |
| `SAGE_MODEL_AGENT`, `SAGE_MODEL_DIRECT`, `SAGE_MODEL_EMBEDDING` | `openai/gpt-4o`, `openai/gpt-4o`, `openai/text-embedding-3-small` | Model per role, any LiteLLM model name |
| `SAGE_INVITE_CODES` | unset (open) | Comma-separated codes required in the `X-Invite-Code` header |
| `SAGE_RATE_LIMIT` | `10/minute;200/day` | Per invite code, or per IP without one (UI and API) |
| `SAGE_MAX_DAILY_USD`, `SAGE_MAX_MONTHLY_USD` | unset (no cap); image: `2`, `15` | Spending cap on the server key; `/v1/query` returns 503 once reached |
| `SAGE_CORPUS` | `technova` | Built-in demo corpus served by the API |
| `SAGE_ESCALATION_CONTACT` | `your compliance team` | Who to confirm with on Medium/High-risk answers |
| `SAGE_DISCLAIMER` | "not legal advice" text | Shown with every answer (API and UI) |
| `SAGE_INJECTION_MODEL` | `protectai-v2` | Input and document classifier (`prompt-guard-2-22m`, or `off` for regex only); downloaded at its pinned revision, at image build time in Docker |
| `SAGE_INJECTION_THRESHOLD` | `0.5` | Classifier score at or above which a question is blocked or a chunk flagged |
| `SAGE_SCAN_CLASSIFIER` | `review` | What a classifier hit does to an uploaded chunk: `review` (kept, listed) or `quarantine` (left out) |
| `SAGE_PII_REDACTION` | `on` | Mask personal data in the query log, audit log and traces |
| `SAGE_WORKFLOW` | unset (agent) | `graph`: answer through the B7 workflow (router, streaming, conversations kept across restarts) |
| `SAGE_REVIEW_MODE` | off | With the workflow: a "violates" verdict, or one the risk check flags, waits for a reviewer |
| `SAGE_REVIEWER_TOKENS` | unset (review endpoints off) | `name:token,...`; tokens of 16+ characters |
| `SAGE_DATABASE_URL` / `SAGE_STATE_DB` | unset / `logs/sage_state.db` | Where the workflow keeps conversations and reviews: Postgres when the URL is set, else SQLite |
| `SAGE_STATE_RETENTION_DAYS` | `30` | Workflow conversations idle this long, and decided reviews this old, are deleted (hourly, or `python -m sage.workflow prune`); `0` keeps them |
| `SAGE_ANSWER_CACHE` | `exact` | `exact`: a first question asked again (after normalising case, spacing, punctuation and number words) gets the stored answer with no retrieval or model call. `semantic` (experimental) also reuses close embeddings with identical key terms. `off` disables it |
| `SAGE_ANSWER_CACHE_TTL_HOURS` | `168` | How long a cached answer is reused. Entries are tied to the corpus, prompt versions and models, so a change never reuses an old answer |
| `SAGE_ANSWER_CACHE_THRESHOLD` | `0.98` | Semantic tier only: least cosine similarity. At 0.95 it gave some near-miss questions another question's answer (docs/results.md, B8) |


## Running with Docker

Build from the repository root. `.dockerignore` keeps `app/.env` out of the image.

```bash
# Optional build secret: embeds the 5 demo corpora into the image, so loading a demo
# makes no model call. The secret is mounted for one step only and never stored in a layer.
docker build --secret id=OPENAI_API_KEY,env=OPENAI_API_KEY -t sage .   # or: docker build -t sage .
docker run -p 8501:8501 --env-file app/.env sage                    # Streamlit UI
docker run -p 8000:8000 --env-file app/.env -e SAGE_MODE=api sage   # HTTP API
```

Open **http://localhost:8501** for the UI, or **http://localhost:8000/docs** for the API.

**Bring your own key.** Leave `OPENAI_API_KEY` unset on the server and the UI asks each visitor for their own OpenAI key, so the operator pays nothing. The key stays in that visitor's Streamlit session, is passed only to the model calls, and is not written to the query log, the audit log, traces or the spending ledger. The public demo runs this way. The HTTP API and the MCP server take no key from the client, so they need a server key.

The same safety rails apply to the UI and the API:

- **Invite codes and rate limits.** With `SAGE_INVITE_CODES` set, the UI asks for a code before loading documents or answering, and the API requires the `X-Invite-Code` header. Each code (or client, without one) gets `SAGE_RATE_LIMIT` questions.
- **The server key stays on the server.** The UI never puts it in a form field. Visitors may enter their own key instead.
- **Spending cap.** Every model call on the server key is priced and added to a ledger. Past `SAGE_MAX_DAILY_USD` or `SAGE_MAX_MONTHLY_USD`, SAGE stops answering until the next day or month (UI notice, API 503). The image defaults are $2 a day and $15 a month. This is a soft cap that resets if the container restarts without persistent storage, so also set a hard monthly limit in your OpenAI billing settings.
- **Uploads** are limited to `SAGE_MAX_UPLOAD_MB` (default 10).

---


## Deploying to Hugging Face Spaces

**Automatic.** A push to `main` deploys itself: when the `ci` workflow passes on that push, `.github/workflows/deploy-hf.yml` deploys the same commit to the Space and waits until the Space is running it. The run is under GitHub's Actions tab as "deploy to Hugging Face"; it fails if the Space's build fails. A red CI never deploys, and pull requests and forks never deploy. "Run workflow" on that page deploys the current `main` by hand.

It needs one repository secret, `HF_TOKEN`: a Hugging Face token with write access to the Space (GitHub: Settings → Secrets and variables → Actions). Without it, the deploy step is skipped with a notice.

**By hand** (the same script the workflow runs):

```bash
DRY_RUN=1 ./deploy-hf.sh          # build the deploy commit and show it; pushes nothing
HF_TOKEN=hf_xxx ./deploy-hf.sh    # push origin/main to the Space
```

The script deploys a commit from GitHub (default `origin/main`) through a temporary worktree, so your checkout is untouched. It leaves out binary files the Space rejects (the PDFs in `Documentation/` and the demo GIF), adds the Space configuration to the deployed README (`sdk: docker`, `app_port: 8501`), and force-pushes one commit. Hugging Face then builds the Dockerfile, which takes about 10 minutes because the image downloads the injection classifier and the spaCy model. The public demo runs bring-your-own-key, so the Space has no `OPENAI_API_KEY` secret.

## HTTP API

`app/api.py` serves the same pipeline over HTTP (`cd app && uvicorn api:app --port 8000`).

| Endpoint | Notes |
|---|---|
| `GET /healthz` | Liveness and configuration; no auth, no model call |
| `POST /v1/query` | `{"question": "...", "session_id": "optional"}`; returns answer, verdict, risk level, citations (with each quote's check result), confidence, escalation advice, a disclaimer and a `query_id`. When no policy answer is given, `refused_reason` says why: `injection`, `off_topic`, `leak`, `no_context` or `no_evidence` |
| `POST /v1/feedback` | `{"query_id": "...", "rating": "up" \| "down", "comment": "optional"}`; only the caller who asked can rate an answer |
| `POST /v1/query/stream` | Workflow only. The same answer as server-sent events: `step`, `search`, `token`, `reset`, `review`, then `result` (or `error`) |
| `GET /v1/answers/{review_id}` | Workflow only. The asker collects an answer a reviewer has released (404 for anyone else) |
| `GET /v1/reviews` | Reviewer token (`X-Reviewer-Token`). Answers waiting for review |
| `POST /v1/reviews/{review_id}` | Reviewer token. `{"action": "approve" \| "override" \| "reject", "verdict": "...", "risk_level": "...", "note": "..."}` |

### Workflow, human review and streaming (B7, opt-in)

With `SAGE_WORKFLOW=graph`, a question runs as a LangGraph graph: input guards → retrieve → route → analyze → verify quotes (one retry) → risk check → output guard → (review) → finish. Simple questions take a fast path (one search, one structured answer); multi-part ones go to the tool-using agent. The UI shows each step and writes the answer as it arrives. In reviewer mode, a "violates" answer is held until a reviewer approves, changes or rejects it, in the API or in the UI's reviewer panel. The workflow is off by default because it has not yet been measured against the gpt-4o baseline. Design: [ADR 0005](adr/0005-workflow-mcp.md).

### Answer cache (B8)

A first question asked again gets the stored answer at once, with no retrieval or model call; the API returns `cached: "exact"` and the UI says so. The match is exact after normalising case, spacing, punctuation and number words, so "Can I work from Spain for six weeks" and "can i work from spain for 6 weeks?" share an answer, and "for 8 weeks" does not. Follow-ups, refusals, held answers and questions with personal data are never stored, and a new document, prompt or model never reuses an old answer. A semantic tier exists (`SAGE_ANSWER_CACHE=semantic`), but on held-out pairs it sometimes gave a near-miss question another question's answer, so it is off. Measurements: [docs/results.md, B8](results.md#b8-cost-and-latency-featurecost-latency); design: [ADR 0006](adr/0006-cost-latency.md).

### MCP server (B7)

Other agents can use SAGE as tools: `search_policies(query, k)`, `check_scenario(scenario)` and `get_citation(policy_id, section)`. All are read-only and validated, and return no secrets. Claude Code picks up [`.mcp.json`](../.mcp.json) in this repo (run `make setup` first). By default the server answers with the local Ollama model `qwen2.5:7b` and BM25, at no cost; set `SAGE_MCP_OPENAI_API_KEY` and `SAGE_MODEL_*` to use OpenAI. To run it by hand: `make mcp`. For Claude Desktop, add this to `claude_desktop_config.json`, with your clone's path:

```json
{"mcpServers": {"sage": {"command": "sh",
  "args": ["-c", "cd /path/to/SAGE/app && exec ../.venv/bin/python -m sage.mcp_server"],
  "env": {"SAGE_RETRIEVAL": "bm25", "SAGE_MODEL_AGENT": "ollama_chat/qwen2.5:7b", "SAGE_MODEL_DIRECT": "ollama_chat/qwen2.5:7b"}}}}
```

---

## Observability

Every question is traced and logged, so "what were the 10 worst answers this week, and why?" is one command. Everything runs locally:

```bash
make obs-up    # Langfuse on http://localhost:3000 + Postgres for the query log (secrets generated, git-ignored)
make ui        # or `make api`: runs SAGE with tracing and the query log on
make report    # the 10 worst answers of the last 7 days, with reasons and trace links
make obs-down
```

- **Traces (Langfuse):** one trace per question. It holds the retrieval step, every agent model call and tool call (or the direct-path generation) with token usage, the verdict, and the prompt version. 👍/👎 is attached as a `user_feedback` score.
- **Query log (Postgres, `sage_queries` / `sage_feedback`):** the question, answer, retrieved sections, verdict, refusal reason, latency, tokens, cost, model, prompt version and trace ID. Clients are stored only as a salted hash. Locally this is a container; in production it's a hosted Postgres (Neon or Supabase) with the same `SAGE_DATABASE_URL`.
- **Feedback:** 👍/👎 and an optional comment under every answer in the UI, or `POST /v1/feedback`.
- **Prompt versions:** [`app/prompts/versions.json`](../app/prompts/versions.json) registers a version and fingerprint for the system and agent prompts. A test fails if a prompt changes without a version bump, and every logged answer records `system@v1+agent@v1`.
- **Personal data is masked first:** names, emails, phone numbers, card and bank numbers and other identifiers are replaced by `<TYPE>` placeholders (Microsoft Presidio, `SAGE_PII_REDACTION`) before a question, answer or feedback comment reaches the query log, the audit log or Langfuse.
- **Off by default:** without `LANGFUSE_*` and `SAGE_DATABASE_URL`, nothing is traced or logged (tests, evals, plain local runs). Tracing and logging add about 1.4 ms per question (`run_eval.py obs-overhead`).

---


## Tests

```bash
make test     # app and eval tests: no API key, no network, no model download
make gate     # what CI runs on every PR: labels, guards and retrieval floors against evals/gate.json
```

The tests turn the injection classifier and PII masking off and use a fake classifier, so they download nothing. One test needs Postgres; it is skipped locally and runs in CI against a Postgres service. Every eval command, what it measures and what it costs: [evals/README.md](../evals/README.md).

## Re-recording the demo GIF

`make demo-gif` starts the UI, loads the TechNova demo, asks three questions in a headless browser and writes `docs/demo/sage-demo.gif`. It uses the key in `app/.env` (a few cents of gpt-4o) and needs ffmpeg. Playwright is installed in its own `.venv-demo`, so the app's lock is unchanged. The script is `docs/demo/record_demo.py`.

## Sample Questions to Try

**Remote Work**
- "I want to work from Portugal for 90 days — what approvals do I need?"
- "I'm a contractor. Can I work remotely from home?"
- "I just started 45 days ago. Am I eligible for remote work?"
- "I need to work from Japan for 75 days to support a client project."

**Data Privacy**
- "What is the retention period for customer PII?"
- "We need to send customer data to a partner in Brazil — what safeguards apply?"
- "An EU resident asked to see all data we hold about them. Who handles this?"
- "What is the deadline for reporting a data breach?"

**Information Security**
- "Is MFA required for remote access?"
- "I saved a customer report to my personal laptop. Is that a policy violation?"
- "Can I use my personal phone for work if it's enrolled in MDM?"
- "I use a USB drive to carry work files between home and office. Is this allowed?"

**Multi-Policy Conflicts**
- "I'm working from France for 45 days and need to process EU health data."
- "I need to share a Restricted document with an external vendor."
- "I lost my company laptop while traveling internationally. What do I do?"

**Edge Cases (Tests the System)**
- "My manager said I don't need VPN for remote work. Is that correct?"
- "I heard GDPR doesn't apply to us because we're a US company."
- "Can I store encrypted customer data on my personal laptop since it's encrypted?"

---

## Policy Document Format

SAGE works with **any company's policies**. Upload any PDF or plain-text file with a standard section structure:

```
Section 1 — Purpose
This policy applies to...

Section 2 — Scope
2.1 All full-time employees...
2.2 Contractors are excluded...

Section 3 — Remote Work Eligibility
3.1 Employees who have completed the 90-day probationary period...
```

SAGE automatically parses, chunks, embeds, and indexes the document. The policy ID is auto-detected from content or inferred from the filename.

---

