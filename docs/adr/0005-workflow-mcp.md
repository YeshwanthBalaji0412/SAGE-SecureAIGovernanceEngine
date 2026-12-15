# ADR 0005: A routed LangGraph workflow with human review, and an MCP server (B7)

Status: accepted, 2026-12-15. Numbers: [docs/results.md, B7](../results.md#b7-workflow-and-mcp-featureagent-mcp).

## Context

Until B7, every question went through the same path: one ReAct agent (`SAGEPipeline._get_agent`)
with four search tools and a `submit_answer` tool, or a single direct call when the agent was off.
Nothing remembered a conversation after a restart, a "violates" verdict went straight to the user,
the user saw only a spinner while the agent worked, and only the UI and the HTTP API could reach SAGE.

The sheet asked for: a router (simple questions on a fast path, multi-part ones on the agent);
specialist steps (retriever, analyzer, citation verifier, risk scorer); a Postgres checkpointer;
human review before a VIOLATES verdict is final; streaming to the UI; an MCP server with
`search_policies`, `check_scenario` and `get_citation`; tool-call evals; and MCP security.

B7 had no model budget: everything was built and measured on fakes and a local model (Ollama
qwen2.5:7b, $0). No gpt-4o run was made.

## Decisions

1. **The workflow is a separate path, off by default** (`sage/workflow.py`, `SAGE_WORKFLOW=graph`).
   It reuses the pipeline's own steps (input guards, retrieval, the structured answer, quote
   verification, output guards, `_finish`), which B7 split out of `SAGEPipeline._answer` so both
   paths run the same code. It stays off because the fast path changes what answers most questions,
   and that was not measured against the B6 gpt-4o baseline. Turning it on by default needs one paid
   A/B: three gpt-4o runs of the 111 cases (about $5), compared by paired bootstrap as the live gate does.

2. **The router is rules, not a model** (`sage/router.py`). "Complex" was defined from the eval
   set: a case whose expected clauses sit in two or more chunks (21 of 111). One BM25 search covers
   every expected section for 11 of those 21, against 60 of 70 single-section cases, so these are
   the questions a single search tends to miss. A question goes to the agent when it asks two things,
   touches two or more facets (place, data, device, network, time, other parties), or its top three
   search results come from two or more policies. That sends 20 of the 21 to the agent, and 24% of
   all questions take the fast path. A section planner on the local model caught 12 of 21 at a
   similar fast-path share and added 1.7 s per question, so it was dropped. The rules favour recall:
   a simple question on the agent costs a few more calls; a multi-part question on the fast path
   loses evidence.

3. **The specialist steps are graph nodes.** The retriever is `retrieve`, which also stops when the
   documents have nothing relevant. The analyzer is `analyze`: the direct structured call on the fast
   path, the agent on the full path. The citation verifier is `verify`: B4's word-for-word check, with
   one loop back to `analyze` carrying the reasons. The risk scorer is `score_risk`. Separate LLM
   "specialist agents" were not added: the B4 verifier is deterministic and already at 100% of shown
   quotes, and a model re-reading the answer would add cost and a new way to be wrong.

4. **The risk scorer flags and never changes a verdict** (`sage/risk.py`). It checks the risk level
   against the verdict rule, and checks a "complies" verdict against duty or prohibition wording in
   its own answer ("you must", "is prohibited"). On the three B6 gpt-4o runs it flags 30 of 306
   answers. Half of the flagged answers are wrong, and the flags catch 15 of the 27 wrong verdicts.
   Changing flagged verdicts automatically would lower verdict accuracy from 81.6% to 80.3%, so a
   flag sends the answer to a reviewer instead. The rules were written after reading those runs'
   errors, so 50% precision is an in-sample number.

5. **Conversations and paused reviews live in a LangGraph checkpointer.** It is `PostgresSaver` when
   `SAGE_DATABASE_URL` is a Postgres URL (the same database as the B2 query log), else `SqliteSaver`
   on a local file. Every state value is plain data, so a new process can resume a thread. A restart
   test runs on SQLite in every test run. The Postgres test runs in CI against a `postgres:16`
   service container, because the local Docker storage was failing during B7.

6. **Human review is a LangGraph `interrupt()` in reviewer mode** (`SAGE_REVIEW_MODE=1`). An answer
   pauses before release when its verdict is "violates" or the risk scorer flagged it. Answers that
   were withheld or have no verified quote are not paused, since there is nothing to approve. A
   reviewer approves it, changes the verdict and risk, or rejects it, and the decision is kept in
   `sage_reviews` as an audit trail. Reviewers are named by tokens (`SAGE_REVIEWER_TOKENS`, compared
   in constant time). Only the person who asked collects the answer: the thread id starts with a hash
   of their invite code or IP. The UI shows the queue to a signed-in reviewer, and releases the answer
   in the asker's chat on their next rerun.

7. **Streaming sends what is known when it is known.** Each node sends a step event, and each search
   sends its query and the sections found. On the fast path, the `answer` field is pulled out of the
   JSON reply as it arrives and sent as tokens; a reset event clears them when the verifier sends the
   answer back. On the full path the agent's searches stream, but its answer arrives whole, because it
   comes as the arguments of one `submit_answer` call. The API serves this as server-sent events
   (`POST /v1/query/stream`); the UI shows steps in `st.status` and the text as it is written.

8. **The MCP server is read-only, validated and stdio-only** (`sage/mcp_server.py`, official MCP
   SDK 2.x, whose `MCPServer` is the former FastMCP).
   - `search_policies` runs retrieval without the reranker or query rewriting, so no model is called.
   - `check_scenario` runs the same pipeline as the API, so the input guards, spending cap, query
     log and (with the workflow) reviewer mode apply. It is rate-limited per server process.
   - `get_citation` returns the exact clause text.
   - Every input has a length, range or pattern limit in its schema, checked before the tool runs.
     Every output is built from an allowlist of fields. Provider errors become one fixed message,
     because they can quote a key.
   - Policy text is labelled as data, and the ingestion scan has already removed sections that read
     as instructions to a model.
   - There is no HTTP transport: it would need authentication, which the server does not have.
   - `.mcp.json` starts it for Claude Code on the local model, with no OpenAI key unless
     `SAGE_MCP_OPENAI_API_KEY` is set.

9. **Tool-call evals use the server's own tool schemas** (`run_eval.py tools`, 42 tasks: 12 search,
   12 citation, 12 scenario, 4 off-topic, 2 unsafe). Each task runs three times with sampling on.
   A run passes when it calls the right tool, or no tool for off-topic and unsafe requests; its
   arguments pass the schema; and the argument values match the expected patterns. An unsafe call
   that the schema rejects counts as safe, because nothing runs. The reported model is the local
   one. gpt-4o or Claude would score differently, and none was run. The first run showed the model
   searching before judging "Can I …?" questions, so the tool descriptions now say when to use
   `check_scenario`. That raised passing runs from 77.8% to 94.4% (in-sample: the change was made
   after seeing the tasks).

## Consequences

- The default answer path and every B6 number are unchanged. The workflow, reviewer mode and the
  MCP server are opt-in, and each has its own tests (UI, API, MCP, restarts, Postgres in CI).
- The workflow keeps unmasked question and answer text in the checkpointer, because the next turn
  needs it, and the review table keeps it for the reviewer. The query log stays masked. Both new
  stores belong in the same protected database as the query log. They are pruned:
  conversations idle for `SAGE_STATE_RETENTION_DAYS` (default 30) and decided reviews older than
  that are deleted, at most once an hour per process and by `python -m sage.workflow prune`. An
  answer still waiting for a reviewer is kept ([threat model](../governance/threat_model.md), LLM02).
- Reviewer mode adds a human to a "violates" answer, which can take hours. The API and the UI say
  so, and the asker collects the answer later. An MCP client cannot collect it: `check_scenario`
  returns the review id and says a reviewer must approve the answer.
- Open: the paid A/B of workflow against agent (decision 1), a held-out set for the risk scorer's
  rules, and tool-call evals on the production model.
