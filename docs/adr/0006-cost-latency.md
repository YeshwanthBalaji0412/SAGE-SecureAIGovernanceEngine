# ADR 0006: An exact answer cache, counted prompt caching, and no async retrieval (B8)

Status: accepted, 2026-12-15. Numbers: [docs/results.md, B8](../results.md#b8-cost-and-latency-featurecost-latency).

## Context

The B6 baseline (gpt-4o, agent path) costs $0.0153 per question over all 111 cases, or $0.0166 per
answered question, with p50 5.0 s and p95 8.0 s. Input tokens are about 80% of that cost.

The sheet asked for:
- model routing (a cheap model for rewriting, routing and judging; the strong model only for verdicts);
- prompt caching for the long static system prompt;
- a semantic cache for repeated questions;
- async retrieval calls;
- cost per query and p95 latency, before and after.

B8 had no model budget. Everything was measured without a model, on local Ollama models
(`qwen2.5:7b`, `nomic-embed-text`), or estimated from the prompts the pipeline builds, counted with
the gpt-4o tokenizer. No gpt-4o run was made.

## Decisions

1. **The answer cache is exact by default; the semantic tier is opt-in and experimental**
   (`sage/answer_cache.py`, `SAGE_ANSWER_CACHE=exact`).
   - **The exact tier.** It matches a question after normalising case, spacing, punctuation and
     number words, so the words of the question never change. It hit 179 of 179 formatting variants
     and served none of 118 hand-written paraphrases or near-misses.
   - **Why the semantic tier is not the default.** Embeddings place near-misses as close to their
     base question as paraphrases: "20 days" and "40 days", "personal" and "company" laptop. The
     local model even gives identical vectors to "California" and "Canada" in an otherwise identical
     question.
   - **The key-term guard.** Numbers, units, negations, places, names, acronyms and answer-flipping
     words must match exactly. It removes most wrong answers, but on pairs written after its last fix
     it still let 3 of 28 near-misses through at 0.95: a topic word ("health" or "travel"
     insurance), a hyphenated word, and an "instead of".
   - **For a compliance answer, a wrong reuse is worse than a missed one.** So the semantic default
     threshold is 0.98 (no wrong answers on either set, about one paraphrase in five reused). Turning
     the tier on is left to an operator who has re-measured it with the production embedding model.

2. **What may be cached.** Only a plain answer to a first question is stored: no follow-up (its
   answer depends on the conversation), no refusal, block, error, budget stop, abstention or answer
   held for review, and no question in which masking finds personal data.
   - **Entries are keyed by a fingerprint** of the corpus text, the prompt versions, the agent and
     direct models, the answer format, the retrieval settings, the answer path and the company. So an
     upload, a prompt change or a model change never reuses an old answer, and the workflow in review
     mode keeps its own entries.
   - **Every hit still goes through the checks.** It passes the input guards and rate limits, gets its
     own audit and query-log entry (`cache_tier`), and is pruned after a week
     (`SAGE_ANSWER_CACHE_TTL_HOURS`).
   - **Where it lives.** The cache shares the database of the workflow state (`sage/state.py`),
     because a second store (Redis) would be one more service to run for a feature whose hit rate in
     use is unknown.

3. **Prompt caching: count it, mark it, and lay prompts out for it.** OpenAI caches the start of any
   prompt of 1,024 tokens or more without being asked, so B8 does not turn caching on.
   - **What B8 does instead.** It reads `cached_tokens` from every response and prices them at the
     cached rate (`llm.cost_usd`). It adds Anthropic's explicit cache mark to the system message
     (`llm.cache_marked`), and moves the direct prompt's answer schema in front of the retrieved
     sections (system v3) so the part shared by every question is longer.
   - **The estimate.** B6's cost priced every input token at the full rate. The simulated cache puts
     the agent's cost at about $0.011 to $0.012 per answered question instead of $0.0166. This rests
     on qwen's call pattern, so it leans optimistic, and the next paid run will report billed cached
     tokens.
   - **The layout change is small** (+256 cached tokens per direct call). It is kept because it costs
     nothing and helps any provider that caches prefixes.

4. **Model routing stays as it is.** It was already in place before B8: gpt-4o-mini rewrites, writes
   contextual chunk headers and judges evals; B7's router is rules with no model; gpt-4o writes
   verdicts. Every role is a LiteLLM setting (`SAGE_MODEL_<ROLE>`). A cheaper verdict model is a
   quality question for a paid A/B, not a cost switch to flip blind.

5. **Retrieval is not made async.**
   - **The time is in the model:** 97.9–99.5% of every path in the local run. BM25 takes about 2 ms,
     and production's hybrid search adds one embedding call per search.
   - **The concurrency that matters already exists.** The agent's parallel tool calls already run
     concurrently in LangGraph's `ToolNode`. Each further search depends on what the model reads
     next, so it cannot start earlier.
   - **B8 reuses identical searches within a question instead.** This saved 4 of 38 on the agent and
     workflow paths.
   - **Every answer now carries stage timings** (`timings_ms`). A production run can show whether
     guards, retrieval or the model dominate there.

6. **The int8 injection classifier is rejected.** Plain dynamic quantisation broke it. Per-channel,
   MatMul-only int8 changed 3 of 327 decisions and saved about 4 ms per question (1.19×). That is not
   worth a new runtime dependency and changed security decisions.

## Consequences

- **A repeated first question costs $0 and about 25 ms** (11 of 12 repeats in the local run; the
  twelfth was a refusal, never stored). How often questions repeat in use is unknown; the query log
  now shows it.
- **Cost reporting changes.** Cost per question from B8 on counts cached tokens at the cached rate,
  so it will read lower than B6's for the same traffic. Compare billed tokens, not B6's cost column.
- **The cache stores questions and answers.** It is protected like the query log, and questions with
  detected personal data are skipped. Masking misses some personal data (LLM02 in the threat model),
  so a question with undetected personal data can be stored and reused for the same corpus.
- **Open, needing a paid run:** gpt-4o p95 latency and billed cost before and after; the semantic
  tier on `text-embedding-3-small`; the workflow-vs-agent A/B from ADR 0005.
