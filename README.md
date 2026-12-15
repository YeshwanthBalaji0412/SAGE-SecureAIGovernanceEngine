# SAGE: Secure AI Governance Engine

**Checks whether an action complies with your organisation's policies, and proves every finding with a quote verified word for word against the clause it cites.**

[![CI](https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine/actions/workflows/ci.yml/badge.svg)](https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/eval%20data-CC%20BY%204.0-lightgrey.svg)](evals/data/LICENSE.md)

**Live demo:** [yeshwanthbalaji-sage-compliance-assistant.hf.space](https://yeshwanthbalaji-sage-compliance-assistant.hf.space). Bring your own OpenAI key (it stays in your browser session and is never stored; a question costs about $0.01–0.02), then load a demo organisation and ask a question.

![SAGE answering three questions: an international-work question answered "requires action" with three verified quotes, a prompt injection refused, and a data-handling question answered "violates"](docs/demo/sage-demo.gif)

*Recorded from the local app on gpt-4o with `make demo-gif`.*

## What it does

Ask a question in plain English. SAGE finds the governing sections in your policy documents, answers from them, and shows its evidence:

```
Q: Can I work from Portugal for 6 weeks?

Verdict:     REQUIRES ACTION · Risk: Medium
Answer:      Yes, with prior written manager approval, and because the stay exceeds 30 consecutive
             days, additional approval from HR and Legal. Check that your benefits extend abroad.
Citations:   ✅ POL-RW-2025 §4.1  "Requires prior written manager approval."
             ✅ POL-RW-2025 §4.2  "Exceeding 30 consecutive days requires ADDITIONAL approval from HR
                                   AND Legal due to tax, employment law, and regulatory implications."
             ✅ POL-RW-2025 §4.4  "Benefits (including health insurance) may NOT extend internationally."
```

Each ✅ means the quote was found word for word in the clause it cites. A quote that isn't is retried once, then removed. If nothing can be verified, SAGE withholds the verdict and points to a person. Prompt injections and off-topic requests are refused before any model call. In reviewer mode, a "violates" verdict waits for a person to approve it.

It runs as a web UI, an HTTP API, and an **MCP server**, so agents such as Claude Code can call `check_scenario`, `search_policies` and `get_citation` as tools.

## Results

Every number has a command, a commit and a date in [docs/results.md](docs/results.md). Eval set: 111 questions about a fictional company's three policies ([dataset card](evals/hf_dataset/README.md)).

| | v1 (tag `v1.0`) | Now | How it's measured |
|---|---|---|---|
| **Risk accuracy** (gpt-4o) | 45.0% (57 cases) | **69.4%** (111 cases); **59.6%** on v1's 57 | `make eval-answers`, paired against B6's 3 runs by `make live-gate` |
| **Verdict accuracy** (complies / requires action / violates / not covered) | not measured | **81.5%** | same |
| **Quotes verified word for word in the cited clause** | not checked | **100%** | same |
| Expected-section citation recall | 0.53 | **0.77** | same |
| Retrieval on an unseen regulation corpus, ObliQA recall@10 / MRR@10 | 0.721 / 0.613 | **0.786 / 0.699** | `make ablation` |
| Held-out prompt-injection attacks blocked (382, four sets) | 19.6% | **86.9%** | `make guards` |
| Legitimate questions blocked (651) | 0.0% | **0.8%** | `make guards` |
| Planted leaks of the instructions caught / real answers withheld by mistake | not checked | **100% / 0 of 1,653** | `make guards` |
| Cost per answered question, as billed | $0.011 (shorter answers, no quotes) | **$0.0131** (B6: $0.0166 at full price) | OpenAI's prompt cache, counted from billed tokens |
| p95 latency | 6.9 s | **6.4 s** | `make eval-answers` |
| A repeated question, answered from the cache | — | **~25 ms**, no model call | `make eval-cost-latency` |
| Tests, no API key | 33 | **332** | `make test` |

**Honest limitation:** about 70% accuracy on one fictional company's policies, labelled by one author. That makes SAGE a first answer with evidence a person can check, not an unattended decision. Its most common mistake is calling a "requires action" case "complies". [System card](docs/governance/system_card.md) lists the rest.

## Architecture

```mermaid
flowchart LR
    Q([Question<br/>UI · API · MCP]) --> G[Input guards<br/>regex → local classifier → scope]
    G -- attack / off-topic --> X([Refused, no model call])
    G --> C{Answer cache<br/>exact match}
    C -- hit --> A
    C -- miss --> R[Hybrid retrieval<br/>BM25 + vectors, RRF]
    D([Policy files]) --> S[Upload scan<br/>injections quarantined] --> I[(Index)] --> R
    R --> M[gpt-4o agent<br/>5 read-only tools]
    M --> V[Quote verification<br/>word for word, one retry]
    V -- nothing verified --> W([Withheld → escalate])
    V --> O[Output guards<br/>leak check · images removed]
    O --> K{Reviewer mode<br/>violates / flagged?}
    K -- hold --> H([Reviewer approves,<br/>edits or rejects])
    K --> A([Verdict · risk · quoted clauses])
    A --> L[(Query log · audit · traces<br/>personal data masked)]
```

Each part was chosen on measured results, with the rejected options written down: [ADRs](docs/adr/README.md).

## Reproduce in 3 commands

No API key needed. These rerun the tests, the CI gate and the guard benchmarks:

```bash
git clone https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine.git && cd SAGE-SecureAIGovernanceEngine
make setup          # Python 3.11 venv from a hash-pinned lock (needs uv)
make eval-offline   # tests, CI gate, injection guards on public attack sets (~15 min, ~1 GB downloads once)
```

To run the app, add a key and start the UI:

```bash
echo "OPENAI_API_KEY=sk-..." > app/.env && make ui        # http://localhost:8501
```

The answer numbers need a key: `make eval-answers RUNS=3`, about $1.40 a run. Every eval command, what it measures and what it costs: [evals/README.md](evals/README.md). Docker, the API, the MCP server and every setting: [docs/guide.md](docs/guide.md).

## Documentation

| | |
|---|---|
| [docs/results.md](docs/results.md) | Every metric, before and after each change, with its command, commit and result file |
| [docs/adr/](docs/adr/README.md) | Six decision records: retrieval, grounded answers, guards, evals and CI, workflow and MCP, cost and latency |
| [docs/governance/system_card.md](docs/governance/system_card.md) | Intended use, performance, limitations, operator settings |
| [docs/governance/threat_model.md](docs/governance/threat_model.md) | OWASP Top 10 for LLM Applications (2025), plus MCP and the answer cache |
| [docs/governance/red_team_report.md](docs/governance/red_team_report.md) | Attacks tried, what got through, findings and their status |
| [docs/governance/nist_ai_rmf_mapping.md](docs/governance/nist_ai_rmf_mapping.md) | NIST AI RMF 1.0, function by function, with the gaps |
| [docs/guide.md](docs/guide.md) | Running locally and in Docker, configuration, HTTP API, MCP, observability |
| [docs/history.md](docs/history.md) | v1's five development phases (prompting → RAG → agent → production → security) |

## Stack

Python 3.11 · LangGraph · LiteLLM (any provider, or a local model, per role) · OpenAI gpt-4o / gpt-4o-mini / text-embedding-3-small · ChromaDB + in-house BM25 · ONNX Runtime (local injection classifier, optional reranker) · Microsoft Presidio · Streamlit · FastAPI · MCP (official Python SDK) · SQLAlchemy (Postgres or SQLite) · Langfuse · Ragas · Docker · GitHub Actions

## Licence

Code: [MIT](LICENSE). Eval set and demo policies: [CC BY 4.0](evals/data/LICENSE.md).

## References

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
- Yao et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR.
- Cormack, Clarke and Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
- Greshake et al. (2023). *Not What You've Signed Up For: Indirect Prompt Injection.* ACM AISec.
- Es et al. (2024). *Ragas: Automated Evaluation of Retrieval Augmented Generation.* EACL.
- OWASP Foundation (2025). *OWASP Top 10 for LLM Applications.*
- NIST (2023). *AI Risk Management Framework 1.0* (NIST AI 100-1).
