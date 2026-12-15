# Architecture decision records

Each record states what was decided, the alternatives, the measured reason and the consequences. Numbers link to [docs/results.md](../results.md).

| ADR | Branch | Decides |
|---|---|---|
| [0001 Retrieval](0001-retrieval.md) | B3 | Hybrid BM25 + vector search fused by reciprocal rank fusion, chosen over vector-only on an unseen corpus (ObliQA). No query rewriting (no gain on either corpus); the bge-m3 reranker gained +0.03 MRR at 1.8–5 s per search on CPU, so it is opt-in. Section chunking. **ChromaDB stays; pgvector and Qdrant were considered** and deferred to deployment. |
| [0002 Grounded answers](0002-grounded-answers.md) | B4 | One structured answer schema; every quote checked word for word against the clause it cites; one retry, then removal. **Abstain when no quote verifies**, not below a confidence threshold: the model rated almost every answer 80+ whether right or wrong, so no threshold helped. |
| [0003 Guards](0003-guards.md) | B5 | Regex, then a local injection classifier, then a scope deny-list; document scan at upload; output leak check; personal data masked in logs. All measured on public attack sets the guards were not written against. |
| [0004 Evals and CI](0004-evals-ci.md) | B6 | Eval set v1.2 (111 cases); Ragas with a gpt-4o-mini judge checked against a second reader; a free deterministic gate on every PR and a paired-bootstrap live eval on demand. Known wrong blocks are listed, not hidden. |
| [0005 Workflow and MCP](0005-workflow-mcp.md) | B7 | A routed LangGraph workflow behind a flag; a rule router; a risk check that flags and never changes a verdict. **Human review on "violates"** as a LangGraph `interrupt()`, because a wrong "violates" sent straight to a user is costly. A read-only, stdio-only MCP server. |
| [0006 Cost and latency](0006-cost-latency.md) | B8 | An exact answer cache by default (the semantic tier gave near-miss questions the wrong answer at 0.95); OpenAI prompt caching counted and prompts laid out for it; model routing unchanged; no async retrieval (the model takes at least 97.9% of the time); int8 classifier rejected. |

Rejected approaches are recorded with their numbers too: contextual retrieval (0001), a confidence threshold (0002), stricter document quarantine (0003), DeepEval (0004), a model-based section planner for routing (0005), int8 quantisation (0006), and a second-classifier veto ([results, gap pass before B9](../results.md#gap-pass-before-b9-fixpre-b9-gaps)).
