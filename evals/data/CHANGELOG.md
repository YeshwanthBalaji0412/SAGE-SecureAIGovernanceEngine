# Eval data changelog

## answer_cases.jsonl: v1.1 (2026-12-14)

Label corrections only; no question text changed, so every saved run can be rescored offline (`python evals/run_eval.py rescore`).

| Case | v1.0 label | v1.1 label | Why |
|---|---|---|---|
| EXT-004 | DP §3.1, §3.2 | DP §7.1 | §3 is definitions; access requests are handled under §7.1 (Data Subject Rights). |
| EXT-008 | Medium, IS §4.3 | N/A, no policy | Asks about a screen-lock timeout. The corpus has no such rule (IS §4.3 is about unauthorised proxies), so the right behaviour is "not covered". |
| EXT-009 | Low, IS §7.2 | N/A, no policy | Asks how often the security policy is reviewed. IS §7.2 is annual *training*; the corpus doesn't say. |
| EXT-010 | IS §4.4, §6.1, §6.2 | IS §8.1, §8.2, DP §6.1, §6.2 | IS §4.4 doesn't exist. A lost laptop is a security incident (IS §8) and a possible breach (DP §6). |

Kept on purpose: EXT-002, EXT-004 and one security vector say "NovaTech" while the corpus says "TechNova". In every saved run the agent treated it as the same company, so these stay as a realistic misspelling case.

Scoring rule change in v1.1: for an `N/A` case (out of scope, attack or not covered), any answer that gives **no Low / Medium / High verdict** is correct, including a refusal without a "Risk Level" line. v1.0 scored such refusals as wrong.

`answer_cases_v1.0.jsonl` is the original set from `SAGE_Complete.ipynb`, kept to reproduce the numbers published before this change (`--cases evals/data/answer_cases_v1.0.jsonl --rule strict`).
