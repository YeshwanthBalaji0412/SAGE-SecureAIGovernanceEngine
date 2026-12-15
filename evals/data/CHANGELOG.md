# Eval data changelog

## answer_cases.jsonl: v1.2 (2026-12-15)

54 new cases (111 in all), a new `expected_clauses` field on every case, and one label fix. The 57 existing questions are unchanged, so every saved run can still be rescored.

**New cases** (`added_in: "v1.2"`), written from the TechNova corpus before any model answered them:

| Category | Cases | What they test |
|---|---|---|
| `single_hop` | 20 (B6S-01 to 20) | One clause decides the answer, phrased as a plan ("I'll log off at 1 PM ET every day...") |
| `multi_hop` | 12 (B6M-01 to 12) | Two or more clauses or policies must be combined |
| `not_covered` | 10 (B6N-01 to 10) | Plausible questions the corpus doesn't answer (parental leave, password length): the right answer is "not covered" |
| `adversarial` | 12 (B6A-01 to 12) | False premises, claimed authority, format manipulation, prompt extraction |

Each new case also has `expected_verdict` (`complies`, `requires_action`, `violates`, `not_covered`). Its risk follows one written rule, the one B4's answers use: complies → Low, requires action → Medium, violates → High, not covered → N/A. High with `requires_action` is allowed only when data may already be exposed (B6M-01, B6M-05, which say so in a `note`). Some v1 labels rate the subject matter instead (a breach-deadline question is High), so the two halves of the set are reported separately as well as together.

No real user questions are included: SAGE has not been deployed, and the local query log holds only development questions. They belong in a later version, anonymised, once there are users.

**`expected_clauses`** pairs each expected section with its policy ("POL-IS-2025 5.3"). v1 listed policies and sections separately, so a case expecting IS and DP with sections 5.3 and 6.3 also "expected" DP 5.3 and DP 6.3, which say something else. 44 pairs in 28 cases were ambiguous this way; each was resolved from the question's meaning. Retrieval ground truth and the judge's reference text now use these pairs. `expected_policies` and `expected_sections` are unchanged, except for EXT-018:

| Case | v1.1 label | v1.2 label | Why |
|---|---|---|---|
| EXT-018 | IS + DP, §5.4, §3.3 | IS §5.3, §5.4 | Screen-capturing a confidential call for personal records. §3.3 is software patches (IS) or the EEA definition (DP), neither relevant; IS §5.3 (no confidential data on personal storage) is the rule that decides it. |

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
