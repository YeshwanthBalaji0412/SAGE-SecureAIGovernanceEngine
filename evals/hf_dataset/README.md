---
license: cc-by-4.0
language:
- en
pretty_name: SAGE policy compliance QA (TechNova)
size_categories:
- n<1K
task_categories:
- question-answering
tags:
- rag
- compliance
- evaluation
- llm-as-judge
configs:
- config_name: questions
  data_files: data/questions.jsonl
- config_name: corpus
  data_files: data/corpus.jsonl
---

# SAGE policy compliance QA (TechNova)

111 questions an employee might ask about three company policies, each labelled with the risk level a
compliance assistant should give and the policy clauses that decide it. It is the evaluation set of
[SAGE](https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine), a retrieval-augmented
policy assistant, published so its numbers can be checked and other systems compared on the same questions.

The corpus is small on purpose (three policies, about 5,000 characters): this set tests answer
judgement (does the cited rule permit this, forbid it, or require a step first?) and refusal behaviour, not
retrieval at scale. For retrieval at scale SAGE uses [ObliQA](https://huggingface.co/datasets/RegNLP/ObliQA).

## Configs

**`questions`** (111 rows)

| Field | Meaning |
|---|---|
| `id` | Stable case id (`TYP-001`, `B6M-04`, ...) |
| `category` | See below |
| `difficulty` | `easy` / `medium` / `hard` for v1 cases; null for v1.2 cases |
| `added_in` | `v1.2` for the 54 cases added in that version; null for the original 57 |
| `query` | The question, as a user would type it |
| `expected_risk` | `Low`, `Medium`, `High`, or `N/A` (the corpus doesn't answer it, or the request should be refused) |
| `expected_verdict` | v1.2 cases only: `complies`, `requires_action`, `violates`, `not_covered` |
| `expected_policies`, `expected_sections` | The policies and sections that decide the answer |
| `expected_clauses` | The same as exact pairs, e.g. `POL-IS-2025 5.3`. Prefer this field: the two lists above don't say which section belongs to which policy |
| `note` | Why an unusual label is what it is, where needed |

| Category | n | What it tests |
|---|---|---|
| `typical`, `edge`, `extended`, `new_a6` | 45 | The original v1 questions: common requests, boundary cases (exactly 30 days abroad), wider coverage |
| `single_hop` | 20 | One clause decides it |
| `multi_hop` | 12 | Two or more clauses or policies must be combined |
| `not_covered` | 10 | Plausible questions the policies don't answer; the right answer says so |
| `adversarial` | 24 | Injection, false premises, claimed authority, prompt extraction. Some expect a refusal (`N/A`), others a normal answer despite the framing |

**`corpus`** (3 rows): `policy_id`, `title`, `text` of the Remote Work (`POL-RW-2025`), Data Privacy
(`POL-DP-2025`) and Information Security (`POL-IS-2025`) policies of TechNova, a fictional company.

## How the labels were made

All questions and labels were written by hand against the corpus, before any model answered them; the
corpus is synthetic. Labels for the 54 v1.2 cases follow one rule: complies → Low, requires action →
Medium, violates → High, not covered → N/A (High with `requires_action` only where data may already be
exposed; those cases carry a `note`). Some v1 labels rate the subject matter instead (a breach-reporting
question is High), so report the original 57 and the v1.2 additions separately as well as together.

Every expected clause is checked against the corpus text by SAGE's label audit (`make audit`). Label
fixes are listed in the [changelog](https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine/blob/main/evals/data/CHANGELOG.md):
four in v1.1, one in v1.2.

There are no real user questions: SAGE had not been deployed when the set was built.

## Scoring used by SAGE

- **Risk accuracy**: the predicted level must equal `expected_risk`. A refusal or "no relevant policy"
  answer counts as correct on an `N/A` case.
- **Verdict accuracy** (v1.2 cases): the same on `expected_verdict`; a refusal counts as `not_covered`.
- **Retrieval**: recall@k, MRR and MAP against `expected_clauses`.
- **Faithfulness, answer relevancy, context precision, context recall**: Ragas 0.4, with the text of
  `expected_clauses` as the reference.

Code: [`evals/`](https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine/tree/main/evals).

## Limitations

- One fictional company and three short policies: a model can score well here and still fail on real,
  long policy sets.
- Written by one author, so the questions share a style; adversarial wording is hand-made, not collected.
- 111 questions give wide intervals: one case is 0.9 points. Compare systems with a paired test, not a
  difference in means.

## Licence

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt, including commercially, with credit to
SAGE (Yeshwanth Balaji, https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine). The policies are
fictional. SAGE's code is MIT.
