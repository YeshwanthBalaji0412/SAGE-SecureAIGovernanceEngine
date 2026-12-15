# SAGE and the NIST AI Risk Management Framework

Status: B9, 2026-12-15. Framework: [NIST AI RMF 1.0 (NIST AI 100-1)](https://www.nist.gov/itl/ai-risk-management-framework). Subcategory wording is paraphrased; check the framework for the exact text.

This maps what SAGE does to the RMF's four functions. SAGE is a component: an organisation that deploys it still owns most of GOVERN (who is accountable, risk tolerance, workforce, incident processes). Where SAGE gives that organisation evidence or a control, the row says so. Where it gives nothing, the row says that too.

Companion documents: [system card](system_card.md) (what it is for, how well it works), [threat model](threat_model.md) (OWASP LLM Top 10), [red team report](red_team_report.md), [results](../results.md), [ADRs](../adr/).

**Status key.** **Met**: a control or an artefact in the repository, with evidence. **Partly**: something exists, with a stated gap. **Deployer**: the deploying organisation's responsibility; SAGE supplies only what is listed. **Not done**: nothing yet.

## GOVERN

| Subcategory | What SAGE has | Evidence | Status |
|---|---|---|---|
| 1.1 Legal and regulatory requirements understood | SAGE checks questions against an organisation's own policies. It makes no legal determination, and every answer carries a disclaimer and an escalation contact. | System card, "Intended use" | Deployer |
| 1.2 Trustworthy characteristics built into policies and practice | Groundedness (every quote verified), security (layered guards), privacy (masking in logs) and accountability (audit log) are design rules, each with an ADR and a measured result. | ADRs 0002, 0003; results B4, B5 | Met |
| 1.4 Risk management outcomes set out in transparent policies | Every claimed number is in `docs/results.md` with its command, commit and date; a number not there is not claimed. | `docs/results.md` | Met |
| 1.5 Ongoing monitoring and periodic review planned | CI runs the deterministic gate on every PR; a paired-bootstrap live eval runs on demand. The threat model lists what triggers a re-review. | `.github/workflows/`, `evals/gate.json`, threat model "Changing this model" | Met |
| 1.6 Inventory of AI systems | Every model SAGE uses is named and pinned: LiteLLM roles in configuration, Hub models pinned to a commit. | `sage/llm.py`, `guards.CLASSIFIERS`, `rerank.MODELS`, system card "Components" | Met |
| 1.7 Decommissioning | Conversation state and the answer cache expire (`SAGE_STATE_RETENTION_DAYS`, `SAGE_ANSWER_CACHE_TTL_HOURS`); `python -m sage.workflow prune`. No documented end-of-life procedure. | README | Partly |
| 2.1 Roles and responsibilities | Roles are defined in the threat model (operator, reviewer, uploader, user, MCP client). Who fills them is the deployer's choice. | Threat model, "Actors" | Deployer |
| 3.x Diverse teams in risk decisions | One author built it. | — | Not done |
| 4.1–4.3 Safety-first culture; risks documented; testing and incident sharing | Risks and limitations are written down with each change, including rejected approaches and their numbers (int8 classifier, Prompt Guard veto). | Results "Rejected" entries; red team report | Met for the project; the deployer's culture is its own |
| 5.1 Feedback from people outside the team | `/v1/feedback` and the UI's thumbs record feedback against the query log. No outside users yet. | API docs, `store.py` | Partly |
| 6.1 Third-party software and data risks, including IP | Hash-pinned lock; models pinned to a commit with licences recorded; benchmark data downloaded at eval time, not redistributed. Code MIT, eval data CC BY 4.0. | Threat model LLM03; `LICENSE`, `evals/data/LICENSE.md` | Met |
| 6.2 Contingency for third-party failures | A provider error stops a request with a fixed message. The model behind each role is configuration (LiteLLM), so a provider can be swapped or a local model used. The evals stop at the first provider error rather than score it. | `sage/llm.py`; results B6 | Met |

## MAP

| Subcategory | What SAGE has | Evidence | Status |
|---|---|---|---|
| 1.1 Intended purpose, context and users | Defined: employees asking whether a planned action complies with their organisation's written policies. Not for legal advice or automated enforcement. | System card | Met |
| 1.5 Risk tolerance | The deployer sets it: review mode, spending caps, rate limits, the semantic cache's threshold. | System card, "Operator settings" | Deployer |
| 1.6 System requirements, including from users | Requirements came from the upgrade plan and measured defects (the v1 baseline's 69% wrong-policy retrievals, 11 of 57 answers with no risk level). | Results, "v1 baseline" | Partly |
| 2.1 Tasks and methods defined | Retrieval (BM25 + vectors, RRF), a ReAct agent or a routed workflow, structured answers with verified quotes. | ADRs 0001, 0002, 0005 | Met |
| 2.2 Knowledge limits and human oversight documented | The model answers only from retrieved policy text; an answer with no verified quote is withheld; risk accuracy is reported as decision support. Reviewer mode holds "violates" answers. | System card "Limitations"; ADR 0005 | Met |
| 2.3 Scientific integrity and TEVV considerations | Eval set versioned with a changelog; noise measured (3 runs, paired bootstrap); in-sample numbers labelled; held-out sets written before tuning where possible. | `evals/README.md`; `evals/data/CHANGELOG.md` | Met |
| 3.1–3.2 Benefits and costs, including the cost of errors | Cost per question and latency measured; a wrong "complies" is named as the costliest error, and the eval tracks it. | Results B6, B8; threat model "Assets" | Met |
| 3.3 Targeted application scope | Policy compliance questions only; general requests refused by the scope guard. | `guards.off_topic`; red team report | Met |
| 3.5 Human oversight processes | Reviewer mode (`SAGE_REVIEW_MODE`): an answer with a "violates" verdict, or one the risk check flags, waits for a reviewer, who approves, edits or rejects it. Decisions are stored with the reviewer's name. | ADR 0005; `test_workflow.py` | Met |
| 4.1 Legal risks of third-party components | Licences recorded for every model and dataset; CyberSecEval, which states no licence, is not committed. | Threat model LLM03 | Met |
| 4.2 Internal controls for components | Each component has a measured control: injection classifier (red team), PII masking (span recall), reranker and retriever (ablation), cache (near-miss eval). | Results B3, B5, B8 | Met |
| 5.1 Likelihood and magnitude of impacts | Error rates by category are measured (risk accuracy, verdict accuracy, wrongful refusals). Impact on real people is not measured: there are no users yet. | Results B6 and B9 | Partly |

## MEASURE

| Subcategory | What SAGE has | Evidence | Status |
|---|---|---|---|
| 1.1 Methods and metrics chosen for the main risks | Risk and verdict accuracy, citation recall, quote verification, attack block rate and false-positive rate, PII recall, retrieval recall and MRR, cost and p95 latency. | `evals/README.md` | Met |
| 1.3 Independent assessment | None: the author also wrote the evals. The LLM judge was checked against a second reader (53% agreement), and so is not gated. | Results B6 | Not done |
| 2.1 Test sets, metrics and tools documented | Every set has a README entry, a licence and a version. | `evals/README.md` | Met |
| 2.3 Performance under deployment-like conditions | The eval runs the production pipeline and model on 111 questions; retrieval also on ObliQA (13,012 passages). | Results | Met |
| 2.4 Monitoring in production | Query log (verdict, risk, refusal reason, tokens, cost, cache tier), audit log, Langfuse traces, all masked. | Results B2; README "Observability" | Met (in place before deploy) |
| 2.5 Validity, reliability and limits of generalisation | Three runs per change; noise reported; one fictional company and three policies named as the main limit. | Results B6; dataset card "Limitations" | Met |
| 2.6 Safety risks evaluated | The costliest error (wrong "complies") tracked; withholding when no quote verifies. | Results B4, B6 | Met |
| 2.7 Security and resilience | Red team on public attack sets; ingestion scan; leak check; MCP probes; CI gate on block rates. | Red team report | Met |
| 2.8 Transparency and accountability | Every answer shows its quotes, source file and verdict; audit log entry per answer. | README | Met |
| 2.9 Output explained and interpreted in context | Verdict, risk level and the quoted clauses that justify them; confidence recorded but not used, because it was measured as uninformative. | ADR 0002 | Met |
| 2.10 Privacy risk | Presidio masking in every store: 70.5% span recall, 4 of 357 clean questions changed. Questions and documents reach the model provider unmasked. | Results B5; threat model LLM02 | Partly |
| 2.11 Fairness and bias | Not measured. Policy answers could treat employees differently by how they phrase a question (non-native English, for example). | — | Not done |
| 2.12 Environmental impact | Tokens per question and model share of latency are measured; energy is not. | Results B8 | Partly |
| 2.13 Effectiveness of the measurements themselves | The judge's agreement with a second reader was measured and found too low to gate; Ragas refusal scoring found random and fixed; label errors found and fixed (eval set v1.1). | Results B6; changelog | Met |
| 3.1 Tracking existing and emerging risks | The gate's known-miss list fails CI on any new wrongly blocked question; the threat model lists re-review triggers. | `evals/gate.json` | Met |
| 3.3 A way for users to report problems | `/v1/feedback`, the UI's thumbs, and an escalation contact on every answer. | README | Met |
| 4.1–4.3 Measurement informed by domain experts and users | Labels written by the author, with clause references checked by an automated audit. No compliance professional reviewed them. | `make audit` | Not done |

## MANAGE

| Subcategory | What SAGE has | Evidence | Status |
|---|---|---|---|
| 1.1 Does it meet its purpose; should it proceed | Each branch ships on measured results, and features that didn't earn it stay off by default (graph workflow, semantic cache). | ADRs 0005, 0006 | Met |
| 1.2–1.3 Risks prioritised and treated | Threat model "What is left" column per risk; red team findings with severity and status. | Threat model; red team report | Met |
| 1.4 Residual risks documented | Yes, per OWASP item and per finding. | Same | Met |
| 2.2 Sustaining value | CI gate and a live eval with a paired bootstrap against a stored baseline. | ADR 0004 | Met |
| 2.3 Responding to unknown risks | Logs and traces let an operator find and replay a bad answer; no incident runbook. | README "Observability" | Partly |
| 2.4 Disengage or deactivate | Spending caps stop model calls; features are flags (`SAGE_WORKFLOW`, `SAGE_ANSWER_CACHE=off`, `SAGE_REVIEW_MODE=1` to hold answers); invite codes close access. | README "Configuration" | Met |
| 3.1–3.2 Third-party and pre-trained models monitored | Models pinned; a model change is a reviewed commit; the eval reruns on the production model before a change ships. | Threat model LLM03 | Met |
| 4.1 Post-deployment monitoring, appeal and override | Query and audit logs, feedback, reviewer override. No appeal process for a user beyond the escalation contact. | README | Partly |
| 4.3 Incidents communicated | No process. | — | Deployer |

## Gaps worth closing first

1. **Independent review of the labels** (MEASURE 1.3, 4.x): a compliance professional labelling a sample of the 111 cases would turn the accuracy numbers into evidence a buyer can rely on.
2. **Phrasing bias** (MEASURE 2.11): rerun the eval with the questions rewritten in plainer or non-native English; report the gap.
3. **Real-user feedback loop** (GOVERN 5.1, MAP 5.1): starts with the deployment; `/v1/feedback` is already logged against the answer.
4. **Prompt-side privacy** (MEASURE 2.10): a deployment that cannot send policy text to a provider should use a local model through LiteLLM. The quality cost of that has only been measured on qwen2.5:7b.
