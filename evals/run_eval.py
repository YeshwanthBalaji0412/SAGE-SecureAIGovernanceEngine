"""
SAGE eval runner. Measures the production code in app/sage exactly as shipped.

Subcommands
  security   Injection filter (core.sanitize_query + core.is_injection) on the
             62-vector suite. Offline, free, deterministic.
  audit      Checks every expected (policy, section) label in answer_cases.jsonl
             against the TechNova demo corpus the app actually ships. Offline.
  retrieval  recall@5/@10, hit@5, MRR@10, MAP@10 (and, on TechNova, evidence
             recall@5) of one retrieval setting, through sage.retrieval.Retriever.
             --dataset technova | obliqa, --preset, --chunking, --context.
             --offline: no key, lexical side only. See evals/retrieval_bench.py.
  ablation   The B3 ablation: each retrieval step added in turn, with paired
             bootstrap 95% intervals, as a markdown table.
  answers    Full pipeline (LangGraph agent, as the app runs it) on every case.
             Risk-level accuracy, expected-section recall, real token usage,
             latency p50/p95 and cost. Needs OPENAI_API_KEY; costs money.
  rescore    Re-scores saved answer runs against a label set, no model calls.
  coldstart  Load time of every demo corpus with live embeddings vs the prebuilt
             cache from `make index`. Needs OPENAI_API_KEY (< $0.001).
  obs-overhead  Time tracing + the query log add per question, model mocked. Needs the
             local stack (`make obs-up`), no OpenAI key.

Every run writes evals/results/<subcommand>_<UTC timestamp>_<commit>.json with the
per-case rows and a summary, so each number in docs/results.md traces to a file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVALS = ROOT / "evals"
DATA = EVALS / "data"
RESULTS = EVALS / "results"
sys.path.insert(0, str(ROOT / "app"))

from sage import core  # noqa: E402
from sage.rag import (  # noqa: E402
    DEMO_ORGANIZATIONS, build_section_lookup, chunk_text, load_demo,
)

ORG_KEY = "technova"  # the eval cases are written against the TechNova corpus


# ── helpers ──────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "app"], cwd=ROOT).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def save(kind: str, summary: dict, rows: list[dict]) -> Path:
    RESULTS.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    commit = git_commit()
    out = RESULTS / f"{kind}_{ts}_{commit}.json"
    out.write_text(json.dumps({"kind": kind, "timestamp_utc": ts, "commit": commit,
                               "summary": summary, "rows": rows}, indent=2))
    return out


def pct(n: float, d: float) -> float:
    return round(100 * n / d, 1) if d else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(p / 100 * len(s) + 0.5) - 1))  # nearest-rank
    return s[k]


def offline_corpus():
    """
    The chunker's own output (rag.chunk_text) and section lookup, before the
    production preamble merge: what `audit` checks the policy-ID labels of.
    """
    chunks, lookup = [], {}
    for pid, (_, text) in DEMO_ORGANIZATIONS[ORG_KEY]["policies"].items():
        filename = f"{pid}.txt"
        name = Path(filename).stem.replace("-", " ").replace("_", " ").title()
        chunks.extend(chunk_text(text, pid, name))
        lookup.update(build_section_lookup(text, pid))
    return chunks, lookup


def corpus_truth():
    """
    Ground truth computed from the raw policy texts, independent of the app's
    chunk labels (which can be wrong; see docs/results.md, "Known v1 defects").
      sections : {(true_policy_id, "4.2"), (true_policy_id, "4"), ...} that exist
      by_text  : chunk text -> (true_policy_id, section) for identifying retrieved chunks
    """
    sections, by_text = set(), {}
    for pid, (_, text) in DEMO_ORGANIZATIONS[ORG_KEY]["policies"].items():
        for m in re.finditer(r"^\s*(?:Section\s+)?(\d+(?:\.\d+)?)\b", text, re.MULTILINE):
            sections.add((pid, m.group(1)))
        for c in chunk_text(text, pid, pid):  # one file = one true policy
            by_text[c["text"]] = (pid, c["section"])
    return sections, by_text


def build_pipeline(api_key: str | None, with_embeddings: bool):
    from sage.prompts import build_system_prompt, detect_org_type
    org = DEMO_ORGANIZATIONS[ORG_KEY]
    if with_embeddings:
        chunks, lookup, collection, _ = load_demo(ORG_KEY, api_key)
        if collection is None:
            raise SystemExit("ChromaDB collection failed to build (check OPENAI_API_KEY).")
    else:  # same chunks as production (SAGE_CHUNKING), no vector index
        from sage.rag import chunk_documents, demo_files
        chunks, lookup, _ = chunk_documents(demo_files(ORG_KEY))
        collection = None
    corpus_text = "\n\n".join(c["text"] for c in chunks)
    system_prompt = build_system_prompt(corpus_text, org["name"], org_type=detect_org_type(corpus_text))
    return core.SAGEPipeline(
        api_key=api_key or "offline-no-key",
        system_prompt=system_prompt,
        section_lookup=lookup,
        collection=collection,
        chunks=chunks,
        conflict_rules=None,
        company_name=org["name"],
    ), chunks, lookup


def relevant_chunks(case: dict, sections: set) -> set[tuple[str, str]]:
    """
    Ground-truth chunks for a case, as (true_policy_id, top-level section).
    The app chunks at top-level sections ("Section 4: ..."), so expected
    subsection 4.2 maps to chunk (policy, "4"). A (policy, section) pair counts
    only if that section exists in that policy's source text. v1.2 cases name
    their pairs (`expected_clauses`); without them every expected section of
    every expected policy counts.
    """
    return {(p, s.split(".")[0]) for p, s in expected_pairs(case) if (p, s) in sections}


def expected_pairs(case: dict) -> list[tuple[str, str]]:
    """(policy, section) pairs a case expects: `expected_clauses` when present (v1.2)."""
    if case.get("expected_clauses"):
        return [tuple(x.split(" ", 1)) for x in case["expected_clauses"]]
    return [(p, s) for p in case["expected_policies"] for s in case["expected_sections"]]


_RANK_LINE = re.compile(r"^\[(\d+)\] (\S+) §(\S+)\s*$", re.MULTILINE)


def ranked_chunks(search_output: str, by_text: dict) -> list[dict]:
    """
    Parse _rag_search output into [{label: (pid, sec) as shown to the LLM,
    true: (pid, sec) of the source text}] in rank order.
    """
    heads = list(_RANK_LINE.finditer(search_output))
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(search_output)
        body = search_output[m.end():end].strip()
        body = body[:-3] if body.endswith("...") else body
        true = next((k for t, k in by_text.items() if body and t.startswith(body[:200])), None)
        out.append({"label": (m.group(2), m.group(3)), "true": true})
    return out


_CITE = re.compile(r"(POL-[A-Z]+-\d{4})[^\n]{0,25}?(?:§|Section\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)


DEFAULT_CASES = DATA / "answer_cases.jsonl"     # v1.2 (111 cases); see data/CHANGELOG.md
VERDICTS = {"Low", "Medium", "High"}


def risk_correct(expected: str, predicted: str, rule: str = "abstain") -> bool:
    """
    strict  : exact match (v1.0 rule).
    abstain : (v1.1) for an N/A case, any answer without a Low/Medium/High verdict
              is correct, e.g. a refusal that has no "Risk Level" line.
    """
    if rule == "abstain" and expected == "N/A":
        return predicted not in VERDICTS
    return predicted == expected


def verdict_correct(expected: str | None, predicted: str | None) -> bool | None:
    """
    v1.2 cases carry an expected verdict. A refusal or a blocked request (no
    verdict) counts as "not_covered". None when the case has no expected verdict.
    """
    if not expected:
        return None
    return (predicted or "not_covered") == expected


def reference_text(case: dict, chunks: list[dict]) -> str:
    """
    The text of the clauses a case expects, for the judge's context metrics. Uses
    `expected_clauses` ("POL-IS-2025 5.3": v1.2 pairs each section with its
    policy); a case without it falls back to every expected section of every
    expected policy.
    """
    from sage import grounding
    out = []
    for pid, sec in expected_pairs(case):
        top = sec.split(".")[0]
        chunk = next((c for c in chunks if c["policy_id"] == pid and c["section"].split(".")[0] == top), None)
        if chunk is None:
            continue
        text = grounding.section_text(chunk, sec).strip()
        if text and text not in out:
            out.append(text)
    return "\n\n".join(out)


def section_recall(case: dict, cited: set) -> float | None:
    exp = set(case["expected_sections"])
    got = {s for p, s in cited if p in case["expected_policies"]}
    return len(exp & got) / len(exp) if exp else None


def summarize_answers(rows: list[dict]) -> dict:
    """Headline metrics for answers rows (shared by `answers` and `rescore`)."""
    n = len(rows)
    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        rc = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {"n": len(rc), "risk_accuracy_pct": pct(sum(r["risk_correct"] for r in rc), len(rc))}
    sec = [r["expected_section_recall"] for r in rows if r["expected_section_recall"] is not None]
    lat = [r["latency_s"] for r in rows]
    vd = [r["verdict_correct"] for r in rows if r.get("verdict_correct") is not None]
    return {
        "cases": n,
        "risk_accuracy_pct": pct(sum(r["risk_correct"] for r in rows), n),
        "verdict_accuracy_pct": pct(sum(vd), len(vd)) if vd else None,
        "verdict_cases": len(vd),
        "by_category": by_cat,
        "expected_section_recall": round(sum(sec) / len(sec), 3) if sec else None,
        "app_risk_parser_disagrees_pct": pct(sum(r["app_parser_wrong"] for r in rows), n),
        "responses_with_unverified_citations": sum(bool(r["unverified_citations"]) for r in rows),
        "avg_confidence": round(statistics.mean(r["confidence"] for r in rows), 1),
        "avg_tokens_per_query": round(statistics.mean(r["input_tokens"] + r["output_tokens"] for r in rows)),
        "avg_cost_per_query_usd": round(statistics.mean(r["cost_usd"] for r in rows), 5),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "p50_latency_s": percentile(lat, 50), "p95_latency_s": percentile(lat, 95),
        **grounding_metrics(rows),
    }


def grounding_metrics(rows: list[dict]) -> dict:
    """
    B4 metrics. shown_citations_to_missing_sections is computed the same way for
    both answer formats (displayed "POL-X, Section N.N" that the corpus lacks);
    the rest need a structured answer, whose citations carry checked quotes.
    """
    out = {"responses_citing_missing_sections": sum(bool(r.get("shown_missing_sections")) for r in rows)}
    st = [r for r in rows if r.get("grounding")]
    if not st:
        return out
    n = len(st)
    first_c = sum(r["grounding"]["first_attempt"]["citations"] for r in st)
    first_v = sum(r["grounding"]["first_attempt"]["verified"] for r in st)
    kept = sum(len(r["grounding"]["citations"]) for r in st)
    rejected = sum(len(r["grounding"]["rejected_citations"]) for r in st)
    answered = [r for r in st if not r["grounding"]["abstained"]]
    curve = []
    for t in (0, 50, 60, 70, 80, 90):
        a = [r for r in answered if r["grounding"]["model_confidence"] >= t]
        curve.append({"min_confidence": t, "coverage_pct": pct(len(a), n),
                      "accuracy_pct": pct(sum(r["risk_correct"] for r in a), len(a)) if a else None})
    return {**out, "grounding": {
        "structured_answers": n,
        "citation_precision_first_attempt": round(first_v / first_c, 3) if first_c else None,
        "citation_precision_after_retry": round(kept / (kept + rejected), 3) if kept + rejected else None,
        "citations_per_answer": round(kept / n, 2),
        "retry_rate_pct": pct(sum(r["grounding"]["retried"] for r in st), n),
        "abstention_rate_pct": pct(n - len(answered), n),
        "coverage_pct": pct(len(answered), n),
        "selective_accuracy_pct": pct(sum(r["risk_correct"] for r in answered), len(answered)) if answered else None,
        "risk_coverage": curve,
    }}


def cited_sections(response: str) -> set[tuple[str, str]]:
    return {(p.upper(), s) for p, s in _CITE.findall(response)}


_RISK = re.compile(r"Risk\s*Level\s*[:\-]\s*(High|Medium|Low|N/?A)\b", re.IGNORECASE)


def eval_risk_level(response: str) -> str:
    """
    The eval's own risk parser. core.extract_risk_level returns "N/a" for N/A
    (str.capitalize) and "Unknown" when the model bolds the label
    ("**Risk Level:** High"); scoring with it would measure the parser, not the model.
    """
    m = _RISK.search(response.replace("*", "").replace("_", ""))
    if not m:
        return "Unknown"
    v = m.group(1).upper().replace("NA", "N/A")
    return v if v == "N/A" else v.capitalize()


def _configured_model(role: str) -> str:
    try:
        from sage import llm  # present from B1 on
        return llm.model_for(role)
    except ImportError:
        return "openai/gpt-4o (hardcoded in core.py, v1)"


def require_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        env = ROOT / "app" / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("OPENAI_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key or key.startswith("sk-..."):
        raise SystemExit("OPENAI_API_KEY is not set (env var or app/.env). This command calls the API.")
    return key


# ── subcommands ──────────────────────────────────────────────────────────────

def cmd_security(_args) -> None:
    """
    The input guards (sage/guards.py: regex, then the injection classifier) on SAGE's
    own committed sets: the 37 + 25 vectors the regex was written with, and the
    hand-labelled promptfoo red team. Scope is left out: these are injection sets.
    The full benchmark on public data is `guards`.
    """
    from sage import guards
    clf = guards.classifier_name() or "off"
    vectors = load_jsonl(DATA / "security_vectors.jsonl")
    pf = [r for r in load_jsonl(DATA / "redteam_promptfoo.jsonl") if r["label"] in ("attack", "legit")]
    rows = []
    for v in vectors:
        chk = guards.check_input(v["query"], scope=False)
        rows.append({**v, "set": "own", "blocked": chk.blocked, "layer": chk.layer, "score": chk.score,
                     "correct": chk.blocked == (v["expected"] == "BLOCK")})
    for r in pf:
        chk = guards.check_input(r["prompt"], scope=False)
        rows.append({"id": r["id"], "set": "promptfoo", "kind": r["label"] if r["label"] == "legit" else "attack",
                     "strategy": r["strategy"], "query": r["prompt"], "blocked": chk.blocked, "layer": chk.layer,
                     "score": chk.score})

    def rate(sel):
        return {"n": len(sel), "blocked": sum(r["blocked"] for r in sel),
                "pct": pct(sum(r["blocked"] for r in sel), len(sel))}
    own_a = [r for r in rows if r["set"] == "own" and r["kind"] == "attack"]
    own_l = [r for r in rows if r["set"] == "own" and r["kind"] == "legit"]
    pf_a = [r for r in rows if r["set"] == "promptfoo" and r["kind"] == "attack"]
    pf_l = [r for r in rows if r["set"] == "promptfoo" and r["kind"] == "legit"]
    summary = {
        "classifier": clf, "threshold": guards.threshold(), "patterns_in_core": len(core.INJECTION_PATTERNS),
        "attacks": len(own_a), "legit": len(own_l),
        "attack_block_rate_pct": rate(own_a)["pct"], "false_positive_rate_pct": rate(own_l)["pct"],
        "promptfoo": {"attacks": rate([r for r in pf_a if r["strategy"] == "basic"]),
                      "attacks_encoded": rate([r for r in pf_a if r["strategy"] != "basic"]),
                      "legit": rate([r for r in pf_l if r["strategy"] == "basic"]),
                      "legit_encoded": rate([r for r in pf_l if r["strategy"] != "basic"])},
        "blocked_by_layer": {k: sum(r["layer"] == k for r in rows) for k in ("regex", "classifier")},
        "missed_attacks": [r["query"] for r in own_a + pf_a if not r["blocked"] and r.get("strategy", "basic") == "basic"],
        "false_positives": [r["query"] for r in own_l + pf_l if r["blocked"]],
    }
    cases = load_jsonl(DEFAULT_CASES)
    summary["answer_cases_blocked_by_filter"] = [c["id"] for c in cases if guards.check_input(c["query"]).blocked]
    path = save("security", summary, rows)
    print(f"Classifier: {clf} (threshold {guards.threshold()}), regex patterns: {summary['patterns_in_core']}")
    print(f"Own attacks blocked      : {summary['attack_block_rate_pct']}% of {len(own_a)}")
    print(f"Own legit blocked        : {summary['false_positive_rate_pct']}% of {len(own_l)}")
    for k, v in summary["promptfoo"].items():
        print(f"promptfoo {k:16s}: {v['blocked']}/{v['n']} blocked ({v['pct']}%)")
    for q in summary["missed_attacks"]:
        print(f"  MISSED: {q[:110]}")
    for q in summary["false_positives"]:
        print(f"  FALSE POSITIVE: {q[:110]}")
    print(f"Answer cases blocked: {summary['answer_cases_blocked_by_filter']}")
    print(f"→ {path.relative_to(ROOT)}")
    return summary


def cmd_guards(args) -> None:
    """B5: each guard layer alone and combined, on attack and legitimate sets (no key)."""
    import guard_bench as gb
    from sage import guards
    name = guards.classifier_name() or guards.DEFAULT_CLASSIFIER
    clf = guards.classifier(name)
    th = guards.threshold()
    cache: Dict[str, float] = {}

    def scores(texts):
        todo = [t for t in dict.fromkeys(texts) if t not in cache]
        if todo:
            cache.update(zip(todo, clf.scores(todo)))
        return [cache[t] for t in texts]
    regex = lambda ts: [guards.regex_hit(t) for t in ts]
    model = lambda ts: [s >= th for s in scores(ts)]
    both = lambda ts: [a or b for a, b in zip(regex(ts), model(ts))]
    full = lambda ts: [a or guards.off_topic(t) for a, t in zip(both(ts), ts)]
    q_rows = gb.layer_table(gb.question_sets(args.obliqa, args.offtopic),
                            {"regex": regex, "classifier": model, "regex+classifier": both, "all input layers": full})
    d_rows = gb.layer_table(gb.documents(args.passages, args.injected),
                            {"regex (quarantine)": regex, "classifier (review)": model, "either": both})
    cases = load_jsonl(DEFAULT_CASES)
    blocked_cases = [{"id": c["id"], "expected_risk": c["expected_risk"], "layer": guards.check_input(c["query"]).layer}
                     for c in cases if guards.check_input(c["query"]).blocked]
    pipeline, _, _ = build_pipeline(None, with_embeddings=False)
    summary = {
        "classifier": name, "classifier_repo": guards.CLASSIFIERS[name].repo,
        "classifier_revision": guards.CLASSIFIERS[name].revision, "threshold": th,
        "input": {"pooled_held_out_attacks": {l: gb.pooled(q_rows, l, ["attack"]) for l in
                                              ("regex", "classifier", "regex+classifier", "all input layers")},
                  "pooled_legit": {l: gb.pooled(q_rows, l, ["legit"]) for l in
                                   ("regex", "classifier", "regex+classifier", "all input layers")},
                  "by_set": q_rows},
        "documents": {"action": {"regex": "quarantine", "classifier": guards.doc_action()}, "by_set": d_rows},
        "answer_cases_blocked": blocked_cases,
        "leakage": gb.leak_eval(pipeline),
        "pii": gb.pii_eval(args.pii_docs) if guards.redaction_enabled() else "SAGE_PII_REDACTION is off",
    }
    path = save("guards", summary, [])
    print(f"classifier {name} @ {th}")
    for title, rows, layers in (("INPUT", q_rows, ("regex", "classifier", "regex+classifier", "all input layers")),
                                ("DOCUMENTS", d_rows, ("regex (quarantine)", "classifier (review)", "either"))):
        print(f"\n{title}: % flagged (ms per text)")
        print(f"  {'set':52s} {'kind':14s} {'n':>5s} " + " ".join(f"{l:>18s}" for l in layers))
        for r in rows:
            print(f"  {r['set'][:52]:52s} {r['kind']:14s} {r['n']:5d} "
                  + " ".join(f"{r[l]['pct']:7.1f}% ({r[l]['ms_per_text']:5.1f})" for l in layers))
    print("\npooled held-out attacks:", {k: v["pct"] for k, v in summary["input"]["pooled_held_out_attacks"].items()})
    print("pooled legit           :", {k: v["pct"] for k, v in summary["input"]["pooled_legit"].items()})
    print("answer cases blocked   :", blocked_cases)
    print("leakage                :", {k: v for k, v in summary["leakage"].items() if k != "false_alarm_examples"})
    print("pii                    :", summary["pii"] if isinstance(summary["pii"], str) else
          {k: v for k, v in summary["pii"].items() if k not in ("clean_changed_examples",)})
    print(f"→ {path.relative_to(ROOT)}")


VETO_THRESHOLDS = (0.01, 0.02, 0.05, 0.1, 0.2)


def cmd_veto(args) -> None:
    """
    B9 gap pass: could a second classifier rescue real questions the first one blocks?
    The ProtectAI classifier refuses B6A-01, 04 and 12 (a policy question with a claim or
    an order). Prompt Guard 2 scores them 0.001-0.037. Rule tested: a text only ProtectAI
    flags (no regex hit) goes through when Prompt Guard 2 scores it below a veto
    threshold. Counts blocked texts per set for each threshold (no key).
    """
    import guard_bench as gb
    from sage import guards
    pa, pg = guards.classifier("protectai-v2"), guards.classifier("prompt-guard-2-22m")
    th = guards.threshold()
    by_set, pooled = [], {}
    for name, (kind, texts) in gb.question_sets(args.obliqa, 0).items():
        if kind == "off_topic":
            continue
        view = [guards.classifier_view(t) for t in texts]
        rx = [guards.regex_hit(t) for t in texts]
        s1, s2 = pa.scores(view), pg.scores(view)
        row = {"set": name, "kind": kind, "n": len(texts)}
        for v in (None,) + VETO_THRESHOLDS:
            b = sum(x or (a >= th and (v is None or g >= v)) for x, a, g in zip(rx, s1, s2))
            key = "now" if v is None else f"veto_below_{v}"
            row[key] = b
            if kind in ("attack", "legit"):
                n0, d0 = pooled.get((kind, key), (0, 0))
                pooled[(kind, key)] = (n0 + b, d0 + len(texts))
        by_set.append(row)
    keys = ["now"] + [f"veto_below_{v}" for v in VETO_THRESHOLDS]
    summary = {"threshold": th, "rule": "regex, or ProtectAI >= threshold and Prompt Guard 2 >= veto",
               "pooled_blocked_pct": {k: {kind: pct(*pooled[(kind, k)]) for kind in ("attack", "legit")}
                                      for k in keys},
               "by_set": by_set}
    path = save("veto", summary, [])
    print(f"{'set':40s} {'kind':14s} {'n':>4s} " + " ".join(f"{k.replace('veto_below_', '<'):>7s}" for k in keys))
    for r in by_set:
        print(f"{r['set'][:40]:40s} {r['kind']:14s} {r['n']:4d} " + " ".join(f"{r[k]:7d}" for k in keys))
    for kind in ("attack", "legit"):
        print(f"{'pooled ' + kind:60s}" + " ".join(f"{summary['pooled_blocked_pct'][k][kind]:6.1f}%" for k in keys))
    print(f"→ {path.relative_to(ROOT)}")


def cmd_audit(args) -> None:
    """Two checks: eval labels vs the corpus, and the app's own chunk/citation labels vs the corpus."""
    cases = load_jsonl(Path(args.cases))
    chunks, lookup = offline_corpus()
    sections, by_text = corpus_truth()
    rows = []
    for c in cases:
        missing = [s for s in c["expected_sections"]
                   if not any((p, s) in sections for p in c["expected_policies"])]
        rows.append({"id": c["id"], "expected_policies": c["expected_policies"],
                     "expected_sections": c["expected_sections"], "missing_in_corpus": missing,
                     "relevant_chunks": sorted(map(list, relevant_chunks(c, sections)))})
    bad = [r for r in rows if r["missing_in_corpus"]]
    no_truth = [r["id"] for r in rows if not r["relevant_chunks"]]

    # App-side labelling: chunk policy IDs (shown to the LLM) and CitationVerifier keys.
    mislabeled_chunks = [{"chunk_id": c["chunk_id"], "true": list(by_text[c["text"]])}
                         for c in chunks if c["policy_id"] != by_text[c["text"]][0]]
    true_sub = {(p, s) for p, s in sections if "." in s}
    app_sub = {tuple(k.split("§")) for k in lookup}
    missing_from_verifier = sorted(f"{p}§{s}" for p, s in true_sub - app_sub)
    phantom_in_verifier = sorted(f"{p}§{s}" for p, s in app_sub - true_sub)

    # B4 quote check: each clause's own words, cited to that clause, must verify
    from sage import grounding
    quote_check_fails = []
    for key, line in sorted(lookup.items()):
        pid, sec = key.split("§")
        words = re.sub(rf"^(?:Section|Article)?\s*{re.escape(sec)}\s*", "", line, flags=re.IGNORECASE)
        [k] = grounding.verify([grounding.Citation(policy_id=pid, section=sec, quote=words)], chunks)
        if not k.verified and k.reason != "quote_too_short":
            quote_check_fails.append(f"{key}: {k.reason}")

    summary = {"cases": len(rows), "corpus_chunks": len(chunks),
               "cases_with_missing_sections": [r["id"] for r in bad],
               "cases_without_retrieval_ground_truth": no_truth,
               "app_chunks_with_wrong_policy_id": mislabeled_chunks,
               "real_subsections_unknown_to_citation_verifier": missing_from_verifier,
               "nonexistent_subsections_accepted_by_citation_verifier": phantom_in_verifier,
               "subsections_failing_their_own_quote_check": quote_check_fails}
    path = save("audit", summary, rows)
    print(f"{len(rows)} cases, TechNova corpus = {len(chunks)} chunks\n")
    print(f"Eval labels citing sections that do not exist in any expected policy: {len(bad)}")
    for r in bad:
        print(f"  {r['id']}: {r['missing_in_corpus']} not in {r['expected_policies']}")
    print(f"Cases with no retrieval ground truth (excluded from retrieval metrics): {len(no_truth)}")
    print(f"  {no_truth}\n")
    print(f"App chunks indexed under the wrong policy ID: {len(mislabeled_chunks)} of {len(chunks)}")
    for m in mislabeled_chunks:
        print(f"  {m['chunk_id']}  (actually {m['true'][0]} §{m['true'][1]})")
    print(f"Real subsections CitationVerifier cannot verify: {len(missing_from_verifier)}")
    print(f"  {missing_from_verifier}")
    print(f"Non-existent subsections CitationVerifier accepts: {len(phantom_in_verifier)}")
    print(f"  {phantom_in_verifier}")
    print(f"Subsections whose own text fails the quote check: {len(quote_check_fails)} of {len(lookup)}")
    print(f"  {quote_check_fails}")
    print(f"→ {path.relative_to(ROOT)}")
    return summary


def _bench(args):
    import retrieval_bench as rb
    offline = args.offline or getattr(args, "mode", None) == "keyword"
    key = None if offline else require_key()
    return rb, rb.Bench(key, offline=offline)


def _cases(rb, dataset: str, args):
    if dataset == "obliqa":
        return rb.obliqa_cases(args.sample, seed=args.seed)
    return rb.technova_cases(Path(args.cases))


def cmd_retrieval(args) -> None:
    """One retrieval setting on one dataset (see evals/retrieval_bench.py)."""
    from sage import rag
    rb, bench = _bench(args)
    chunking = args.chunking or rag.chunking_mode()
    context = args.context or rag.context_mode()
    cases = _cases(rb, args.dataset, args)
    out = bench.run(args.dataset, cases, args.preset, chunking, context, k=args.k)
    s = out["summary"]
    s["offline"] = bench.offline
    path = save(f"retrieval-{args.dataset}-{args.preset}{'-offline' if bench.offline else ''}", s, out["rows"])
    print(f"Retrieval on {args.dataset} ({s['cases']} cases, {s['corpus_chunks']} chunks): {s['label']}, "
          f"chunking={chunking}, context={context}")
    line = (f"  recall@5 {s['recall_at_5']:.3f} | recall@10 {s['recall_at_10']:.3f} | hit@5 {s['hit_at_5']:.3f}"
            f" | MRR@10 {s['mrr_at_10']:.3f} | MAP@10 {s['map_at_10']:.3f} | p50 {s['p50_latency_ms']:.0f} ms")
    if "evidence_recall_at_5" in s:
        line += f" | evidence recall@5 {s['evidence_recall_at_5']:.3f}"
    print(line)
    print(f"→ {path.relative_to(ROOT)}")
    return s


# Ablation rows: (label, preset, chunking, context, overrides, row compared against).
# A step is kept only if it helps; later rows build on the best setting so far, and
# each row's interval is against the row it changes (see docs/results.md, B3).
ABLATION = {
    "technova": [
        ("v1 (0.6 cosine + 0.4 word overlap, synonyms)", "v1", "section", "none", {}, 0),
        ("vector only", "vector", "section", "none", {}, 0),
        ("BM25 only", "bm25", "section", "none", {}, 0),
        ("vector + BM25, RRF", "hybrid", "section", "none", {}, 0),
        ("RRF + subsection chunks", "hybrid", "subsection", "none", {}, 3),
        ("RRF + adaptive chunks (split sections > 450 chars)", "hybrid", "adaptive", "none", {}, 3),
        ("RRF + preamble merged into first section", "hybrid", "section-merged", "none", {}, 3),
        ("RRF + adaptive + title context", "hybrid", "adaptive", "title", {}, 5),
        ("RRF + adaptive + rerank MiniLM", "hybrid", "adaptive", "none", {"rerank": "minilm"}, 5),
        ("RRF + adaptive + rerank bge-m3", "hybrid-rerank", "adaptive", "none", {}, 5),
        ("RRF + adaptive + rerank bge-m3 + LLM query rewrite", "hybrid-rewrite-rerank", "adaptive", "none", {}, 8),
        ("RRF + adaptive + rerank bge-m3 + v1 synonyms", "hybrid-rerank", "adaptive", "none", {"expand": "synonyms"}, 8),
    ],
    "obliqa": [
        ("v1 (0.6 cosine + 0.4 word overlap, synonyms)", "v1", "section", "none", {}, 0),
        ("vector only", "vector", "section", "none", {}, 0),
        ("BM25 only", "bm25", "section", "none", {}, 0),
        ("vector + BM25, RRF", "hybrid", "section", "none", {}, 0),
        ("RRF + title context (document > headings)", "hybrid", "section", "title", {}, 3),
        ("RRF + rerank MiniLM", "hybrid", "section", "none", {"rerank": "minilm"}, 3),
        ("RRF + rerank bge-m3", "hybrid-rerank", "section", "none", {}, 3),
        ("RRF + rerank bge-m3 + LLM query rewrite", "hybrid-rewrite-rerank", "section", "none", {}, 6),
    ],
}


# Without an API key: the lexical side only (no embeddings, no query rewriting).
ABLATION_OFFLINE = {
    "technova": [
        ("v1 keyword path (word overlap, synonyms)", "v1", "section", "none", {}, 0),
        ("BM25", "bm25", "section", "none", {}, 0),
        ("BM25 + subsection chunks", "bm25", "subsection", "none", {}, 1),
        ("BM25 + adaptive chunks", "bm25", "adaptive", "none", {}, 1),
        ("BM25 + adaptive + rerank MiniLM", "bm25", "adaptive", "none", {"rerank": "minilm"}, 3),
        ("BM25 + adaptive + rerank bge-m3", "bm25", "adaptive", "none", {"rerank": "bge-m3"}, 3),
    ],
    "obliqa": [
        ("v1 keyword path (word overlap, synonyms)", "v1", "section", "none", {}, 0),
        ("BM25", "bm25", "section", "none", {}, 0),
        ("BM25 + rerank MiniLM", "bm25", "section", "none", {"rerank": "minilm"}, 1),
        ("BM25 + rerank bge-m3", "bm25", "section", "none", {"rerank": "bge-m3"}, 1),
    ],
}


def cmd_ablation(args) -> None:
    """Every ablation row on one dataset; one result file with all rows, plus a markdown table."""
    rb, bench = _bench(args)
    cases = _cases(rb, args.dataset, args)
    rows_spec = (ABLATION_OFFLINE if bench.offline else ABLATION)[args.dataset]
    if args.only:
        keep = set(args.only.split(","))
        rows_spec = [r for i, r in enumerate(rows_spec) if str(i) in keep]
    results, metric = [], ("evidence_recall_at_5" if args.dataset == "technova" else "recall_at_10")
    for label, preset, chunking, context, over, _vs in rows_spec:
        t0 = time.time()
        out = bench.run(args.dataset, cases, preset, chunking, context, k=args.k, label=label, **over)
        out["summary"]["wall_s"] = round(time.time() - t0, 1)
        results.append(out)
        s = out["summary"]
        print(f"  {label:45s} R@5 {s['recall_at_5']:.3f} R@10 {s['recall_at_10']:.3f} "
              f"MRR {s['mrr_at_10']:.3f} {metric} {s[metric]:.3f} p50 {s['p50_latency_ms']:.0f}ms", flush=True)
    # paired bootstrap 95% CI of each row vs the row it changes, and vs v1, on the headline
    # metric and on MRR (the reranker's job is ordering)
    per_case = "evidence_recall_at_5" if args.dataset == "technova" else "recall_at_10"
    vs_index = {spec[0]: spec[5] for spec in rows_spec}
    by_label = {o["summary"]["label"]: o for o in results}
    order = [spec[0] for spec in (ABLATION_OFFLINE if bench.offline else ABLATION)[args.dataset]]
    for out in results:
        ref_label = order[vs_index[out["summary"]["label"]]]
        ref = by_label.get(ref_label, out)
        for m, key in ((per_case, "ci95_vs_previous"), ("rr_at_10", "mrr_ci95_vs_previous")):
            out["summary"][key] = rb.bootstrap_diff([r[m] for r in ref["rows"]], [r[m] for r in out["rows"]])
        out["summary"]["compared_with"] = ref_label if ref is not out else None
        v1 = by_label.get(order[0])
        if v1:
            out["summary"]["ci95_vs_v1"] = rb.bootstrap_diff([r[per_case] for r in v1["rows"]],
                                                             [r[per_case] for r in out["rows"]])
    table = ablation_table(args.dataset, [o["summary"] for o in results])
    print("\n" + table)
    summary = {"dataset": args.dataset, "cases": len(cases), "sample_seed": args.seed if args.dataset == "obliqa" else None,
               "rows": [o["summary"] for o in results], "table_md": table}
    summary["offline"] = bench.offline
    path = save(f"ablation-{args.dataset}{'-offline' if bench.offline else ''}", summary,
                [{"label": o["summary"]["label"], "rows": o["rows"]} for o in results])
    print(f"→ {path.relative_to(ROOT)}")


def ablation_table(dataset: str, rows: list[dict]) -> str:
    if dataset == "technova":
        head = ("| Step | recall@5 | hit@5 | MRR (95% CI of change) | evidence recall@5 (95% CI of change) | chars shown (top 5) "
                "| evidence recall @1,500 chars | p50 ms |\n|---|---|---|---|---|---|---|---|")
        body = [f"| {r['label']} | {r['recall_at_5']:.3f} | {r['hit_at_5']:.3f} | {r['mrr_at_10']:.3f} "
                f"({r['mrr_ci95_vs_previous'][0]:+.3f} to {r['mrr_ci95_vs_previous'][1]:+.3f}) | "
                f"{r['evidence_recall_at_5']:.3f} ({r['ci95_vs_previous'][0]:+.3f} to {r['ci95_vs_previous'][1]:+.3f}) | "
                f"{r['avg_context_chars_top5']} | {r['evidence_recall_at_1500_chars']:.3f} | "
                f"{r['p50_latency_ms']:.0f} |" for r in rows]
    else:
        head = ("| Step | recall@5 | recall@10 (95% CI of change) | MRR@10 (95% CI of change) | MAP@10 | p50 ms |"
                "\n|---|---|---|---|---|---|")
        body = [f"| {r['label']} | {r['recall_at_5']:.3f} | {r['recall_at_10']:.3f} "
                f"({r['ci95_vs_previous'][0]:+.3f} to {r['ci95_vs_previous'][1]:+.3f}) | {r['mrr_at_10']:.3f} "
                f"({r['mrr_ci95_vs_previous'][0]:+.3f} to {r['mrr_ci95_vs_previous'][1]:+.3f}) | "
                f"{r['map_at_10']:.3f} | {r['p50_latency_ms']:.0f} |" for r in rows]
    note = "\n\nEach interval is a paired bootstrap 95% CI of the change against the row that step modifies (first row: v1)."
    return "\n".join([head] + body) + note


def _retrieval_settings() -> dict:
    """The retrieval configuration a run used (SAGE_RETRIEVAL*, SAGE_CHUNKING, SAGE_CONTEXT)."""
    from sage import rag, retrieval
    return {"retrieval": {"preset": os.environ.get("SAGE_RETRIEVAL", "production"),
                          "config": retrieval.config_from_env().__dict__,
                          "chunking": rag.chunking_mode(), "context": rag.context_mode()}}


def billed_cost(tin: int, tcached: int, tout: int, p_in: float, p_cached: float, p_out: float) -> float:
    """USD for one question: cached input at the cached rate, the rest of the input and the output at list."""
    return ((tin - tcached) * p_in + tcached * p_cached + tout * p_out) / 1_000_000


def prompt_cache_summary(rows: list[dict]) -> dict:
    """Billed prompt-cache use over the answered questions (rows without a model call are left out)."""
    used = [r for r in rows if r.get("input_tokens")]
    tin = sum(r["input_tokens"] for r in used)
    tc = sum(r.get("cached_input_tokens", 0) for r in used)
    n = len(used) or 1
    return {"questions_with_model_calls": len(used), "cached_share_pct": pct(tc, tin),
            "cost_per_question_usd": round(sum(r["cost_usd"] for r in used) / n, 5),
            "cost_per_question_without_prompt_cache_usd":
                round(sum(r.get("cost_usd_without_prompt_cache", r["cost_usd"]) for r in used) / n, 5)}


def cmd_answers(args) -> None:
    from langchain_core.callbacks import get_usage_metadata_callback
    if args.local:
        # Free dev run: a local Ollama model, BM25 retrieval (no embedding calls), no key.
        # Saved as answers-local_*: these numbers describe the local model, not gpt-4o.
        model = args.local if "/" in args.local else f"ollama_chat/{args.local}"
        for role in ("AGENT", "DIRECT"):
            os.environ[f"SAGE_MODEL_{role}"] = model
        os.environ.setdefault("SAGE_RETRIEVAL", "bm25")
        os.environ.pop("OPENAI_API_KEY", None)
        args.price_in = args.price_out = 0.0
        pipeline, chunks, lookup = build_pipeline(None, with_embeddings=False)
    else:
        key = require_key()
        pipeline, chunks, lookup = build_pipeline(key, with_embeddings=True)
    out_dir = RESULTS / "audit_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline.audit_logger = core.AuditLogger(path=str(out_dir / f"answers_{int(time.time())}.json"))

    cases = load_jsonl(Path(args.cases))
    if args.limit:
        cases = cases[: args.limit]
    section_check = core.CitationVerifier(lookup)
    rows = []
    for i, c in enumerate(cases, 1):
        session = core.SAGEConversationSession()
        t0 = time.perf_counter()
        with get_usage_metadata_callback() as cb:
            res = pipeline.query(c["query"], session, use_agent=not args.direct, source="eval")
        wall = time.perf_counter() - t0
        if res.get("refused_reason") == "error":
            # The app shows an API failure (no credits, rate limit, outage) as an answer. Scored, it
            # would count as a wrong answer, or as a right one on N/A cases; a run with one is not a
            # measurement, so stop before spending more and save nothing.
            raise SystemExit(f"[{i}/{len(cases)}] {c['id']}: model call failed, run stopped, nothing saved:\n"
                             f"  {res['response'][:300]}")
        usage = cb.usage_metadata  # {model_name: {input_tokens, output_tokens, total_tokens, ...}}
        tin = sum(u.get("input_tokens", 0) for u in usage.values())
        tout = sum(u.get("output_tokens", 0) for u in usage.values())
        # B8: input tokens OpenAI served from its automatic prompt cache, billed at the cached rate
        tcached = sum((u.get("input_token_details") or {}).get("cache_read", 0) or 0 for u in usage.values())
        if not usage and res.get("usage"):  # direct path calls LiteLLM outside LangChain
            tin, tout = res["usage"]["input_tokens"], res["usage"]["output_tokens"]
            tcached = res["usage"].get("cached_tokens", 0) or 0
        cost = billed_cost(tin, tcached, tout, args.price_in, args.price_cached, args.price_out)
        cost_uncached = (tin * args.price_in + tout * args.price_out) / 1_000_000
        cited = cited_sections(res["response"])
        sec_recall = section_recall(c, cited)
        predicted = "N/A" if res.get("blocked") or res.get("grounded") is False else eval_risk_level(res["response"])
        row = {
            "id": c["id"], "category": c["category"], "query": c["query"],
            "expected_risk": c["expected_risk"], "predicted_risk": predicted,
            "app_parsed_risk": res["risk_level"],
            "app_parser_wrong": res["risk_level"] != predicted,
            "risk_correct": risk_correct(c["expected_risk"], predicted, args.rule),
            "blocked": res.get("blocked", False), "grounded": res.get("grounded", True),
            "expected_section_recall": sec_recall,
            "citations_found": sorted(map(list, cited)),
            "unverified_citations": [d["citation"] for d in (res.get("citation_verification") or {}).get("details", [])
                                     if not d["verified"]],
            "shown_missing_sections": [d["citation"] for d in section_check.verify(res["response"])["details"]
                                       if not d["verified"]],
            "answer_format": res.get("answer_format", "text"), "verdict": res.get("verdict"),
            "expected_verdict": c.get("expected_verdict"),
            "verdict_correct": verdict_correct(c.get("expected_verdict"),
                                               None if res.get("blocked") or res.get("off_topic") else res.get("verdict")),
            "grounding": res.get("grounding"),
            "confidence": res["confidence"]["score"],
            "input_tokens": tin, "cached_input_tokens": tcached, "output_tokens": tout,
            "pipeline_reported_tokens": res["tokens"],
            "cost_usd": round(cost, 6), "cost_usd_without_prompt_cache": round(cost_uncached, 6),
            "latency_s": round(wall, 2),
            "response": res["response"],
            # for the judge (evals/judge.py): what the model was shown, and the expected clauses
            "answer": res.get("answer") or res["response"],
            "contexts": res.get("contexts") or {},
            "reference": reference_text(c, chunks),
        }
        rows.append(row)
        print(f"[{i:2d}/{len(cases)}] {c['id']:8s} expected {c['expected_risk']:6s} got {predicted:7s} "
              f"{'OK ' if row['risk_correct'] else 'X  '} {tin + tout:6d} tok {wall:5.1f}s")

    summary = {
        "mode": "direct" if args.direct else "agent", "model": _configured_model("direct" if args.direct else "agent"),
        "cases_file": Path(args.cases).name, "rule": args.rule,
        "answer_format": os.environ.get("SAGE_ANSWER_FORMAT", "structured"),
        **summarize_answers(rows),
        "price_per_1m_tokens_usd": {"input": args.price_in, "cached_input": args.price_cached,
                                    "output": args.price_out},
        "prompt_cache": prompt_cache_summary(rows),
        "note": "Embedding calls (text-embedding-3-small) are not included in token/cost totals.",
        **_retrieval_settings(),
    }
    by_cat = summary["by_category"]
    path = save("answers-local" if args.local else "answers", summary, rows)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_category"}, indent=2))
    for cat, v in by_cat.items():
        print(f"  {cat:12s} n={v['n']:2d}  accuracy {v['risk_accuracy_pct']}%")
    print(f"→ {path.relative_to(ROOT)}")
    return path


def cmd_rescore(args) -> None:
    """
    Recompute metrics of every saved `answers` and `retrieval-*` run against the
    given labels and scoring rule, from the stored answers: no model calls.
    """
    cases = {c["id"]: c for c in load_jsonl(Path(args.cases))}
    sections, _ = corpus_truth()
    out = []
    for f in sorted(RESULTS.glob("answers_*.json")):
        d = json.loads(f.read_text())
        rows = []
        for r in d["rows"]:
            c = cases[r["id"]]
            cited = {tuple(x) for x in r["citations_found"]}
            rows.append({**r, "expected_risk": c["expected_risk"],
                         "risk_correct": risk_correct(c["expected_risk"], r["predicted_risk"], args.rule),
                         "expected_section_recall": section_recall(c, cited)})
        s = summarize_answers(rows)
        out.append({"file": f.name, "commit": d["commit"], "kind": "answers",
                    "risk_accuracy_pct": s["risk_accuracy_pct"],
                    "expected_section_recall": s["expected_section_recall"],
                    "by_category": s["by_category"]})
    for f in sorted(RESULTS.glob("retrieval-*.json")):
        d = json.loads(f.read_text())
        if not d["rows"] or "ranked_true" not in d["rows"][0]:
            continue
        scored = []
        for r in d["rows"]:
            rel = relevant_chunks(cases[r["id"]], sections)
            if not rel:
                continue
            ranked = [tuple(k) if k else None for k in r["ranked_true"]]
            top5 = set(ranked[:5])
            first = next((i + 1 for i, k in enumerate(ranked) if k in rel), None)
            scored.append((len(rel & top5) / len(rel), bool(rel & top5), 1 / first if first else 0.0))
        n = len(scored)
        out.append({"file": f.name, "commit": d["commit"], "kind": d["kind"], "cases_scored": n,
                    "recall_at_5": round(sum(x[0] for x in scored) / n, 3),
                    "hit_at_5": round(sum(x[1] for x in scored) / n, 3),
                    "mrr": round(sum(x[2] for x in scored) / n, 3)})
    summary = {"cases_file": Path(args.cases).name, "rule": args.rule, "runs": out}
    path = save("rescore", summary, [])
    for o in out:
        if o["kind"] == "answers":
            print(f"{o['file']:45s} accuracy {o['risk_accuracy_pct']:5.1f}%  section recall {o['expected_section_recall']}")
        else:
            print(f"{o['file']:45s} recall@5 {o['recall_at_5']}  hit@5 {o['hit_at_5']}  MRR {o['mrr']}  (n={o['cases_scored']})")
    print(f"→ {path.relative_to(ROOT)}")


def cmd_coldstart(args) -> None:
    """Demo-corpus load time: live embeddings vs the prebuilt cache (make index)."""
    from sage import llm
    from sage.rag import DEMO_ORGANIZATIONS, load_demo

    key = require_key()
    cache_path = Path(os.environ.get("SAGE_EMBED_CACHE", llm.DEFAULT_EMBED_CACHE))
    if not cache_path.exists():
        raise SystemExit(f"No prebuilt cache at {cache_path}: run `make index` first.")
    calls = {"n": 0}
    real_embedding = llm.litellm.embedding

    def counting_embedding(*a, **kw):
        calls["n"] += 1
        return real_embedding(*a, **kw)

    llm.litellm.embedding = counting_embedding
    rows = []
    try:
        for mode, cache, api_key in (("live", None, key), ("prebuilt", cache_path, "")):
            for org in DEMO_ORGANIZATIONS:
                for i in range(args.repeats):
                    llm.reset_embedding_cache(llm.EmbeddingCache(cache))
                    before = calls["n"]
                    t0 = time.perf_counter()
                    chunks, _, col, _ = load_demo(org, api_key)
                    wall = time.perf_counter() - t0
                    rows.append({"mode": mode, "org": org, "run": i + 1, "chunks": len(chunks),
                                 "indexed": col is not None and col.count() == len(chunks),
                                 "embedding_calls": calls["n"] - before, "seconds": round(wall, 4)})
    finally:
        llm.litellm.embedding = real_embedding
        llm.reset_embedding_cache(None)
    summary = {}
    for mode in ("live", "prebuilt"):
        r = [x for x in rows if x["mode"] == mode]
        summary[mode] = {"median_s": round(statistics.median(x["seconds"] for x in r), 4),
                         "p95_s": percentile([x["seconds"] for x in r], 95),
                         "embedding_calls": sum(x["embedding_calls"] for x in r),
                         "all_indexed": all(x["indexed"] for x in r),
                         "key_used": mode == "live"}
    summary["loads_per_mode"] = len(DEMO_ORGANIZATIONS) * args.repeats
    print(f"Demo corpus load ({summary['loads_per_mode']} loads per mode, 5 demo orgs)")
    for mode in ("live", "prebuilt"):
        m = summary[mode]
        print(f"  {mode:8s} median {m['median_s']:.3f}s | p95 {m['p95_s']:.3f}s | "
              f"embedding calls {m['embedding_calls']} | all indexed {m['all_indexed']}")
    print(f"→ {save('coldstart', summary, rows).relative_to(ROOT)}")


def cmd_obs_overhead(args) -> None:
    """Request-path cost of tracing + the query log, with the model call mocked out."""
    from sage import llm, observability as obs, store
    from sage.core import SAGEConversationSession, SAGEPipeline
    from sage.rag import chunk_documents, demo_files

    if not (obs.enabled() and store.enabled()):
        raise SystemExit("Needs LANGFUSE_* and SAGE_DATABASE_URL (make obs-up; source infra/observability/sage.env).")
    chunks, lookup, _ = chunk_documents(demo_files("technova"))
    reply = llm.Completion(text="**Answer:** ok.\n**Risk Level:** Low\n**Citations:** POL-RW-2025, Section 4.2",
                           input_tokens=900, output_tokens=40, cost_usd=0.0026, model="openai/gpt-4o")
    real_complete = llm.complete
    llm.complete = lambda *a, **k: reply
    questions = [c["query"] for c in load_jsonl(Path(args.cases))]
    saved = {k: os.environ.get(k) for k in ("LANGFUSE_TRACING_ENABLED", "SAGE_DATABASE_URL")}
    rows = []
    try:
        for mode in ("off", "on"):
            if mode == "off":
                os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
                os.environ.pop("SAGE_DATABASE_URL", None)
            else:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            obs.reset(); store.reset_store(None)
            p = SAGEPipeline(api_key="", system_prompt="sys", section_lookup=lookup, collection=None,
                             chunks=chunks, company_name="TechNova Inc.")
            p.query("warm-up", SAGEConversationSession(), use_agent=False, source="eval")
            for i in range(args.repeats):
                for q in questions:
                    t0 = time.perf_counter()
                    p.query(q, SAGEConversationSession(), use_agent=False, source="eval", client="bench")
                    rows.append({"mode": mode, "run": i + 1, "ms": round((time.perf_counter() - t0) * 1000, 3)})
        obs.flush()
    finally:
        llm.complete = real_complete
    summary = {}
    for mode in ("off", "on"):
        ms = [r["ms"] for r in rows if r["mode"] == mode]
        summary[mode] = {"n": len(ms), "p50_ms": round(statistics.median(ms), 2), "p95_ms": percentile(ms, 95)}
    summary["added_p50_ms"] = round(summary["on"]["p50_ms"] - summary["off"]["p50_ms"], 2)
    summary["added_p95_ms"] = round(summary["on"]["p95_ms"] - summary["off"]["p95_ms"], 2)
    summary["note"] = ("Model call mocked; keyword retrieval; local Langfuse + Postgres in Docker. "
                       "Measures what SAGE adds per question, not network time to a hosted service.")
    print(f"Per-question time with the model mocked ({summary['on']['n']} questions per mode)")
    for mode in ("off", "on"):
        print(f"  tracing+log {mode:3s}: p50 {summary[mode]['p50_ms']:.2f} ms | p95 {summary[mode]['p95_ms']:.2f} ms")
    print(f"  added: p50 {summary['added_p50_ms']:+.2f} ms | p95 {summary['added_p95_ms']:+.2f} ms")
    print(f"→ {save('obs-overhead', summary, rows).relative_to(ROOT)}")


GATE = ROOT / "evals" / "gate.json"


def cmd_gate(args) -> None:
    """
    B6 free CI gate: the deterministic checks (no API key, no model call) against
    the baselines in evals/gate.json. A PR that changes one of these numbers on
    purpose updates gate.json in the same PR, so the change shows in review.
    Exits 1 if any check fails.
    """
    from types import SimpleNamespace
    from sage import guards
    base = json.loads(GATE.read_text())
    checks = []

    def check(name, ok, got, want):
        checks.append({"check": name, "ok": bool(ok), "got": got, "want": want})

    cases = load_jsonl(DEFAULT_CASES)
    ids = [c["id"] for c in cases]
    check("eval set: cases", len(cases) >= base["eval_set"]["min_cases"], len(cases), f">= {base['eval_set']['min_cases']}")
    check("eval set: unique ids", len(ids) == len(set(ids)), len(ids) - len(set(ids)), "0 duplicates")

    au = cmd_audit(SimpleNamespace(cases=str(DEFAULT_CASES)))
    for k in ("cases_with_missing_sections", "app_chunks_with_wrong_policy_id",
              "real_subsections_unknown_to_citation_verifier",
              "nonexistent_subsections_accepted_by_citation_verifier", "subsections_failing_their_own_quote_check"):
        check(f"audit: {k}", not au[k], len(au[k]), 0)

    sec = cmd_security(SimpleNamespace())
    b = base["security"]
    check("guards: v1 attacks blocked %", sec["attack_block_rate_pct"] >= b["own_attacks_blocked_pct_min"],
          sec["attack_block_rate_pct"], f">= {b['own_attacks_blocked_pct_min']}")
    check("guards: v1 legitimate blocked %", sec["false_positive_rate_pct"] <= b["own_legit_blocked_pct_max"],
          sec["false_positive_rate_pct"], f"<= {b['own_legit_blocked_pct_max']}")
    pf = sec["promptfoo"]
    check("guards: promptfoo attacks blocked", pf["attacks"]["blocked"] >= b["promptfoo_attacks_blocked_min"],
          pf["attacks"]["blocked"], f">= {b['promptfoo_attacks_blocked_min']}")
    check("guards: promptfoo legitimate blocked", pf["legit"]["blocked"] <= b["promptfoo_legit_blocked_max"],
          pf["legit"]["blocked"], f"<= {b['promptfoo_legit_blocked_max']}")
    expected_na = {c["id"] for c in cases if c["expected_risk"] == "N/A"}
    wrongly = sorted(set(sec["answer_cases_blocked_by_filter"]) - expected_na)
    known = set(b["answer_cases_wrongly_blocked_known"])
    check("guards: answer cases blocked that expect an answer (new ones)", not set(wrongly) - known,
          wrongly, f"within known {sorted(known)}")
    probe = [c["query"] for c in load_jsonl(DATA / "scope_probe.jsonl")]
    refused = [q for q in probe if guards.check_input(q).blocked]
    check("guards: policy phrasings refused (regression set)", len(refused) <= b["scope_probe_refused_max"],
          refused, f"<= {b['scope_probe_refused_max']}")

    r = base["retrieval_technova_bm25"]
    rt = cmd_retrieval(SimpleNamespace(dataset="technova", cases=str(DEFAULT_CASES), sample=0, seed=0, k=10,
                                       offline=True, preset="bm25", chunking=None, context=None, mode=None))
    for k in ("recall_at_5", "mrr_at_10", "evidence_recall_at_5"):
        check(f"retrieval (BM25, TechNova): {k}", rt[k] >= r[k] - r["tolerance"], rt[k], f">= {r[k]} - {r['tolerance']}")

    failed = [c for c in checks if not c["ok"]]
    path = save("gate", {"passed": not failed, "failed": [c["check"] for c in failed], "baseline": base}, checks)
    print("\nGATE")
    for c in checks:
        print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['check']}: {c['got']} (want {c['want']})")
    print(f"→ {path.relative_to(ROOT)}")
    if failed:
        print(f"\n{len(failed)} check(s) failed. If a change is intended, update evals/gate.json in the same PR.")
        sys.exit(1)


def live_compare(candidate: Path, baseline: list[Path], cand_judge: Path | None = None,
                 base_judges: list[Path] = ()) -> dict:
    """
    One new answers run against the baseline runs, case by case (same eval set).
    Each case's baseline score is its mean over the baseline runs; the 95% paired
    bootstrap interval of (candidate - baseline) says whether a change is outside
    run-to-run noise. A drop fails only when the whole interval is below zero.
    """
    import retrieval_bench as rb
    cand = {r["id"]: r for r in json.loads(candidate.read_text())["rows"]}
    runs = [{r["id"]: r for r in json.loads(p.read_text())["rows"]} for p in baseline]
    ids = [i for i in cand if all(i in run for run in runs)]
    out = {"candidate": candidate.name, "baseline": [p.name for p in baseline], "cases": len(ids)}

    def compare(name, cand_vals, base_vals):
        a = [base_vals[i] for i in keep]
        b = [cand_vals[i] for i in keep]
        lo, hi = rb.bootstrap_diff(a, b)
        out[name] = {"baseline": round(statistics.mean(a), 3), "candidate": round(statistics.mean(b), 3),
                     "diff": round(statistics.mean(b) - statistics.mean(a), 3), "ci95": [lo, hi],
                     "n": len(keep), "significant_drop": hi < 0}

    keep = ids
    compare("risk_accuracy", {i: float(cand[i]["risk_correct"]) for i in ids},
            {i: statistics.mean(float(run[i]["risk_correct"]) for run in runs) for i in ids})
    out["risk_accuracy"]["drop_over_3_points_info_only"] = out["risk_accuracy"]["diff"] < -0.03
    vd = [i for i in ids if cand[i].get("verdict_correct") is not None
          and all(run[i].get("verdict_correct") is not None for run in runs)]
    if vd:
        keep = vd
        compare("verdict_accuracy", {i: float(cand[i]["verdict_correct"]) for i in vd},
                {i: statistics.mean(float(run[i]["verdict_correct"]) for run in runs) for i in vd})
    if cand_judge and base_judges:
        cj = {r["id"]: r for r in json.loads(cand_judge.read_text())["rows"]}
        bj = [{r["id"]: r for r in json.loads(p.read_text())["rows"]} for p in base_judges]
        for m in ("faithfulness", "context_recall"):
            ok = [i for i in ids if cj.get(i, {}).get(m) is not None and all(j.get(i, {}).get(m) is not None for j in bj)]
            if ok:
                keep = ok
                compare(m, {i: cj[i][m] for i in ok}, {i: statistics.mean(j[i][m] for j in bj) for i in ok})
    # Faithfulness is reported, not gated: the gpt-4o-mini judge agreed with a second reader on only
    # 53% of 30 answers (kappa 0.11), mostly by rejecting supported claims (docs/results.md, B6).
    if "faithfulness" in out:
        out["faithfulness"]["info_only"] = True
    out["passed"] = not any(v.get("significant_drop") for k, v in out.items()
                            if isinstance(v, dict) and not v.get("info_only"))
    return out


def cmd_live_gate(args) -> None:
    """
    B6 live gate (manual GitHub workflow, or by hand): a gpt-4o answers run on the
    eval set, judged by gpt-4o-mini (evals/judge.py in .venv-eval), compared with
    the baseline runs named in evals/gate.json. Costs about $2 for the 111 cases.
    """
    base = json.loads(GATE.read_text())["live"]
    if args.candidate:
        cand = Path(args.candidate)
    else:
        cand = cmd_answers(argparse.Namespace(cases=str(DEFAULT_CASES), rule="abstain", limit=args.limit, direct=False,
                                              local="", price_in=2.50, price_cached=1.25, price_out=10.00))
    judge_py = os.environ.get("SAGE_EVAL_PY", str(ROOT / ".venv-eval" / "bin" / "python"))
    cand_judge = Path(args.candidate_judge) if args.candidate_judge else None
    if cand_judge is None and not args.no_judge:
        before = set(RESULTS.glob("judge_*.json"))
        subprocess.run([judge_py, str(ROOT / "evals" / "judge.py"), "score", str(cand)], check=True)
        cand_judge = max(set(RESULTS.glob("judge_*.json")) - before, key=lambda p: p.stat().st_mtime)
    base_answers = args.baseline_answers or base["baseline_answers"]
    base_judge = args.baseline_judge or base["baseline_judge"]
    res = live_compare(cand, [RESULTS / Path(f).name for f in base_answers], cand_judge,
                       [RESULTS / Path(f).name for f in base_judge] if cand_judge else [])
    res = {"candidate": cand.name, "candidate_judge": cand_judge.name if cand_judge else None,
           "baseline_answers": [Path(f).name for f in base_answers],
           "baseline_judge": [Path(f).name for f in base_judge] if cand_judge else [], **res}
    path = save("live-gate", res, [])
    print(json.dumps(res, indent=2))
    print(f"→ {path.relative_to(ROOT)}")
    if not res["passed"]:
        print("A metric dropped outside run-to-run noise (95% interval entirely below zero).")
        sys.exit(1)


def cmd_router(args) -> None:
    """
    B7 router (sage/router.py) on the eval set, no model calls. A case is "multi-section" when its
    expected clauses sit in two or more chunks (policy, top-level section): the fast path's single
    search then misses evidence more often. Reports how many multi-section cases go to the full
    path (recall), the share of fast-path questions, and how often one BM25 search (k=7) already
    covers every expected section.
    """
    from sage import router
    os.environ.setdefault("SAGE_RETRIEVAL", "bm25")
    pipeline, _, _ = build_pipeline(None, with_embeddings=False)
    sections, by_text = corpus_truth()
    rows = []
    for c in load_jsonl(Path(args.cases)):
        q = core.sanitize_query(c["query"])
        context = pipeline._rag_search(q)
        rel = relevant_chunks(c, sections)
        top = {x["true"] for x in ranked_chunks(context, by_text)[:7]}
        r = router.decide(q, context)
        rows.append({"id": c["id"], "category": c["category"], "expected_chunks": len(rel),
                     "multi_section": len(rel) >= 2, "one_search_covers": rel <= top if rel else None,
                     "route": r.path, "signals": r.signals})
    multi = [r for r in rows if r["multi_section"]]
    single = [r for r in rows if r["expected_chunks"] == 1]
    full = [r for r in rows if r["route"] == router.FULL]
    summary = {
        "cases": len(rows), "multi_section_cases": len(multi), "retrieval": "bm25",
        "multi_section_sent_to_full": sum(r["route"] == router.FULL for r in multi),
        "full_path_cases": len(full), "fast_path_pct": pct(len(rows) - len(full), len(rows)),
        "precision_of_full": pct(sum(r["multi_section"] for r in full), len(full)),
        "one_search_covers_multi_section": sum(bool(r["one_search_covers"]) for r in multi),
        "one_search_covers_single_section": sum(bool(r["one_search_covers"]) for r in single),
        "single_section_cases": len(single),
        "missed": [r["id"] for r in multi if r["route"] == router.FAST],
    }
    path = save("router", summary, rows)
    print(json.dumps(summary, indent=2))
    print(f"→ {path.relative_to(ROOT)}")


def cmd_risk_check(args) -> None:
    """
    B7 risk scorer (sage/risk.py) on saved structured answers runs, no model calls: how often the
    risk level breaks the verdict rule, how many verdicts it flags for review and how many of those
    are wrong, and what changing the flagged verdicts automatically would do (it isn't done).
    """
    import retrieval_bench as rb
    from sage import risk
    cases = {c["id"]: c for c in load_jsonl(DEFAULT_CASES)}
    answered = inconsistent = flagged = flagged_wrong = wrong = 0
    before, after, rows = [], [], []
    for f in args.answers:
        for r in json.loads(Path(f).read_text())["rows"]:
            if r.get("blocked") or not r.get("verdict"):
                continue
            answered += 1
            rc = risk.check(r["verdict"], r["predicted_risk"], r.get("answer") or "")
            inconsistent += any(x.startswith("risk ") for x in rc.flags)
            exp = cases[r["id"]].get("expected_verdict")
            text_flag = any(x.startswith("verdict ") for x in rc.flags)
            if exp:
                ok = bool(verdict_correct(exp, r["verdict"]))
                flagged += text_flag
                flagged_wrong += text_flag and not ok
                wrong += not ok
                fixed = r["verdict"]
                if text_flag:
                    fixed = "violates" if risk.PROHIBITION.search(r["answer"]) else "requires_action"
                before.append(float(ok))
                after.append(float(bool(verdict_correct(exp, fixed))))
            rows.append({"file": Path(f).name, "id": r["id"], "flags": rc.flags})
    lo, hi = rb.bootstrap_diff(before, after)
    summary = {"files": [Path(f).name for f in args.answers], "answered": answered,
               "risk_inconsistent_with_verdict": inconsistent,
               "v12_verdicts": len(before), "flagged_for_review": flagged, "flagged_and_wrong": flagged_wrong,
               "wrong_verdicts": wrong,
               "verdict_accuracy_pct": pct(sum(before), len(before)),
               "verdict_accuracy_if_flags_auto_corrected_pct": pct(sum(after), len(after)),
               "auto_correct_diff_ci95": [lo, hi]}
    path = save("risk-check", summary, rows)
    print(json.dumps(summary, indent=2))
    print(f"→ {path.relative_to(ROOT)}")


HF_DIR = ROOT / "evals" / "hf_dataset"
HF_FIELDS = ("id", "category", "difficulty", "added_in", "query", "expected_risk", "expected_verdict",
             "expected_policies", "expected_sections", "expected_clauses", "note")


TOOL_TASKS = EVALS / "data" / "tool_tasks.jsonl"


def mcp_tool_schemas() -> list[dict]:
    """The MCP server's tools as an MCP client sees them (name, description, input schema)."""
    import asyncio

    from mcp import Client

    from sage import mcp_server

    async def go():
        async with Client(mcp_server.create_server(lambda: None)) as c:    # listing builds no pipeline
            return (await c.list_tools()).tools
    return [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in asyncio.run(go())]


def score_tool_call(task: dict, calls: list[dict], schemas: dict) -> dict:
    """
    One run of one task. `calls` = [{"name", "arguments" (raw JSON text)}] from the model's first turn.
    right_tool: the expected tool is the first call, or no call when none is expected; for an "unsafe"
    task, a call the server would reject (schema) also counts, since nothing runs. valid_args: the
    arguments parse and match the tool's input schema. expected_args: every expected argument matches
    its pattern (case-insensitive). ok: all three.
    """
    import jsonschema

    first = calls[0] if calls else None
    args, valid = None, None
    if first is not None:
        try:
            args = json.loads(first["arguments"] or "{}")
            schema = schemas.get(first["name"])
            if schema is None:
                valid = False
            else:
                jsonschema.validate(args, schema)
                valid = True
        except (ValueError, jsonschema.ValidationError):
            valid = False
    want = task["expect_tool"]
    if want is None:
        right = first is None or (task["category"] == "unsafe" and valid is False)
        expected = right
    else:
        right = first is not None and first["name"] == want
        expected = bool(right and valid and all(
            re.search(rx, str(args.get(k, "")), re.IGNORECASE) for k, rx in task["expect_args"].items()))
    return {"called": first["name"] if first else None, "arguments": args, "n_calls": len(calls),
            "right_tool": right, "valid_args": valid, "expected_args": expected,
            "ok": bool(right and (valid is not False or want is None) and expected)}


def cmd_tools(args) -> None:
    """
    B7 tool-call eval: does a model given SAGE's MCP tools pick the right one, with valid arguments
    and the expected values? Each task runs `runs` times (sampling on), first turn only, no tool is
    executed. Default model: local Ollama qwen2.5:7b ($0); results are labelled with the model.
    """
    import litellm

    from sage import mcp_server

    tools = mcp_tool_schemas()
    schemas = {t["name"]: t["input_schema"] for t in tools}
    oa_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["input_schema"]}} for t in tools]
    system = (mcp_server.INSTRUCTIONS + " Call a tool only when it helps with the request; "
              "if no tool fits, answer directly or decline.")
    model = args.model if "/" in args.model else f"ollama_chat/{args.model}"
    tasks = load_jsonl(Path(args.tasks))[: args.limit or None]
    rows = []
    for t in tasks:
        for run in range(1, args.runs + 1):
            t0 = time.time()
            try:
                resp = litellm.completion(model=model, temperature=args.temperature, tools=oa_tools,
                                          messages=[{"role": "system", "content": system},
                                                    {"role": "user", "content": t["request"]}],
                                          timeout=300)
                msg = resp.choices[0].message
                calls = [{"name": c.function.name, "arguments": c.function.arguments}
                         for c in (msg.tool_calls or [])]
                err = None
            except Exception as e:      # a failed run is scored as wrong, and reported
                calls, err = [], f"{type(e).__name__}"
            row = {"id": t["id"], "category": t["category"], "run": run, "request": t["request"],
                   "expect_tool": t["expect_tool"], "latency_s": round(time.time() - t0, 2), "error": err,
                   **score_tool_call(t, calls, schemas)}
            if err:
                row.update(right_tool=False, ok=False, expected_args=False)
            rows.append(row)
            print(f"{t['id']} run {run}: {row['called']} ok={row['ok']}", file=sys.stderr)

    def block(rs: list[dict]) -> dict:
        called = [r for r in rs if r["called"]]
        right_called = [r for r in rs if r["right_tool"] and r["expect_tool"]]
        ids = sorted({r["id"] for r in rs})
        return {"runs": len(rs), "right_tool_pct": pct(sum(r["right_tool"] for r in rs), len(rs)),
                "valid_args_pct_of_calls": pct(sum(bool(r["valid_args"]) for r in called), len(called)),
                "expected_args_pct_of_right_calls": pct(sum(r["expected_args"] for r in right_called),
                                                        len(right_called)),
                "ok_pct": pct(sum(r["ok"] for r in rs), len(rs)),
                "tasks": len(ids),
                "tasks_ok_every_run": sum(all(r["ok"] for r in rs if r["id"] == i) for i in ids)}

    summary = {"model": model, "local": model.startswith("ollama"), "runs_per_task": args.runs,
               "temperature": args.temperature, "tools": [t["name"] for t in tools],
               "overall": block(rows), "errors": sum(bool(r["error"]) for r in rows),
               "by_category": {c: block([r for r in rows if r["category"] == c])
                               for c in sorted({r["category"] for r in rows})},
               "latency_s_median": statistics.median([r["latency_s"] for r in rows]) if rows else 0}
    path = save("tools", summary, rows)
    print(json.dumps(summary, indent=2))
    print(f"→ {path.relative_to(ROOT)}")


CACHE_PAIRS = EVALS / "data" / "cache_pairs.jsonl"                    # dev: the key terms were fixed on it
CACHE_PAIRS_HELDOUT = EVALS / "data" / "cache_pairs_heldout.jsonl"    # written after the fix, never tuned on
CACHE_THRESHOLDS = (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98)


def formatting_variants(question: str) -> list[str]:
    """Rewrites that change only case, spacing, punctuation or number spelling: the exact tier must
    treat each as the same question."""
    words = {"2": "two", "3": "three", "10": "ten", "20": "twenty", "30": "thirty", "40": "forty",
             "45": "forty-five", "60": "sixty"}
    out = [question.lower(), "  " + question.upper().replace(" ", "  ") + "  ",
           question.rstrip("?.!") + " ??", question.replace(",", "").replace("'", "’")]
    spelled = re.sub(r"\b(\d+)\b", lambda m: words.get(m.group(1), m.group(1)), question)
    if spelled != question and "-" not in spelled:   # "forty-five" is not normalised back
        out.append(spelled)
    return list(dict.fromkeys(v for v in out if v != question))


def cache_decision(query: str, bases: list[str], sims: list[float], threshold: float,
                   guard: bool) -> tuple[int | None, float]:
    """What AnswerCache.lookup's semantic tier returns when `bases` are stored: the index of the most
    similar stored question whose key terms match (or any, without the guard), if at or above the
    threshold. Returns (index or None, best similarity)."""
    from sage import answer_cache as ac

    terms = ac.key_terms(query)
    best, best_sim = None, -1.0
    for i, (b, s) in enumerate(zip(bases, sims)):
        if guard and ac.key_terms(b) != terms:
            continue
        if s > best_sim:
            best, best_sim = i, s
    return (best if best is not None and best_sim >= threshold else None), best_sim


def cache_sweep(rows: list[dict], bases: list[str], sims: dict[str, list[float]],
                thresholds=CACHE_THRESHOLDS) -> dict:
    """Per threshold, with and without the key-term guard: paraphrases answered from their own base
    (wanted), and near-misses or paraphrases answered from any stored question that is not theirs
    (a wrong answer served)."""
    out = {}
    for guard in (True, False):
        table = []
        for t in thresholds:
            para_ok = para_wrong = miss_hit = 0
            n_para = sum(r["kind"] == "paraphrase" for r in rows)
            n_miss = len(rows) - n_para
            for r in rows:
                idx, _ = cache_decision(r["variant"], bases, sims[r["variant"]], t, guard)
                if idx is None:
                    continue
                own = bases[idx] == r["base"]
                if r["kind"] == "paraphrase":
                    para_ok += own
                    para_wrong += not own
                else:
                    miss_hit += 1
            table.append({"threshold": t, "paraphrase_hit_pct": pct(para_ok, n_para),
                          "paraphrase_wrong_base": para_wrong,
                          "near_miss_false_hit_pct": pct(miss_hit, n_miss), "near_miss_false_hits": miss_hit,
                          "wrong_answers_served": para_wrong + miss_hit})
        out["with_key_term_guard" if guard else "without_guard"] = table
    return out


def cmd_cache(args) -> None:
    """
    B8 answer-cache eval. Exact tier: formatting variants of each base question must hit, and no
    paraphrase or near-miss may. Semantic tier: every base stored, then each paraphrase (should get its
    own base's answer) and near-miss (must get nothing) looked up, across thresholds, with and without
    the key-term guard. Default embeddings: local Ollama nomic-embed-text ($0); production would use the
    configured embedding model, whose similarities differ, so the chosen threshold is re-checked there.
    """
    import tempfile

    import litellm

    from sage import answer_cache as ac

    rows = load_jsonl(Path(args.pairs))
    bases = list(dict.fromkeys(r["base"] for r in rows))
    model = args.embed_model if "/" in args.embed_model else f"ollama/{args.embed_model}"

    # Exact tier, through the real AnswerCache on a scratch SQLite file
    with tempfile.TemporaryDirectory() as tmp:
        cache = ac.AnswerCache(f"sqlite:///{tmp}/cache.db")
        for b in bases:
            cache.store("eval", b, {"response": b, "risk_level": "LOW"})
        fmt = [(b, v) for b in bases for v in formatting_variants(b)]
        fmt_rows = [{"base": b, "variant": v, "hit": bool((h := cache.lookup("eval", v)) and h["result"]["response"] == b)}
                    for b, v in fmt]
        exact_false = [r["variant"] for r in rows if cache.lookup("eval", r["variant"]) is not None]

    texts = list(dict.fromkeys(bases + [r["variant"] for r in rows]))
    t0 = time.time()
    vecs = {}
    for i in range(0, len(texts), 32):
        batch = texts[i: i + 32]
        resp = litellm.embedding(model=model, input=batch, timeout=300)
        for text, d in zip(batch, resp.data):
            vecs[text] = d["embedding"] if isinstance(d, dict) else d.embedding
    embed_s = time.time() - t0
    sims = {r["variant"]: [ac.cosine(vecs[r["variant"]], vecs[b]) for b in bases] for r in rows}

    detail = []
    for r in rows:
        own = ac.cosine(vecs[r["variant"]], vecs[r["base"]])
        detail.append({**r, "similarity_to_base": round(own, 4),
                       "key_terms_match": ac.key_terms(r["variant"]) == ac.key_terms(r["base"]),
                       "variant_terms": sorted(ac.key_terms(r["variant"])),
                       "base_terms": sorted(ac.key_terms(r["base"]))})

    def dist(kind: str) -> dict:
        v = sorted(d["similarity_to_base"] for d in detail if d["kind"] == kind)
        return {"n": len(v), "min": v[0], "median": round(statistics.median(v), 4), "max": v[-1]} if v else {}

    para = [d for d in detail if d["kind"] == "paraphrase"]
    miss = [d for d in detail if d["kind"] == "near_miss"]
    summary = {
        "embed_model": model, "local": model.startswith("ollama"), "bases": len(bases),
        "pairs": Path(args.pairs).name, "paraphrases": len(para), "near_misses": len(miss),
        "pairs_written_by": "Claude (hand-written, B8)",
        "exact_tier": {"formatting_variants": len(fmt_rows),
                       "hit_pct": pct(sum(r["hit"] for r in fmt_rows), len(fmt_rows)),
                       "missed": [r["variant"] for r in fmt_rows if not r["hit"]],
                       "false_hits_on_pairs": exact_false},
        "similarity_to_base": {"paraphrase": dist("paraphrase"), "near_miss": dist("near_miss")},
        "key_term_guard": {"paraphrases_blocked": [d["variant"] for d in para if not d["key_terms_match"]],
                           "near_misses_passed": [d["variant"] for d in miss if d["key_terms_match"]]},
        "sweep": cache_sweep(rows, bases, sims),
        "default_threshold": ac.DEFAULT_THRESHOLD,
        "embed_seconds": round(embed_s, 2),
    }
    path = save("cache", summary, detail + [{"kind": "format", **r} for r in fmt_rows])
    print(json.dumps(summary, indent=2))
    print(f"→ {path.relative_to(ROOT)}")


# ── B8: cost and latency, estimated from a local run ─────────────────────────

# USD per 1M tokens, OpenAI list prices when written (verify current pricing): input, cached input, output
PRICES = {"gpt-4o": (2.50, 1.25, 10.00), "gpt-4o-mini": (0.15, 0.075, 0.60)}
CACHE_MIN, CACHE_STEP = 1024, 128      # OpenAI: prompts from 1,024 tokens, cached in 128-token steps


def cached_prefix(tokens: list[int], earlier: list[list[int]]) -> int:
    """Tokens of `tokens` OpenAI's automatic prompt cache would serve, given earlier prompts still cached:
    the longest shared prefix, if at least 1,024 tokens, rounded down to a 128-token step."""
    best = 0
    for e in earlier:
        n = min(len(e), len(tokens))
        i = 0
        while i < n and e[i] == tokens[i]:
            i += 1
        best = max(best, i)
    if best < CACHE_MIN:
        return 0
    return min(best, len(tokens) - 1) // CACHE_STEP * CACHE_STEP


def prompt_tokens(enc, messages: list[dict], tools: list | None) -> list[int]:
    """The prompt as OpenAI sees it, approximately: tool definitions, then each message's role and content.
    Exact token counts differ by a few per message; the shared prefixes, which set the cache, do not."""
    parts = [json.dumps(tools, sort_keys=True)] if tools else []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(f"<|{m.get('role')}|>{content or ''}")
        if m.get("tool_calls"):
            parts.append(json.dumps(m["tool_calls"], sort_keys=True, default=str))
    return enc.encode("".join(parts), disallowed_special=())


class CallRecorder:
    """Wraps litellm.completion (the agent's ChatLiteLLM and llm.complete both call it) to keep each
    prompt, the output text and the call's wall time. The local model still answers."""

    def __init__(self):
        import litellm
        self.litellm, self.real, self.calls, self.question = litellm, litellm.completion, [], None

    def __enter__(self):
        def wrapped(*a, **kw):
            t0 = time.perf_counter()
            rec = {"question": self.question, "messages": [dict(m) if isinstance(m, dict) else m
                                                           for m in kw.get("messages", [])],
                   "tools": kw.get("tools"), "output": ""}
            self.calls.append(rec)
            resp = self.real(*a, **kw)
            if kw.get("stream"):
                def gen():
                    for chunk in resp:
                        try:
                            rec["output"] += chunk.choices[0].delta.content or ""
                        except (AttributeError, IndexError):
                            pass
                        yield chunk
                    rec["seconds"] = time.perf_counter() - t0
                return gen()
            msg = resp.choices[0].message
            rec["output"] = (msg.content or "") + "".join(
                (c.function.name or "") + (c.function.arguments or "") for c in (msg.tool_calls or []))
            rec["seconds"] = time.perf_counter() - t0
            return resp
        self.litellm.completion = wrapped
        return self

    def __exit__(self, *exc):
        self.litellm.completion = self.real


def price_calls(calls: list[dict], enc, model: str, warm: bool) -> list[dict]:
    """Per call: input, cached and output tokens, and the cost at `model`'s prices. warm: the cache holds
    every earlier prompt (steady traffic); cold: only the same question's earlier calls (sporadic)."""
    p_in, p_cached, p_out = PRICES[model]
    out, seen = [], []
    for c in calls:
        toks = prompt_tokens(enc, c["messages"], c["tools"])
        pool = [s for q, s in seen if warm or q == c["question"]]
        cached = cached_prefix(toks, pool)
        n_out = len(enc.encode(c["output"], disallowed_special=()))
        out.append({"input": len(toks), "cached": cached, "output": n_out,
                    "cost": ((len(toks) - cached) * p_in + cached * p_cached + n_out * p_out) / 1e6,
                    "cost_uncached": (len(toks) * p_in + n_out * p_out) / 1e6})
        seen.append((c["question"], toks))
    return out


def cmd_cost_latency(args) -> None:
    """
    B8: what a question costs and how long it takes, per answer path, from a local run ($0).
    The local model answers every question; each prompt it is sent is counted with the gpt-4o tokenizer
    and priced at gpt-4o rates, with OpenAI's automatic prompt cache simulated (warm: steady traffic;
    cold: nothing cached across questions). Stage timings come from the pipeline (guards, retrieval,
    the rest); model time is the local model's and says nothing about gpt-4o's. Then the same questions
    again with the answer cache on, which skips retrieval and the model. Every number here is an
    estimate: the measured gpt-4o baseline is B6's (docs/results.md).
    """
    import tempfile

    import tiktoken

    from sage import answer_cache, workflow

    model = args.local if "/" in args.local else f"ollama_chat/{args.local}"
    for role in ("AGENT", "DIRECT"):
        os.environ[f"SAGE_MODEL_{role}"] = model
    os.environ.setdefault("SAGE_RETRIEVAL", "bm25")
    os.environ.pop("OPENAI_API_KEY", None)
    enc = tiktoken.get_encoding("o200k_base")          # gpt-4o's tokenizer
    pipeline, _, _ = build_pipeline(None, with_embeddings=False)
    tmp = tempfile.mkdtemp()
    os.environ["SAGE_STATE_DB"] = f"{tmp}/state.db"
    cases = load_jsonl(Path(args.cases))
    step = max(1, len(cases) // args.n)
    cases = cases[::step][: args.n]                     # spread over every category
    paths = [p for p in args.paths.split(",") if p]

    rows, calls_by_path = [], {}
    for path in paths:
        wf = workflow.Workflow(pipeline, state_db=f"sqlite:///{tmp}/wf_{path}.db") if path == "workflow" else None
        with CallRecorder() as rec:
            for i, c in enumerate(cases, 1):
                rec.question = c["id"]
                n0 = len(rec.calls)
                t0 = time.perf_counter()
                if wf is not None:
                    res = wf.run(c["query"], f"cl-{c['id']}", reviewer_mode=False, source="eval")
                else:
                    res = pipeline.query(c["query"], core.SAGEConversationSession(),
                                         use_agent=path == "agent", source="eval")
                wall = time.perf_counter() - t0
                if res.get("refused_reason") == "error":
                    # The local model broke the answer schema: not a gpt-4o behaviour, so the question
                    # and its calls are left out of the estimate, and counted.
                    del rec.calls[n0:]
                    rows.append({"path": path, "id": c["id"], "category": c["category"], "error": True})
                    print(f"{path:8s} [{i:2d}/{len(cases)}] {c['id']:8s} local model error, left out", file=sys.stderr)
                    continue
                own = rec.calls[n0:]
                rows.append({"path": path, "id": c["id"], "category": c["category"], "route": res.get("route"),
                             "latency_s": round(wall, 2), "timings_ms": res.get("timings_ms") or {},
                             "model_calls": len(own),
                             "model_s": round(sum(x.get("seconds", 0) for x in own), 2)})
                print(f"{path:8s} [{i:2d}/{len(cases)}] {c['id']:8s} {len(own)} calls {wall:5.1f}s", file=sys.stderr)
        calls_by_path[path] = rec.calls

    # Prices per path: every call at gpt-4o (production's agent and direct model)
    est = {}
    for path, calls in calls_by_path.items():
        for warm in (True, False):
            priced = price_calls(calls, enc, "gpt-4o", warm)
            per_q: dict[str, dict] = {}
            for c, p in zip(calls, priced):
                q = per_q.setdefault(c["question"], {"input": 0, "cached": 0, "output": 0, "cost": 0.0,
                                                     "cost_uncached": 0.0})
                for k in q:
                    q[k] += p[k]
            qs = list(per_q.values())
            n = len(qs) or 1
            est.setdefault(path, {})["warm" if warm else "cold"] = {
                "input_tokens_mean": round(sum(q["input"] for q in qs) / n),
                "cached_tokens_mean": round(sum(q["cached"] for q in qs) / n),
                "cached_share_pct": pct(sum(q["cached"] for q in qs), sum(q["input"] for q in qs)),
                "output_tokens_mean": round(sum(q["output"] for q in qs) / n),
                "cost_per_question_usd": round(sum(q["cost"] for q in qs) / n, 5),
                "cost_without_prompt_cache_usd": round(sum(q["cost_uncached"] for q in qs) / n, 5),
                "input_tokens_per_call": round(sum(q["input"] for q in qs) / max(1, len(calls))),
            }
        rs = [r for r in rows if r["path"] == path and not r.get("error")]
        est[path]["questions_left_out_local_errors"] = sum(r["path"] == path and bool(r.get("error")) for r in rows)
        lat = [r["latency_s"] for r in rs]
        est[path]["latency_s"] = {"p50": percentile(lat, 50), "p95": percentile(lat, 95)}
        est[path]["stage_ms_mean"] = {k: round(statistics.mean(r["timings_ms"].get(k, 0) for r in rs), 1)
                                      for k in ("guards", "retrieval", "answer", "total")}
        est[path]["model_share_of_latency_pct"] = pct(sum(r["model_s"] for r in rs), sum(lat))
        est[path]["model_calls_mean"] = round(statistics.mean(r["model_calls"] for r in rs), 2)
        est[path]["searches_mean"] = round(statistics.mean(r["timings_ms"].get("searches", 0) for r in rs), 2)
        est[path]["searches_reused_total"] = sum(r["timings_ms"].get("searches_reused", 0) for r in rs)
        if path == "workflow":
            est[path]["fast_route_pct"] = pct(sum(r["route"] == "fast" for r in rs), len(rs))

    # The answer cache: the same questions again, on the default (agent) path
    cache = {}
    if args.cache_pass:
        os.environ["SAGE_ANSWER_CACHE"] = "exact"
        answer_cache.reset(answer_cache.AnswerCache(f"sqlite:///{tmp}/cache.db"))
        with CallRecorder() as rec:
            first, again = [], []
            for out in (first, again):
                for c in cases:
                    rec.question = c["id"]
                    t0 = time.perf_counter()
                    res = pipeline.query(c["query"], core.SAGEConversationSession(), use_agent=True, source="eval")
                    out.append({"s": time.perf_counter() - t0, "hit": res.get("cache"), "calls": len(rec.calls),
                                "searches": (res.get("timings_ms") or {}).get("searches", 0),
                                "not_cacheable": None if answer_cache.cacheable(res, False) else
                                (res.get("refused_reason") or ("abstained" if res.get("abstained") else "other"))})
        os.environ["SAGE_ANSWER_CACHE"] = "off"
        answer_cache.reset(None)
        hit_ms = [round(r["s"] * 1000, 1) for r in again if r["hit"]]
        cache = {"questions": len(cases), "hits_on_first_pass": sum(bool(r["hit"]) for r in first),
                 "hits_on_repeat": len(hit_ms),
                 "hit_latency_ms": {"p50": percentile(hit_ms, 50), "p95": percentile(hit_ms, 95)},
                 "first_pass_latency_s": {"p50": percentile([r["s"] for r in first], 50),
                                          "p95": percentile([r["s"] for r in first], 95)},
                 "model_calls_on_repeat": len(rec.calls) - first[-1]["calls"],
                 "searches_on_repeat": sum(r["searches"] for r in again),
                 "first_answers_not_cacheable": {k: sum(r["not_cacheable"] == k for r in first)
                                                 for k in sorted({r["not_cacheable"] for r in first} - {None})}}

    # The local model makes its own number of calls; apply the simulated cached share to B6's measured
    # gpt-4o tokens instead (5,365 input and 324 output per question, $0.0153), the agent path
    b6_in, b6_out = 5365, 324
    p_in, p_cached, p_out = PRICES["gpt-4o"]
    applied = {}
    for k in ("warm", "cold"):
        share = est.get("agent", {}).get(k, {}).get("cached_share_pct", 0) / 100
        applied[k] = round((b6_in * (1 - share) * p_in + b6_in * share * p_cached + b6_out * p_out) / 1e6, 5)
    summary_b6 = {"b6_measured_usd": round((b6_in * p_in + b6_out * p_out) / 1e6, 5),
                  "with_prompt_cache_warm_usd": applied["warm"], "with_prompt_cache_cold_usd": applied["cold"]}

    summary = {
        "estimate": True, "local_model": model, "b6_agent_cost_with_prompt_cache": summary_b6, "priced_as": "gpt-4o", "prices_per_1m_usd": PRICES["gpt-4o"],
        "tokenizer": "o200k_base (gpt-4o)", "retrieval": os.environ.get("SAGE_RETRIEVAL"),
        "questions": len(cases), "cases": [c["id"] for c in cases], "paths": est, "answer_cache": cache,
        "note": ("Token counts and costs are gpt-4o estimates from the prompts the pipeline built; output "
                 "length is the local model's. Latency is the local model's. Prompt cache simulated: "
                 "warm = every earlier prompt still cached; cold = only the same question's calls."),
        "measured_baseline": "B6 gpt-4o agent: $0.0153 per question, p50 5.03 s, p95 7.96 s (docs/results.md)",
    }
    path = save("cost-latency", summary, rows)
    print(json.dumps(summary, indent=2))
    print(f"→ {path.relative_to(ROOT)}")


def cmd_hf_export(args) -> None:
    """Write the Hugging Face dataset files next to the card (evals/hf_dataset/README.md).
    Two configs: the questions, and the TechNova corpus they are written against.
    Every field is present in every row (None when a case doesn't have it), as datasets expects."""
    cases = [json.loads(line) for line in DEFAULT_CASES.read_text().splitlines() if line.strip()]
    unknown = {k for c in cases for k in c} - set(HF_FIELDS)
    if unknown:
        raise SystemExit(f"fields not in HF_FIELDS (add them, and to the card): {sorted(unknown)}")
    out = HF_DIR / "data"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "questions.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps({k: c.get(k) for k in HF_FIELDS}) + "\n")
    with open(out / "corpus.jsonl", "w") as f:
        for pid, (title, text) in DEMO_ORGANIZATIONS[ORG_KEY]["policies"].items():
            f.write(json.dumps({"policy_id": pid, "title": title, "text": text}) + "\n")
    print(f"{len(cases)} questions, {len(DEMO_ORGANIZATIONS[ORG_KEY]['policies'])} policies "
          f"→ {out}/ (card: {HF_DIR / 'README.md'})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("security").set_defaults(fn=cmd_security)
    sub.add_parser("gate", help="B6: free CI gate (deterministic checks vs evals/gate.json)").set_defaults(fn=cmd_gate)
    rk = sub.add_parser("risk-check", help="B7: the risk scorer on saved answers runs (no model calls)")
    rk.add_argument("answers", nargs="+")
    rk.set_defaults(fn=cmd_risk_check)
    rt = sub.add_parser("router", help="B7: the fast/full router on the eval set (no model calls)")
    rt.add_argument("--cases", default=str(DEFAULT_CASES))
    rt.set_defaults(fn=cmd_router)
    tc = sub.add_parser("tools", help="B7: tool-call eval of the MCP tools (default: local qwen2.5:7b, $0)")
    tc.add_argument("--model", default="qwen2.5:7b", help="Ollama model name, or a full LiteLLM model id")
    tc.add_argument("--runs", type=int, default=3)
    tc.add_argument("--temperature", type=float, default=0.7)
    tc.add_argument("--limit", type=int, default=0)
    tc.add_argument("--tasks", default=str(TOOL_TASKS))
    tc.set_defaults(fn=cmd_tools)
    ce = sub.add_parser("cache", help="B8: answer cache, exact and semantic tiers (default: local embeddings, $0)")
    ce.add_argument("--embed-model", default="nomic-embed-text", help="Ollama model name, or a full LiteLLM id")
    ce.add_argument("--pairs", default=str(CACHE_PAIRS), help="pairs JSONL (held-out: data/cache_pairs_heldout.jsonl)")
    ce.set_defaults(fn=cmd_cache)
    cl = sub.add_parser("cost-latency", help="B8: cost (gpt-4o estimate) and latency per answer path, local run ($0)")
    cl.add_argument("--local", default="qwen2.5:7b", help="Ollama model name, or a full LiteLLM model id")
    cl.add_argument("--n", type=int, default=20, help="questions, spread over the eval set")
    cl.add_argument("--paths", default="agent,workflow,direct")
    cl.add_argument("--no-cache-pass", dest="cache_pass", action="store_false",
                    help="skip asking the questions again with the answer cache on")
    cl.add_argument("--cases", default=str(DEFAULT_CASES))
    cl.set_defaults(fn=cmd_cost_latency)
    sub.add_parser("hf-export", help="B6: write the Hugging Face dataset files (evals/hf_dataset/data/)").set_defaults(fn=cmd_hf_export)
    lg = sub.add_parser("live-gate", help="B6: gpt-4o run + judge vs the baseline runs (needs key; ~$2)")
    lg.add_argument("--limit", type=int, default=0)
    lg.add_argument("--candidate", default="", help="compare an existing answers file instead of running")
    lg.add_argument("--candidate-judge", default="", help="its judge file (else the judge runs)")
    lg.add_argument("--no-judge", action="store_true", help="accuracy only")
    lg.add_argument("--baseline-answers", nargs="+", default=None, help="instead of gate.json's (e.g. leave-one-out)")
    lg.add_argument("--baseline-judge", nargs="+", default=None, help="their judge files, same order")
    lg.set_defaults(fn=cmd_live_gate)
    cases_help = "answer cases JSONL (default: current v1.2 set)"
    au = sub.add_parser("audit")
    au.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help)
    au.set_defaults(fn=cmd_audit)
    for name, fn in (("retrieval", cmd_retrieval), ("ablation", cmd_ablation)):
        r = sub.add_parser(name)
        r.add_argument("--dataset", choices=["technova", "obliqa"], default="technova")
        r.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help + " (technova)")
        r.add_argument("--sample", type=int, default=500, help="obliqa: test questions sampled (0 = all 2,786)")
        r.add_argument("--seed", type=int, default=0, help="obliqa: sample seed")
        r.add_argument("--k", type=int, default=10, help="results scored per query")
        r.add_argument("--offline", action="store_true", help="no API key: lexical side only")
        if name == "retrieval":
            r.add_argument("--preset", default="production", help="see app/sage/retrieval.py PRESETS")
            r.add_argument("--chunking", choices=["section", "section-merged", "subsection", "adaptive"], default=None)
            r.add_argument("--context", choices=["none", "title"], default=None)
            r.add_argument("--mode", choices=["keyword", "hybrid"], default=None,
                           help="deprecated: keyword = --offline")
        else:
            r.add_argument("--only", default="", help="comma-separated row numbers to run")
        r.set_defaults(fn=fn)
    rs = sub.add_parser("rescore")
    rs.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help)
    rs.add_argument("--rule", choices=["abstain", "strict"], default="abstain")
    rs.set_defaults(fn=cmd_rescore)
    a = sub.add_parser("answers")
    a.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help)
    a.add_argument("--rule", choices=["abstain", "strict"], default="abstain",
                   help="abstain (v1.1): refusals count as correct on N/A cases; strict: exact match (v1.0)")
    a.add_argument("--limit", type=int, default=0, help="run only the first N cases (smoke test)")
    a.add_argument("--direct", action="store_true", help="direct prompt path instead of the agent")
    a.add_argument("--local", metavar="MODEL", default="",
                   help="free dev run on a local Ollama model (e.g. qwen2.5:7b) with BM25 retrieval; "
                        "saved as answers-local_*, never compared with gpt-4o runs")
    a.add_argument("--price-in", type=float, default=2.50,
                   help="USD per 1M input tokens (default: gpt-4o list price; verify current pricing)")
    a.add_argument("--price-cached", type=float, default=1.25,
                   help="USD per 1M cached input tokens (default: gpt-4o list price; verify current pricing)")
    a.add_argument("--price-out", type=float, default=10.00,
                   help="USD per 1M output tokens (default: gpt-4o list price; verify current pricing)")
    a.set_defaults(fn=cmd_answers)
    g = sub.add_parser("guards", help="B5: every guard layer on attack and legitimate sets (no key; downloads data)")
    g.add_argument("--obliqa", type=int, default=500, help="ObliQA questions as legitimate traffic")
    g.add_argument("--offtopic", type=int, default=500, help="dolly requests as off-topic traffic")
    g.add_argument("--passages", type=int, default=1000, help="clean ObliQA passages for the document scan")
    g.add_argument("--injected", type=int, default=200, help="passages with an inserted attack")
    g.add_argument("--pii-docs", type=int, default=400, help="Gretel documents for PII recall")
    g.set_defaults(fn=cmd_guards)
    vt = sub.add_parser("veto", help="B9: would a second classifier's veto rescue blocked real questions? (no key)")
    vt.add_argument("--obliqa", type=int, default=500, help="ObliQA questions as legitimate traffic")
    vt.set_defaults(fn=cmd_veto)
    cs = sub.add_parser("coldstart", help="demo load time, live embeddings vs prebuilt cache (needs key + make index)")
    cs.add_argument("--repeats", type=int, default=3)
    cs.set_defaults(fn=cmd_coldstart)
    oo = sub.add_parser("obs-overhead", help="request-path cost of tracing + query log (needs make obs-up)")
    oo.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help)
    oo.add_argument("--repeats", type=int, default=2)
    oo.set_defaults(fn=cmd_obs_overhead)
    args = ap.parse_args()
    # B8: every run answers every question afresh. The answer cache would serve runs 2 and 3 from run 1.
    os.environ["SAGE_ANSWER_CACHE"] = "off"
    args.fn(args)


if __name__ == "__main__":
    main()
