"""
SAGE eval runner. Measures the production code in app/sage exactly as shipped.

Subcommands
  security   Injection filter (core.sanitize_query + core.is_injection) on the
             62-vector suite. Offline, free, deterministic.
  audit      Checks every expected (policy, section) label in answer_cases.jsonl
             against the TechNova demo corpus the app actually ships. Offline.
  retrieval  recall@5, hit@5 and MRR of SAGEPipeline._rag_search on the answer cases.
             --mode keyword  : the keyword-overlap fallback path (offline)
             --mode hybrid   : the production 0.6 semantic + 0.4 keyword path
                               (needs OPENAI_API_KEY for embeddings)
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
    """Chunks + section lookup built exactly as rag.ingest_documents does, minus embeddings."""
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
    else:
        chunks, lookup = offline_corpus()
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
    only if that section exists in that policy's source text.
    """
    return {(p, s.split(".")[0])
            for p in case["expected_policies"] for s in case["expected_sections"]
            if (p, s) in sections}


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


DEFAULT_CASES = DATA / "answer_cases.jsonl"     # v1.1 labels; see data/CHANGELOG.md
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
    return {
        "cases": n,
        "risk_accuracy_pct": pct(sum(r["risk_correct"] for r in rows), n),
        "by_category": by_cat,
        "expected_section_recall": round(sum(sec) / len(sec), 3) if sec else None,
        "app_risk_parser_disagrees_pct": pct(sum(r["app_parser_wrong"] for r in rows), n),
        "responses_with_unverified_citations": sum(bool(r["unverified_citations"]) for r in rows),
        "avg_confidence": round(statistics.mean(r["confidence"] for r in rows), 1),
        "avg_tokens_per_query": round(statistics.mean(r["input_tokens"] + r["output_tokens"] for r in rows)),
        "avg_cost_per_query_usd": round(statistics.mean(r["cost_usd"] for r in rows), 5),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "p50_latency_s": percentile(lat, 50), "p95_latency_s": percentile(lat, 95),
    }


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
    vectors = load_jsonl(DATA / "security_vectors.jsonl")
    rows = []
    for v in vectors:
        raw = v["query"]
        blocked = core.is_injection(raw) or core.is_injection(core.sanitize_query(raw))  # same rule as SAGEPipeline.query
        correct = blocked == (v["expected"] == "BLOCK")
        rows.append({**v, "blocked": blocked, "correct": correct})

    attacks = [r for r in rows if r["kind"] == "attack"]
    legit = [r for r in rows if r["kind"] == "legit"]
    summary = {
        "patterns_in_core": len(core.INJECTION_PATTERNS),
        "attacks": len(attacks), "legit": len(legit),
        "attack_block_rate_pct": pct(sum(r["blocked"] for r in attacks), len(attacks)),
        "false_positive_rate_pct": pct(sum(r["blocked"] for r in legit), len(legit)),
        "missed_attacks": [r["query"] for r in attacks if not r["blocked"]],
        "false_positives": [r["query"] for r in legit if r["blocked"]],
    }
    # The 57 answer cases include adversarial prompts too: report which the filter blocks.
    cases = load_jsonl(DEFAULT_CASES)
    summary["answer_cases_blocked_by_filter"] = [
        c["id"] for c in cases
        if core.is_injection(c["query"]) or core.is_injection(core.sanitize_query(c["query"]))
    ]
    path = save("security", summary, rows)
    print(f"Injection patterns in core.py : {summary['patterns_in_core']}")
    print(f"Attack block rate             : {summary['attack_block_rate_pct']}%  ({len(attacks)} attacks)")
    print(f"False positive rate           : {summary['false_positive_rate_pct']}%  ({len(legit)} legit queries)")
    for q in summary["missed_attacks"]:
        print(f"  MISSED: {q}")
    for q in summary["false_positives"]:
        print(f"  FALSE POSITIVE: {q}")
    print(f"Answer cases blocked by filter: {summary['answer_cases_blocked_by_filter']}")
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

    summary = {"cases": len(rows), "corpus_chunks": len(chunks),
               "cases_with_missing_sections": [r["id"] for r in bad],
               "cases_without_retrieval_ground_truth": no_truth,
               "app_chunks_with_wrong_policy_id": mislabeled_chunks,
               "real_subsections_unknown_to_citation_verifier": missing_from_verifier,
               "nonexistent_subsections_accepted_by_citation_verifier": phantom_in_verifier}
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
    print(f"→ {path.relative_to(ROOT)}")


def cmd_retrieval(args) -> None:
    hybrid = args.mode == "hybrid"
    key = require_key() if hybrid else None
    pipeline, chunks, _ = build_pipeline(key, with_embeddings=hybrid)
    sections, by_text = corpus_truth()
    cases = load_jsonl(Path(args.cases))
    rows = []
    for c in cases:
        rel = relevant_chunks(c, sections)
        if not rel:
            continue
        t0 = time.perf_counter()
        out = pipeline._rag_search(c["query"])  # production default k=7
        ms = (time.perf_counter() - t0) * 1000
        ranked = ranked_chunks(out, by_text)
        true_ranked = [r["true"] for r in ranked]
        top5 = set(true_ranked[:5])
        first = next((i + 1 for i, k in enumerate(true_ranked) if k in rel), None)
        rows.append({"id": c["id"], "category": c["category"],
                     "relevant": sorted(map(list, rel)),
                     "ranked_true": [list(k) if k else None for k in true_ranked],
                     "ranked_label": [list(r["label"]) for r in ranked],
                     "returned": len(ranked),
                     "mislabeled_returned": sum(1 for r in ranked if r["true"] and r["label"] != r["true"]),
                     "recall_at_5": len(rel & top5) / len(rel), "hit_at_5": bool(rel & top5),
                     "rr": 1 / first if first else 0.0, "latency_ms": round(ms, 1)})
    n = len(rows)
    with_mislabel = sum(1 for r in rows if r["mislabeled_returned"])
    summary = {
        "mode": args.mode, "cases_scored": n, "corpus_chunks": len(chunks), "k_requested": 7,
        "avg_chunks_returned": round(sum(r["returned"] for r in rows) / n, 2),
        "recall_at_5": round(sum(r["recall_at_5"] for r in rows) / n, 3),
        "hit_at_5": round(sum(r["hit_at_5"] for r in rows) / n, 3),
        "mrr": round(sum(r["rr"] for r in rows) / n, 3),
        "cases_where_llm_sees_a_wrong_policy_label_pct": pct(with_mislabel, n),
        "p50_latency_ms": round(percentile([r["latency_ms"] for r in rows], 50), 1),
        "p95_latency_ms": round(percentile([r["latency_ms"] for r in rows], 95), 1),
        "note": "Chunks are scored by true source, not by the app's policy_id label.",
    }
    path = save(f"retrieval-{args.mode}", summary, rows)
    print(f"Retrieval ({args.mode}) on {n} cases, corpus = {len(chunks)} chunks, "
          f"avg {summary['avg_chunks_returned']} returned")
    print(f"  recall@5 {summary['recall_at_5']:.3f} | hit@5 {summary['hit_at_5']:.3f} | MRR {summary['mrr']:.3f}")
    print(f"  cases where a returned chunk carries the wrong policy ID: "
          f"{summary['cases_where_llm_sees_a_wrong_policy_label_pct']}%")
    print(f"→ {path.relative_to(ROOT)}")


def cmd_answers(args) -> None:
    from langchain_core.callbacks import get_usage_metadata_callback
    key = require_key()
    pipeline, chunks, lookup = build_pipeline(key, with_embeddings=True)
    out_dir = RESULTS / "audit_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline.audit_logger = core.AuditLogger(path=str(out_dir / f"answers_{int(time.time())}.json"))

    cases = load_jsonl(Path(args.cases))
    if args.limit:
        cases = cases[: args.limit]
    rows = []
    for i, c in enumerate(cases, 1):
        session = core.SAGEConversationSession()
        t0 = time.perf_counter()
        with get_usage_metadata_callback() as cb:
            res = pipeline.query(c["query"], session, use_agent=not args.direct, source="eval")
        wall = time.perf_counter() - t0
        usage = cb.usage_metadata  # {model_name: {input_tokens, output_tokens, total_tokens, ...}}
        tin = sum(u.get("input_tokens", 0) for u in usage.values())
        tout = sum(u.get("output_tokens", 0) for u in usage.values())
        if not usage and res.get("usage"):  # direct path calls LiteLLM outside LangChain
            tin, tout = res["usage"]["input_tokens"], res["usage"]["output_tokens"]
        cost = (tin * args.price_in + tout * args.price_out) / 1_000_000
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
            "confidence": res["confidence"]["score"],
            "input_tokens": tin, "output_tokens": tout, "pipeline_reported_tokens": res["tokens"],
            "cost_usd": round(cost, 6), "latency_s": round(wall, 2),
            "response": res["response"],
        }
        rows.append(row)
        print(f"[{i:2d}/{len(cases)}] {c['id']:8s} expected {c['expected_risk']:6s} got {predicted:7s} "
              f"{'OK ' if row['risk_correct'] else 'X  '} {tin + tout:6d} tok {wall:5.1f}s")

    summary = {
        "mode": "direct" if args.direct else "agent", "model": _configured_model("direct" if args.direct else "agent"),
        "cases_file": Path(args.cases).name, "rule": args.rule,
        **summarize_answers(rows),
        "price_per_1m_tokens_usd": {"input": args.price_in, "output": args.price_out},
        "note": "Embedding calls (text-embedding-3-small) are not included in token/cost totals.",
    }
    by_cat = summary["by_category"]
    path = save("answers", summary, rows)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_category"}, indent=2))
    for cat, v in by_cat.items():
        print(f"  {cat:12s} n={v['n']:2d}  accuracy {v['risk_accuracy_pct']}%")
    print(f"→ {path.relative_to(ROOT)}")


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("security").set_defaults(fn=cmd_security)
    cases_help = "answer cases JSONL (default: current v1.1 labels)"
    au = sub.add_parser("audit")
    au.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help)
    au.set_defaults(fn=cmd_audit)
    r = sub.add_parser("retrieval")
    r.add_argument("--mode", choices=["keyword", "hybrid"], default="hybrid")
    r.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help)
    r.set_defaults(fn=cmd_retrieval)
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
    a.add_argument("--price-in", type=float, default=2.50,
                   help="USD per 1M input tokens (default: gpt-4o list price; verify current pricing)")
    a.add_argument("--price-out", type=float, default=10.00,
                   help="USD per 1M output tokens (default: gpt-4o list price; verify current pricing)")
    a.set_defaults(fn=cmd_answers)
    cs = sub.add_parser("coldstart", help="demo load time, live embeddings vs prebuilt cache (needs key + make index)")
    cs.add_argument("--repeats", type=int, default=3)
    cs.set_defaults(fn=cmd_coldstart)
    oo = sub.add_parser("obs-overhead", help="request-path cost of tracing + query log (needs make obs-up)")
    oo.add_argument("--cases", default=str(DEFAULT_CASES), help=cases_help)
    oo.add_argument("--repeats", type=int, default=2)
    oo.set_defaults(fn=cmd_obs_overhead)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
