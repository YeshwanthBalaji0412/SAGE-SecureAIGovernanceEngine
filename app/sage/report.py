"""
"What were the 10 worst answers this week, and why?" from the query log.

    cd app && python -m sage.report                 # last 7 days, top 10, real users only
    python -m sage.report --days 30 --top 20 --include-eval

Each answer gets a badness score from explicit signals, and every signal is shown
as a reason, so the ranking can be checked by eye:

    👎 from the user (+5, with their comment)   model or agent error (+5)
    citation the verifier could not find (+3)   refused: documents don't cover it (+2)
    no risk verdict in the answer (+2)          low confidence < 50 (+1)
    slow, over 15 s (+1)

Blocked injection attempts and spending-cap refusals are not answers, so they are
left out. Eval runs are left out unless --include-eval.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from typing import Dict, List

VERDICTS = {"Low", "Medium", "High", "N/A"}
SLOW_S = 15.0


def assess(row: Dict) -> Dict:
    """Badness score and human-readable reasons for one logged answer."""
    score, reasons = 0, []
    if row.get("fb_rating") == -1:
        score += 5
        comment = (row.get("fb_comment") or "").strip()
        reasons.append("👎 from the user" + (f': "{comment}"' if comment else ""))
    if row.get("refused_reason") == "error":
        score += 5
        reasons.append("model or agent error")
    if row.get("refused_reason") == "leak":
        score += 4
        reasons.append("withheld: the answer reproduced SAGE's instructions")
    unverified = row.get("unverified_citations") or []
    if unverified:  # structured answers: quotes that failed the check and were removed
        score += 3
        reasons.append("unverified citation(s): " + ", ".join(unverified[:3]))
    if row.get("refused_reason") == "no_context":
        score += 2
        reasons.append("refused: documents don't cover it")
    elif row.get("refused_reason") == "no_evidence":
        score += 2
        reasons.append("withheld: no citation could be verified")
    elif row.get("refused_reason") is None and row.get("risk_level") not in VERDICTS:
        score += 2
        reasons.append("no risk verdict in the answer")
    conf = row.get("confidence")
    if conf is not None and row.get("refused_reason") is None and conf < 50:
        score += 1
        reasons.append(f"low confidence ({conf})")
    if (row.get("latency_s") or 0) > SLOW_S:
        score += 1
        reasons.append(f"slow ({row['latency_s']:.1f} s)")
    return {"score": score, "reasons": reasons}


def is_answer(row: Dict) -> bool:
    return not row.get("blocked") and row.get("refused_reason") not in ("injection", "budget", "off_topic")


def worst(rows: List[Dict], top: int = 10) -> List[Dict]:
    scored = [{**r, **assess(r)} for r in rows if is_answer(r)]
    scored = [r for r in scored if r["score"] > 0]
    scored.sort(key=lambda r: (r["score"], r["created_at"]), reverse=True)
    return scored[:top]


def summary(rows: List[Dict]) -> Dict:
    answers = [r for r in rows if is_answer(r)]
    lat = sorted(r["latency_s"] for r in answers if r.get("latency_s"))
    p95 = lat[max(0, round(0.95 * len(lat) + 0.5) - 1)] if lat else None
    return {
        "questions": len(rows),
        "answers": len(answers),
        "blocked_or_capped": len(rows) - len(answers),   # injection, off-topic, spending cap
        "refused_off_topic": sum(r.get("refused_reason") == "off_topic" for r in rows),
        "withheld_leak": sum(r.get("refused_reason") == "leak" for r in answers),
        "thumbs_up": sum(r.get("fb_rating") == 1 for r in rows),
        "thumbs_down": sum(r.get("fb_rating") == -1 for r in rows),
        "refused_no_context": sum(r.get("refused_reason") == "no_context" for r in answers),
        "withheld_no_evidence": sum(r.get("refused_reason") == "no_evidence" for r in answers),
        "errors": sum(r.get("refused_reason") == "error" for r in answers),
        "p50_latency_s": round(statistics.median(lat), 2) if lat else None,
        "p95_latency_s": round(p95, 2) if p95 else None,
        "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 4),
        "users": len({r["client_hash"] for r in rows if r.get("client_hash")}),
    }


def main(argv=None) -> int:
    from sage import observability as obs
    from sage import store

    ap = argparse.ArgumentParser(description="Worst answers from the SAGE query log")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--include-eval", action="store_true", help="include eval-run questions")
    args = ap.parse_args(argv)

    if not store.enabled():
        print("SAGE_DATABASE_URL is not set: there is no query log to read.", file=sys.stderr)
        return 1
    sources = None if args.include_eval else ["ui", "api", "app"]
    rows = store.get_store().recent(days=args.days, include_sources=sources)
    s = summary(rows)
    print(f"Last {args.days} days ({'all sources' if args.include_eval else 'users only'}): "
          f"{s['questions']} questions from {s['users']} clients, {s['answers']} answered, "
          f"👍 {s['thumbs_up']} / 👎 {s['thumbs_down']}, {s['refused_no_context']} refused, "
          f"{s['withheld_no_evidence']} withheld, "
          f"{s['errors']} errors, p50/p95 {s['p50_latency_s']}/{s['p95_latency_s']} s, ${s['cost_usd']}")
    bad = worst(rows, args.top)
    if not bad:
        print("No answers with a problem signal in this window.")
        return 0
    print(f"\nWorst {len(bad)}:")
    for i, r in enumerate(bad, 1):
        when = r["created_at"].strftime("%Y-%m-%d %H:%M")
        q = " ".join((r.get("question") or "").split())
        print(f"\n{i:2d}. [{r['score']}] {when}  {r['source']}  risk={r.get('risk_level')}  "
              f"prompt={r.get('prompt_version')}")
        print(f"    Q: {q[:160]}{'…' if len(q) > 160 else ''}")
        print(f"    why: {'; '.join(r['reasons'])}")
        if r.get("retrieved"):
            print(f"    retrieved: {', '.join(r['retrieved'][:5])}")
        link = obs.trace_url(r.get("trace_id")) or r.get("trace_id")
        if link:
            print(f"    trace: {link}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
