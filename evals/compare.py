"""
Summarise repeated `answers` runs per commit: mean, min, max and spread of the
headline metrics, plus how many cases flip between runs. Use it to tell a real
change from run-to-run noise (the agent samples at temperature 0.3).

    python evals/compare.py                      # every commit with answers results
    python evals/compare.py 9e455b7 c812fa4      # only these commits (prefix match)
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
METRICS = ["risk_accuracy_pct", "expected_section_recall", "avg_tokens_per_query",
           "avg_cost_per_query_usd", "p95_latency_s"]


def load_runs(prefixes: list[str]) -> dict[str, list[dict]]:
    runs = defaultdict(list)
    for f in sorted(RESULTS.glob("answers_*.json")):
        d = json.loads(f.read_text())
        if prefixes and not any(d["commit"].startswith(p) for p in prefixes):
            continue
        runs[d["commit"]].append(d)
    return runs


def main() -> None:
    runs = load_runs(sys.argv[1:])
    if not runs:
        raise SystemExit("no answers_*.json results found")
    for commit, rs in runs.items():
        print(f"\n{commit}: {len(rs)} run(s), model {rs[0]['summary'].get('model')}")
        for m in METRICS:
            vals = [r["summary"][m] for r in rs if r["summary"].get(m) is not None]
            if not vals:
                continue
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            print(f"  {m:26s} mean {statistics.mean(vals):9.4g}   min {min(vals):9.4g}   "
                  f"max {max(vals):9.4g}   sd {sd:.3g}")
        if len(rs) > 1:
            by_case = defaultdict(set)
            for r in rs:
                for row in r["rows"]:
                    by_case[row["id"]].add(row["risk_correct"])
            flips = sorted(cid for cid, v in by_case.items() if len(v) > 1)
            print(f"  cases that flip between runs: {len(flips)} / {len(by_case)}  {flips}")


if __name__ == "__main__":
    main()
