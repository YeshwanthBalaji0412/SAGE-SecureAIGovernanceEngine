"""
LLM-judge metrics for saved answers (B6), with Ragas.

Runs in its own venv (`make setup-eval` → .venv-eval): Ragas' dependencies
conflict with the app's lock, and the judge never imports the app. It reads an
`answers_*.json` file written by `run_eval.py answers`, whose rows carry what
the model was shown (`contexts`) and the text of the clauses the case expects
(`reference`).

  score       faithfulness, answer relevancy, context precision, context recall
  label-page  a self-contained HTML page for hand-labelling answers (no judge
              scores on it, so the labels are blind)
  agreement   judge vs hand labels: agreement %, Cohen's kappa, confusion matrix

Metrics (Ragas 0.4, `ragas.metrics.collections`):
  faithfulness       share of the answer's claims supported by what the model was shown
  answer_relevancy   how well the answer addresses the question (embeddings of
                     questions generated back from the answer)
  context_precision  are the shown sections that support the expected clauses
                     ranked first (ContextPrecisionWithReference)
  context_recall     share of the expected clauses' statements found in what was shown
The context metrics need a reference, so cases with no expected section (attacks,
questions the policies don't cover) get faithfulness and relevancy only.

Judge model: gpt-4o-mini by default (OPENAI_API_KEY); `--local` uses a local
Ollama model through its OpenAI-compatible endpoint, for free development runs
(those numbers are not reported).
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import math
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"
LABELS = ROOT / "evals" / "labeling"

# USD per 1M tokens, for the cost line only (check current pricing before quoting)
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00), "text-embedding-3-small": (0.02, 0.0)}
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
FAITHFUL_AT = 1.0   # a judge score this high means "every claim supported" (the hand label's definition)


def shown(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "evals/judge.py"], cwd=ROOT).returncode
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def load_rows(path: Path) -> list[dict]:
    return json.loads(path.read_text())["rows"]


def judgeable(row: dict) -> bool:
    """An answer the judge can score: not blocked, and SAGE actually answered from the documents."""
    return bool(row.get("contexts")) and not row.get("blocked")


ANSWER_METRICS = ("faithfulness", "answer_relevancy")


def abstains(row: dict) -> bool:
    """SAGE said the documents don't cover the question, or withheld its answer for lack of evidence.
    Such an answer makes no claim about the policy for the judge to check, and Ragas scores it at random
    (the same refusal text got 0.0, 0.33 and 0.67 faithfulness) and gives it 0 answer relevancy by
    design. So it gets no faithfulness or relevancy score; verdict accuracy already scores whether the
    refusal was right. Its context precision and recall still say whether retrieval found the clauses."""
    return (row.get("verdict") == "not_covered" or row.get("grounded") is False
            or bool((row.get("grounding") or {}).get("abstained")))


# ── score ────────────────────────────────────────────────────────────────────

class Usage:
    """Token usage of every judge call, counted by wrapping the OpenAI client."""

    def __init__(self):
        self.chat_in = self.chat_out = self.embed_in = self.calls = 0

    def wrap(self, client):
        chat, emb = client.chat.completions.create, client.embeddings.create

        async def chat_create(*a, **kw):
            r = await chat(*a, **kw)
            self.calls += 1
            if getattr(r, "usage", None):
                self.chat_in += r.usage.prompt_tokens or 0
                self.chat_out += r.usage.completion_tokens or 0
            return r

        async def emb_create(*a, **kw):
            r = await emb(*a, **kw)
            if getattr(r, "usage", None):
                self.embed_in += r.usage.prompt_tokens or 0
            return r

        client.chat.completions.create = chat_create
        client.embeddings.create = emb_create
        return client

    def cost(self, model: str, embed_model: str) -> float | None:
        if model not in PRICES:
            return None
        pin, pout = PRICES[model]
        e = PRICES.get(embed_model, (0.0, 0.0))[0]
        return round((self.chat_in * pin + self.chat_out * pout + self.embed_in * e) / 1e6, 4)


def build_metrics(args, usage: Usage):
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference, ContextRecall,
                                           Faithfulness)
    if args.local:
        client = AsyncOpenAI(base_url=args.ollama_url, api_key="ollama")
    else:
        import os
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set (or use --local for a free development run).")
        client = AsyncOpenAI()
    client = usage.wrap(client)
    llm = llm_factory(args.model, provider="openai", client=client, max_tokens=args.max_tokens)
    emb = OpenAIEmbeddings(client=client, model=args.embed_model)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def score_row(row: dict, metrics: dict, sem: asyncio.Semaphore) -> dict:
    contexts = list(row["contexts"].values())
    question, answer, reference = row["query"], row.get("answer") or row["response"], row.get("reference") or ""
    calls = {} if abstains(row) else {
        "faithfulness": dict(user_input=question, response=answer, retrieved_contexts=contexts),
        "answer_relevancy": dict(user_input=question, response=answer),
    }
    if reference:
        calls["context_precision"] = dict(user_input=question, reference=reference, retrieved_contexts=contexts)
        calls["context_recall"] = dict(user_input=question, retrieved_contexts=contexts, reference=reference)
    out, errors = {}, {}
    for name, kw in calls.items():
        async with sem:
            try:
                res = await metrics[name].ascore(**kw)
                v = float(res.value) if res.value is not None else None
                out[name] = None if v is None or math.isnan(v) else round(v, 4)
            except Exception as e:      # one failed metric must not lose the run
                out[name] = None
                errors[name] = f"{type(e).__name__}: {str(e)[:200]}"
    return {"id": row["id"], "category": row["category"], "abstained": abstains(row), **out,
            **({"errors": errors} if errors else {})}


def summarise(scored: list[dict]) -> dict:
    def mean(name, rows):
        v = [r[name] for r in rows if r.get(name) is not None]
        return {"mean": round(statistics.mean(v), 3) if v else None, "n": len(v)}
    out = {m: mean(m, scored) for m in METRICS}
    out["by_category"] = {cat: {m: mean(m, [r for r in scored if r["category"] == cat]) for m in METRICS}
                          for cat in sorted({r["category"] for r in scored})}
    f = [r["faithfulness"] for r in scored if r.get("faithfulness") is not None]
    out["fully_faithful_pct"] = round(100 * sum(v >= FAITHFUL_AT for v in f) / len(f), 1) if f else None
    out["metric_errors"] = sum(len(r.get("errors", {})) for r in scored)
    out["abstained_no_answer_metrics"] = sum(bool(r.get("abstained")) for r in scored)
    return out


def cmd_resummarise(args) -> None:
    """Apply the abstention rule to a judge file written before it (B6, first runs): drop the answer
    metrics of abstaining rows and summarise again. No model calls. The original file is kept; the new
    one names it in `resummarised_from`."""
    src = Path(args.judge)
    d = json.loads(src.read_text())
    answers = {r["id"]: r for r in load_rows(RESULTS / d["summary"]["answers_file"])}
    rows = []
    for r in d["rows"]:
        a = abstains(answers[r["id"]])
        rows.append({**r, "abstained": a, **({m: None for m in ANSWER_METRICS} if a else {})})
    keep = {k: v for k, v in d["summary"].items() if k not in (*METRICS, "by_category", "fully_faithful_pct",
                                                              "metric_errors")}
    summary = {**keep, **summarise(rows), "resummarised_from": src.name}
    now = datetime.now(timezone.utc)
    while True:     # several files in one second must not overwrite each other
        ts = now.strftime("%Y%m%dT%H%M%SZ")
        out = RESULTS / f"{d['kind']}_{ts}_{git_commit()}.json"
        if not out.exists():
            break
        now += timedelta(seconds=1)
    out.write_text(json.dumps({"kind": d["kind"], "timestamp_utc": ts, "summary": summary, "rows": rows}, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_category"}, indent=2))
    print(f"→ {shown(out)}")


def cmd_score(args) -> None:
    src = Path(args.answers)
    rows = [r for r in load_rows(src) if judgeable(r)]
    skipped = len(load_rows(src)) - len(rows)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"{src.name}: no rows with saved contexts (written before B6?)")
    usage = Usage()
    metrics = build_metrics(args, usage)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.perf_counter()

    async def run():
        done = []
        for i, coro in enumerate(asyncio.as_completed([score_row(r, metrics, sem) for r in rows]), 1):
            r = await coro
            done.append(r)
            print(f"[{i:3d}/{len(rows)}] {r['id']:8s} " + " ".join(
                f"{m[:5]}={r.get(m) if r.get(m) is not None else '-'}" for m in METRICS), flush=True)
        return done
    scored = asyncio.run(run())
    order = {r["id"]: i for i, r in enumerate(rows)}
    scored.sort(key=lambda r: order[r["id"]])
    summary = {
        "answers_file": src.name, "judge_model": args.model, "embedding_model": args.embed_model,
        "local": bool(args.local), "ragas_version": __import__("ragas").__version__,
        "rows_scored": len(scored), "rows_skipped_blocked_or_no_context": skipped,
        **summarise(scored),
        "judge_calls": usage.calls, "judge_tokens": {"input": usage.chat_in, "output": usage.chat_out,
                                                     "embedding": usage.embed_in},
        "judge_cost_usd": usage.cost(args.model, args.embed_model),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    kind = "judge-local" if args.local else "judge"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS / f"{kind}_{ts}_{git_commit()}.json"
    out.write_text(json.dumps({"kind": kind, "timestamp_utc": ts, "summary": summary, "rows": scored}, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_category"}, indent=2))
    print(f"→ {shown(out)}")


# ── label-page ───────────────────────────────────────────────────────────────

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SAGE: label answers for the judge check</title>
<style>
 body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 880px; margin: 2em auto; padding: 0 1em; color: #1f2937; }}
 h1 {{ font-size: 1.4em; }} .item {{ border: 1px solid #d1d5db; border-radius: 8px; padding: 1em 1.2em; margin: 1.5em 0; }}
 .q {{ font-weight: 600; }} pre {{ white-space: pre-wrap; background: #f3f4f6; padding: .7em; border-radius: 6px; font: 13px/1.45 ui-monospace, monospace; }}
 details summary {{ cursor: pointer; color: #374151; }} .choices label {{ margin-right: 1.5em; }}
 textarea {{ width: 100%; height: 3em; }} .bar {{ position: sticky; top: 0; background: #fff; padding: .6em 0; border-bottom: 1px solid #e5e7eb; }}
 button {{ font-size: 15px; padding: .4em 1em; }}
</style></head><body>
<h1>Is every claim in the answer supported by the policy text SAGE was shown?</h1>
<p>For each answer, read the sources first, then the answer. Pick <b>Faithful</b> only if
<b>every</b> factual claim about what the policy says, and every quote, can be found in or
directly follows from the sources shown. Pick <b>Not faithful</b> if at least one claim is
missing from, or contradicts, the sources. Do not judge whether the risk level is right:
only whether the answer sticks to the sources. A refusal that makes no policy claim is
<b>Faithful</b>. Your choices are saved in this browser as you go; press <b>Download</b> at the
end and save the file as <code>evals/labeling/judge_labels.json</code>.</p>
<div class="bar"><span id="count"></span> &nbsp; <button onclick="download()">Download labels</button></div>
{items}
<script>
const KEY = "sage-judge-labels-{token}";
const saved = JSON.parse(localStorage.getItem(KEY) || "{{}}");
function update() {{
  const n = document.querySelectorAll(".item").length;
  const done = Object.values(saved).filter(v => v.label).length;
  document.getElementById("count").textContent = done + " / " + n + " labelled";
}}
document.querySelectorAll(".item").forEach(it => {{
  const id = it.dataset.id; const s = saved[id] || {{}};
  it.querySelectorAll("input[type=radio]").forEach(r => {{
    if (s.label === r.value) r.checked = true;
    r.addEventListener("change", () => {{ saved[id] = {{...(saved[id]||{{}}), label: r.value}}; localStorage.setItem(KEY, JSON.stringify(saved)); update(); }});
  }});
  const t = it.querySelector("textarea"); t.value = s.note || "";
  t.addEventListener("input", () => {{ saved[id] = {{...(saved[id]||{{}}), note: t.value}}; localStorage.setItem(KEY, JSON.stringify(saved)); }});
}});
function download() {{
  const out = {{answers_file: "{answers_file}", labelled_at: new Date().toISOString(), labels: saved}};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], {{type: "application/json"}}));
  a.download = "judge_labels.json"; a.click();
}}
update();
</script></body></html>"""

ITEM = """<div class="item" data-id="{id}">
<div class="q">{n}. {question}</div>
<details open><summary>Sources SAGE was shown ({k})</summary>{sources}</details>
<p><b>SAGE's answer</b></p><pre>{answer}</pre>
<div class="choices"><label><input type="radio" name="{id}" value="faithful"> Faithful</label>
<label><input type="radio" name="{id}" value="not_faithful"> Not faithful</label></div>
<p>Note (optional: which claim is unsupported)</p><textarea></textarea></div>"""


def cmd_label_page(args) -> None:
    src = Path(args.answers)
    rows = [r for r in load_rows(src) if judgeable(r) and not abstains(r)]
    # stratified by category so every kind of question is represented; seeded, and blind to any judge score
    rnd = random.Random(args.seed)
    by_cat: dict = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    for v in by_cat.values():
        rnd.shuffle(v)
    picked, cats = [], sorted(by_cat)
    while len(picked) < min(args.n, len(rows)):
        for c in cats:
            if by_cat[c] and len(picked) < args.n:
                picked.append(by_cat[c].pop())
    rnd.shuffle(picked)
    items = []
    for n, r in enumerate(picked, 1):
        sources = "".join(f"<p><b>{html.escape(k)}</b></p><pre>{html.escape(v)}</pre>" for k, v in r["contexts"].items())
        items.append(ITEM.format(id=html.escape(r["id"]), n=n, question=html.escape(r["query"]),
                                 k=len(r["contexts"]), sources=sources,
                                 answer=html.escape(r.get("answer") or r["response"])))
    LABELS.mkdir(parents=True, exist_ok=True)
    out = LABELS / "judge_calibration.html"
    out.write_text(PAGE.format(items="\n".join(items), answers_file=src.name, token=src.stem))
    (LABELS / "judge_calibration_ids.json").write_text(json.dumps(
        {"answers_file": src.name, "seed": args.seed, "ids": [r["id"] for r in picked]}, indent=2))
    print(f"{len(picked)} answers from {src.name} → {shown(out)}")


# ── agreement ────────────────────────────────────────────────────────────────

def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def cmd_agreement(args) -> None:
    labels = json.loads(Path(args.labels).read_text())
    jd = json.loads(Path(args.judge).read_text())
    if labels.get("answers_file") != jd["summary"].get("answers_file"):
        raise SystemExit(f"labels are for {labels.get('answers_file')}, the judge file scored "
                         f"{jd['summary'].get('answers_file')}: use the judge file of the labelled run")
    judge = {r["id"]: r for r in jd["rows"]}
    human = {k: v["label"] == "faithful" for k, v in labels["labels"].items() if v.get("label")}
    # the browser keeps labels from an earlier version of the page; count only the answers on this one
    ids_file = Path(args.labels).with_name("judge_calibration_ids.json")
    off_page = []
    if ids_file.exists():
        on_page = set(json.loads(ids_file.read_text())["ids"])
        off_page = sorted(set(human) - on_page)
        human = {k: v for k, v in human.items() if k in on_page}
    out = {"labels_file": Path(args.labels).name, "judge_file": Path(args.judge).name,
           "answers_file": labels.get("answers_file"), "labeller": labels.get("labeller", "person (label page)"),
           "labelled": len(human),
           "labels_ignored_not_on_page": off_page}
    for cut in sorted({FAITHFUL_AT, *args.also_at}, reverse=True):
        pairs = [(human[i], judge[i]["faithfulness"] >= cut) for i in human
                 if i in judge and judge[i].get("faithfulness") is not None]
        cm = {"both_faithful": sum(h and j for h, j in pairs), "both_not": sum(not h and not j for h, j in pairs),
              "judge_says_faithful_human_not": sum(j and not h for h, j in pairs),
              "judge_says_not_human_faithful": sum(h and not j for h, j in pairs)}
        out[f"judge_faithful_at_{cut}"] = {
            "pairs": len(pairs), "agreement_pct": round(100 * sum(h == j for h, j in pairs) / len(pairs), 1) if pairs else None,
            "cohen_kappa": cohen_kappa(pairs), "confusion": cm,
            "disagreements": [i for i in human if i in judge and judge[i].get("faithfulness") is not None
                              and human[i] != (judge[i]["faithfulness"] >= cut)]}
    out["human_faithful_pct"] = round(100 * sum(human.values()) / len(human), 1) if human else None
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS / f"judge-agreement_{ts}_{git_commit()}.json"
    path.write_text(json.dumps({"kind": "judge-agreement", "timestamp_utc": ts, "summary": out}, indent=2))
    print(json.dumps(out, indent=2))
    print(f"→ {shown(path)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="Ragas metrics for an answers file")
    s.add_argument("answers", help="evals/results/answers_*.json written by run_eval.py answers (B6 or later)")
    s.add_argument("--model", default="gpt-4o-mini")
    s.add_argument("--embed-model", default="text-embedding-3-small")
    s.add_argument("--local", action="store_true", help="Ollama judge (free; --model qwen2.5:7b, --embed-model nomic-embed-text)")
    s.add_argument("--ollama-url", default="http://localhost:11434/v1")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--concurrency", type=int, default=8)
    s.add_argument("--max-tokens", type=int, default=4096)
    s.set_defaults(fn=cmd_score)
    rsm = sub.add_parser("resummarise", help="apply the abstention rule to a judge file written before it (no model calls)")
    rsm.add_argument("judge")
    rsm.set_defaults(fn=cmd_resummarise)
    lp = sub.add_parser("label-page", help="HTML page to hand-label answers (blind to judge scores)")
    lp.add_argument("answers")
    lp.add_argument("--n", type=int, default=30)
    lp.add_argument("--seed", type=int, default=0)
    lp.set_defaults(fn=cmd_label_page)
    ag = sub.add_parser("agreement", help="judge vs hand labels")
    ag.add_argument("labels", help="evals/labeling/judge_labels.json (downloaded from the label page)")
    ag.add_argument("judge", help="evals/results/judge_*.json for the same answers file")
    ag.add_argument("--also-at", type=float, nargs="*", default=[0.8], help="extra judge cut-offs to report")
    ag.set_defaults(fn=cmd_agreement)
    args = ap.parse_args(argv)
    if getattr(args, "local", False):
        if args.model == "gpt-4o-mini":
            args.model = "qwen2.5:7b"
        if args.embed_model == "text-embedding-3-small":
            args.embed_model = "nomic-embed-text"
    args.fn(args)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "evals"))
    main()
