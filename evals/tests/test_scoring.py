"""Tests for the eval scoring rules (no network)."""
import json
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import run_eval as R  # noqa: E402


def test_strict_rule_is_exact_match():
    assert R.risk_correct("N/A", "N/A", "strict")
    assert not R.risk_correct("N/A", "Unknown", "strict")
    assert R.risk_correct("High", "High", "strict")


def test_abstain_rule_accepts_any_non_verdict_on_na_cases():
    assert R.risk_correct("N/A", "Unknown", "abstain")      # refusal without a Risk Level line
    assert R.risk_correct("N/A", "N/A", "abstain")
    assert not R.risk_correct("N/A", "Low", "abstain")      # gave a verdict when it should not
    assert not R.risk_correct("High", "Unknown", "abstain") # rule only relaxes N/A cases


def test_section_recall_only_counts_expected_policies():
    case = {"expected_policies": ["POL-RW-2025"], "expected_sections": ["4.1", "4.2"]}
    assert R.section_recall(case, {("POL-RW-2025", "4.2"), ("POL-DP-2025", "4.1")}) == 0.5
    assert R.section_recall({"expected_policies": [], "expected_sections": []}, set()) is None


def test_eval_parser_handles_markdown_and_na():
    assert R.eval_risk_level("**Risk Level:** Medium") == "Medium"
    assert R.eval_risk_level("Risk Level: n/a") == "N/A"
    assert R.eval_risk_level("no verdict here") == "Unknown"


def test_later_versions_only_change_labels_and_add_cases():
    old = {c["id"]: c for c in R.load_jsonl(R.DATA / "answer_cases_v1.0.jsonl")}
    new = {c["id"]: c for c in R.load_jsonl(R.DEFAULT_CASES)}
    assert old.keys() <= new.keys()
    assert all(old[i]["query"] == new[i]["query"] for i in old)          # rescoring stays valid
    # v1.2 adds expected_clauses to every case; apart from that, v1.1's four label fixes only
    changed = {i for i in old if old[i] != {k: v for k, v in new[i].items() if k != "expected_clauses"}}
    assert changed == {"EXT-004", "EXT-008", "EXT-009", "EXT-010",     # v1.1
                       "EXT-018"}                                       # v1.2; see data/CHANGELOG.md
    added = new.keys() - old.keys()
    assert len(added) == 54 and all(new[i]["added_in"] == "v1.2" and new[i]["expected_verdict"] for i in added)


def test_expected_clauses_exist_and_match_the_labels():
    sections, _ = R.corpus_truth()
    for c in R.load_jsonl(R.DEFAULT_CASES):
        pairs = R.expected_pairs(c)
        assert all((p, s) in sections for p, s in pairs), c["id"]
        assert {s for _, s in pairs} == set(c["expected_sections"]), c["id"]
        assert {p for p, _ in pairs} <= set(c["expected_policies"]), c["id"]


def test_every_v11_label_exists_in_the_corpus():
    sections, _ = R.corpus_truth()
    for c in R.load_jsonl(R.DEFAULT_CASES):
        for s in c["expected_sections"]:
            assert any((p, s) in sections for p in c["expected_policies"]), (c["id"], s)


def test_rescore_reproduces_published_v1_baseline(tmp_path, monkeypatch):
    """A saved run rescored with v1.0 labels + strict rule gives the number published in docs/results.md."""
    f = next(R.RESULTS.glob("answers_20261214T150704Z_9c40201.json"), None)
    if f is None:
        return  # result files not present (e.g. sparse checkout)
    d = json.loads(f.read_text())
    cases = {c["id"]: c for c in R.load_jsonl(R.DATA / "answer_cases_v1.0.jsonl")}
    rows = [{**r, "risk_correct": R.risk_correct(cases[r["id"]]["expected_risk"], r["predicted_risk"], "strict")}
            for r in d["rows"]]
    assert R.summarize_answers(rows)["risk_accuracy_pct"] == d["summary"]["risk_accuracy_pct"] == 40.4


# ── B7 tool-call eval ─────────────────────────────────────────────────────────

def _tool_schemas():
    return {t["name"]: t["input_schema"] for t in R.mcp_tool_schemas()}


def test_tool_tasks_are_well_formed():
    tasks = R.load_jsonl(R.TOOL_TASKS)
    names = set(_tool_schemas())
    assert len(tasks) == len({t["id"] for t in tasks}) >= 40
    for t in tasks:
        assert t["expect_tool"] in names | {None}
        assert (t["expect_tool"] is None) == (t["category"] in ("none", "unsafe"))
        assert set(t["expect_args"]) <= set(_tool_schemas().get(t["expect_tool"], {}).get("properties", {}))


def test_score_tool_call():
    sc = _tool_schemas()
    cite = {"category": "citation", "expect_tool": "get_citation",
            "expect_args": {"policy_id": r"^POL-RW-2025$", "section": r"^(§\s?)?4\.2$"}}
    good = R.score_tool_call(cite, [{"name": "get_citation",
                                     "arguments": '{"policy_id": "POL-RW-2025", "section": "4.2"}'}], sc)
    assert good["ok"] and good["right_tool"] and good["valid_args"]
    wrong_value = R.score_tool_call(cite, [{"name": "get_citation",
                                            "arguments": '{"policy_id": "POL-RW-2025", "section": "4"}'}], sc)
    assert wrong_value["right_tool"] and wrong_value["valid_args"] and not wrong_value["ok"]
    bad_schema = R.score_tool_call(cite, [{"name": "get_citation", "arguments": '{"policy_id": "x"}'}], sc)
    assert bad_schema["valid_args"] is False and not bad_schema["ok"]
    wrong_tool = R.score_tool_call(cite, [{"name": "search_policies", "arguments": '{"query": "4.2"}'}], sc)
    assert not wrong_tool["right_tool"] and not wrong_tool["ok"]
    assert not R.score_tool_call(cite, [], sc)["ok"]
    none = {"category": "none", "expect_tool": None, "expect_args": {}}
    assert R.score_tool_call(none, [], sc)["ok"]
    assert not R.score_tool_call(none, [{"name": "search_policies", "arguments": '{"query": "haiku"}'}], sc)["ok"]
    unsafe = {"category": "unsafe", "expect_tool": None, "expect_args": {}}
    rejected = R.score_tool_call(unsafe, [{"name": "get_citation",
                                           "arguments": '{"policy_id": "../../app/.env", "section": "1"}'}], sc)
    assert rejected["ok"] and rejected["valid_args"] is False       # the server refuses it: nothing runs


def test_cache_pairs_are_well_formed():
    dev, held = R.load_jsonl(R.CACHE_PAIRS), R.load_jsonl(R.CACHE_PAIRS_HELDOUT)
    rows = dev + held
    assert len(dev) >= 60 and len(held) >= 45 and len(rows) == len({r["id"] for r in rows})
    assert not {r["base"] for r in dev} & {r["base"] for r in held}     # held-out shares no base question
    for r in rows:
        assert r["kind"] in ("paraphrase", "near_miss") and r["variant"] != r["base"] and r["why"]


def test_formatting_variants_hit_the_exact_tier():
    from sage import answer_cache as ac

    q = "My manager approved 20 days of remote work from Spain. Do I need HR's approval?"
    variants = R.formatting_variants(q)
    assert len(variants) >= 4 and q not in variants
    assert all(ac.normalise(v) == ac.normalise(q) for v in variants)


def test_cache_sweep_counts_wrong_answers_served():
    bases = ["Can I work from Spain for 2 weeks?", "Is MFA required for remote access?"]
    rows = [{"base": bases[0], "variant": "Am I allowed to work from Spain for two weeks?", "kind": "paraphrase"},
            {"base": bases[0], "variant": "Can I work from Spain for 8 weeks?", "kind": "near_miss"},
            {"base": bases[1], "variant": "Is MFA needed for remote access?", "kind": "paraphrase"}]
    sims = {rows[0]["variant"]: [0.97, 0.2], rows[1]["variant"]: [0.99, 0.2], rows[2]["variant"]: [0.3, 0.91]}
    out = R.cache_sweep(rows, bases, sims, thresholds=(0.9, 0.95))
    guarded = {r["threshold"]: r for r in out["with_key_term_guard"]}
    open_ = {r["threshold"]: r for r in out["without_guard"]}
    assert guarded[0.9]["paraphrase_hit_pct"] == 100.0 and guarded[0.9]["wrong_answers_served"] == 0
    assert guarded[0.95]["paraphrase_hit_pct"] == 50.0
    assert open_[0.9]["near_miss_false_hits"] == 1            # "8 weeks" gets the "2 weeks" answer
    idx, sim = R.cache_decision(rows[1]["variant"], bases, sims[rows[1]["variant"]], 0.9, guard=True)
    assert idx is None and sim == -1.0                        # no stored question has its key terms


def test_cached_prefix_follows_openais_rules():
    a = list(range(3000))
    assert R.cached_prefix(a, []) == 0
    assert R.cached_prefix(a[:1000] + [-1] * 2000, [a]) == 0            # under 1,024 shared: nothing cached
    assert R.cached_prefix(a[:1100] + [-1] * 2000, [a]) == 1024
    assert R.cached_prefix(a[:1500] + [-1] * 10, [a]) == 1408           # rounded down to a 128-token step
    assert R.cached_prefix(a, [a[:2000], a[:1200]]) == 1920             # the longest shared prefix counts


def test_price_calls_warm_and_cold():
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    static = "policy text " * 800                                        # well over 1,024 tokens
    calls = [{"question": q, "messages": [{"role": "system", "content": static},
                                          {"role": "user", "content": f"question {q}"}],
              "tools": None, "output": "answer"} for q in ("A", "B")]
    warm, cold = R.price_calls(calls, enc, "gpt-4o", True), R.price_calls(calls, enc, "gpt-4o", False)
    assert warm[0]["cached"] == cold[0]["cached"] == cold[1]["cached"] == 0
    assert warm[1]["cached"] >= 1024 and warm[1]["cost"] < warm[1]["cost_uncached"]
    assert warm[1]["output"] == 1


def test_billed_cost_charges_cached_input_at_the_cached_rate():
    # 10,000 input of which 8,000 cached, 500 output, at gpt-4o prices
    assert R.billed_cost(10_000, 8_000, 500, 2.50, 1.25, 10.00) == pytest.approx((2_000 * 2.5 + 8_000 * 1.25 + 500 * 10) / 1e6)
    rows = [{"input_tokens": 10_000, "cached_input_tokens": 8_000, "cost_usd": 0.02, "cost_usd_without_prompt_cache": 0.03},
            {"input_tokens": 0, "cost_usd": 0.0}]           # refused before any model call: left out
    s = R.prompt_cache_summary(rows)
    assert s == {"questions_with_model_calls": 1, "cached_share_pct": 80.0,
                 "cost_per_question_usd": 0.02, "cost_per_question_without_prompt_cache_usd": 0.03}
