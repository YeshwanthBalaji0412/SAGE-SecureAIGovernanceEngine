"""Tests for the eval scoring rules (no network)."""
import json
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
