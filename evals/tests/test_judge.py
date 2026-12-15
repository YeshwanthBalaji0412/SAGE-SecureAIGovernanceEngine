"""B6: judge bookkeeping, label page and the v1.2 scoring helpers (no model, no Ragas needed)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import judge  # noqa: E402
import run_eval  # noqa: E402


def _answers(tmp_path, rows):
    p = tmp_path / "answers_x.json"
    p.write_text(json.dumps({"summary": {}, "rows": rows}))
    return p


def _row(i, cat="single_hop", blocked=False, contexts=True):
    return {"id": f"C{i:02d}", "category": cat, "query": f"question {i} <b>", "response": f"Answer: {i}",
            "answer": f"answer {i} & more", "blocked": blocked,
            "contexts": {"POL-IS-2025 §4": "4.1 VPN <required>"} if contexts else {}, "reference": "4.1 VPN"}


def test_cohen_kappa():
    assert judge.cohen_kappa([(True, True), (False, False)] * 5) == 1.0
    assert judge.cohen_kappa([(True, False), (False, True)] * 5) == -1.0
    assert judge.cohen_kappa([]) is None


def test_only_answered_rows_are_judged():
    assert judge.judgeable(_row(1))
    assert not judge.judgeable(_row(2, blocked=True))
    assert not judge.judgeable(_row(3, contexts=False))


def test_label_page_is_blind_stratified_and_escaped(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "LABELS", tmp_path / "labeling")
    cats = ["single_hop", "multi_hop", "adversarial"]
    src = _answers(tmp_path, [_row(i, cats[i % 3]) for i in range(40)] + [_row(99, blocked=True)])
    judge.main(["label-page", str(src), "--n", "9"])
    page = (tmp_path / "labeling" / "judge_calibration.html").read_text()
    ids = json.loads((tmp_path / "labeling" / "judge_calibration_ids.json").read_text())["ids"]
    assert len(ids) == 9 and "C99" not in ids
    picked_cats = {cats[int(i[1:]) % 3] for i in ids}
    assert picked_cats == set(cats)                       # every category represented
    assert "&lt;b&gt;" in page and "question 1 <b>" not in page         # user text is escaped
    assert "&lt;required&gt;" in page and "faithfulness" not in page   # sources too; no judge scores


def test_agreement(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "RESULTS", tmp_path)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"answers_file": "answers_x.json", "labels": {
        "A": {"label": "faithful"}, "B": {"label": "not_faithful"}, "C": {"label": "faithful"},
        "D": {"label": "not_faithful", "note": "made up a rule"}, "E": {}}}))
    jf = tmp_path / "judge.json"
    jf.write_text(json.dumps({"summary": {"answers_file": "answers_x.json"},
                              "rows": [{"id": "A", "faithfulness": 1.0}, {"id": "B", "faithfulness": 0.5},
                                       {"id": "C", "faithfulness": 0.85}, {"id": "D", "faithfulness": 1.0}]}))
    judge.main(["agreement", str(labels), str(jf)])
    out = json.loads(next(tmp_path.glob("judge-agreement_*.json")).read_text())["summary"]
    at1 = out["judge_faithful_at_1.0"]
    assert out["labelled"] == 4 and at1["pairs"] == 4 and at1["agreement_pct"] == 50.0
    assert sorted(at1["disagreements"]) == ["C", "D"]
    assert out["judge_faithful_at_0.8"]["agreement_pct"] == 75.0

    # labels kept by the browser from an earlier page are not counted
    for f in tmp_path.glob("judge-agreement_*.json"):
        f.unlink()
    (tmp_path / "judge_calibration_ids.json").write_text(json.dumps({"ids": ["A", "B", "D"]}))
    judge.main(["agreement", str(labels), str(jf)])
    out = json.loads(next(tmp_path.glob("judge-agreement_*.json")).read_text())["summary"]
    assert out["labelled"] == 3 and out["labels_ignored_not_on_page"] == ["C"]

    # labels of one run against the judge file of another: refused
    jf.write_text(json.dumps({"summary": {"answers_file": "answers_y.json"}, "rows": []}))
    with pytest.raises(SystemExit):
        judge.main(["agreement", str(labels), str(jf)])


def test_verdict_correct():
    assert run_eval.verdict_correct("violates", "violates")
    assert not run_eval.verdict_correct("violates", "requires_action")
    assert run_eval.verdict_correct("not_covered", None)          # a refusal or a block
    assert run_eval.verdict_correct(None, "complies") is None     # v1.1 cases have no expected verdict


def test_reference_text_is_the_expected_clauses():
    from sage.rag import chunk_documents, demo_files
    chunks, _, _ = chunk_documents(demo_files("technova"), scan=False)
    ref = run_eval.reference_text({"expected_policies": ["POL-IS-2025", "POL-DP-2025"],
                                   "expected_sections": ["4.2", "6.1"],
                                   "expected_clauses": ["POL-IS-2025 4.2", "POL-IS-2025 6.1", "POL-DP-2025 6.1"]},
                                  chunks)
    assert "Public Wi-Fi without VPN is STRICTLY PROHIBITED" in ref          # IS 4.2
    assert "Personal devices used for work must be enrolled in MDM" in ref   # IS 6.1
    assert "Suspected breach must be reported to InfoSec within 24 hours" in ref  # DP 6.1
    assert "Customer PII retained" not in ref                                 # DP 4.2 is a different clause
    assert run_eval.reference_text({"expected_policies": [], "expected_sections": []}, chunks) == ""


def _run(tmp_path, name, correct, faith=None):
    rows = [{"id": f"C{i}", "risk_correct": c, "verdict_correct": c} for i, c in enumerate(correct)]
    p = tmp_path / name
    p.write_text(json.dumps({"rows": rows}))
    j = None
    if faith is not None:
        j = tmp_path / ("judge_" + name)
        j.write_text(json.dumps({"rows": [{"id": f"C{i}", "faithfulness": f, "context_recall": 1.0}
                                          for i, f in enumerate(faith)]}))
    return p, j


def test_live_compare_flags_only_drops_outside_noise(tmp_path):
    base = [_run(tmp_path, f"b{k}.json", [True] * 40 + [False] * 20, [1.0] * 60) for k in range(3)]
    same, same_j = _run(tmp_path, "same.json", [True] * 40 + [False] * 20, [1.0] * 60)
    out = run_eval.live_compare(same, [b for b, _ in base], same_j, [j for _, j in base])
    assert out["passed"] and out["risk_accuracy"]["diff"] == 0 and out["faithfulness"]["ci95"] == [0.0, 0.0]
    worse, worse_j = _run(tmp_path, "worse.json", [False] * 30 + [True] * 10 + [False] * 20, [0.5] * 60)
    out = run_eval.live_compare(worse, [b for b, _ in base], worse_j, [j for _, j in base])
    assert not out["passed"] and out["risk_accuracy"]["significant_drop"] and out["faithfulness"]["significant_drop"]
    assert out["faithfulness"]["info_only"]
    assert out["risk_accuracy"]["drop_over_3_points_info_only"]
    one_case, _ = _run(tmp_path, "one.json", [False] + [True] * 39 + [False] * 20)
    out = run_eval.live_compare(one_case, [b for b, _ in base])      # one flipped case: noise, not a drop
    assert out["passed"] and not out["risk_accuracy"]["significant_drop"]
    # faithfulness alone dropping is reported, not a failure (judge not reliable enough to gate)
    unfaithful, unfaithful_j = _run(tmp_path, "unf.json", [True] * 40 + [False] * 20, [0.2] * 60)
    out = run_eval.live_compare(unfaithful, [b for b, _ in base], unfaithful_j, [j for _, j in base])
    assert out["faithfulness"]["significant_drop"] and out["passed"]


def test_hf_export_writes_every_case_with_every_field(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "HF_DIR", tmp_path)
    run_eval.cmd_hf_export(None)
    rows = [json.loads(line) for line in (tmp_path / "data" / "questions.jsonl").read_text().splitlines()]
    n_cases = sum(1 for line in run_eval.DEFAULT_CASES.read_text().splitlines() if line.strip())
    assert len(rows) == n_cases
    assert all(set(r) == set(run_eval.HF_FIELDS) for r in rows)
    corpus = [json.loads(line) for line in (tmp_path / "data" / "corpus.jsonl").read_text().splitlines()]
    assert {c["policy_id"] for c in corpus} == {"POL-RW-2025", "POL-DP-2025", "POL-IS-2025"}


def test_abstaining_answers_get_no_answer_metrics_and_are_not_labelled(tmp_path, monkeypatch):
    refusal = {**_row(1), "verdict": "not_covered"}
    withheld = {**_row(2), "verdict": "violates", "grounding": {"abstained": True}}
    answered = {**_row(3), "verdict": "violates", "grounded": True}
    assert judge.abstains(refusal) and judge.abstains(withheld) and not judge.abstains(answered)

    monkeypatch.setattr(judge, "RESULTS", tmp_path)
    (tmp_path / "answers_x.json").write_text(json.dumps({"rows": [refusal, withheld, answered]}))
    old = {"kind": "judge", "summary": {"answers_file": "answers_x.json", "judge_cost_usd": 0.1},
           "rows": [{"id": r["id"], "category": r["category"], "faithfulness": 0.0, "answer_relevancy": 0.0,
                     "context_recall": 1.0} for r in (refusal, withheld, answered)]}
    (tmp_path / "judge_old.json").write_text(json.dumps(old))
    judge.cmd_resummarise(type("A", (), {"judge": str(tmp_path / "judge_old.json")})())
    new = json.loads(max(tmp_path.glob("judge_2*.json")).read_text())
    s = new["summary"]
    assert s["faithfulness"]["n"] == 1 and s["context_recall"]["n"] == 3
    assert s["abstained_no_answer_metrics"] == 2 and s["judge_cost_usd"] == 0.1
    assert s["resummarised_from"] == "judge_old.json"
    judge.cmd_resummarise(type("A", (), {"judge": str(tmp_path / "judge_old.json")})())
    assert len(list(tmp_path.glob("judge_2*.json"))) == 2   # same second, no overwrite
