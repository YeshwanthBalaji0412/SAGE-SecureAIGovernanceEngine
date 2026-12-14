"""Scoring rules of the retrieval benchmark (no network, no model)."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import retrieval_bench as rb  # noqa: E402
from sage.retrieval import Hit  # noqa: E402


def _res(indices, char_limit=450):
    hits = [Hit(i, 0.0) for i in indices]
    return SimpleNamespace(hits=hits, hits_all=hits, queries=["q"], char_limit=char_limit)


OBQ_CHUNKS = [{"text": "t", "policy_id": "DOC1", "section": s} for s in ("1.1", "1.2", "2.1", "3.4")]


def test_obliqa_scores_by_passage():
    case = {"id": "x", "relevant": {("DOC1", "1.2"), ("DOC1", "3.4")}}
    row = rb.score_case("obliqa", case, OBQ_CHUNKS, _res([0, 1, 2, 3]), 1.0)
    assert row["recall_at_5"] == 1.0 and row["hit_at_5"]
    assert row["rr_at_10"] == 0.5
    assert row["ap_at_10"] == (1 / 2 + 2 / 4) / 2


def test_map_counts_a_duplicate_passage_once():
    chunks = OBQ_CHUNKS + [{"text": "t", "policy_id": "DOC1", "section": "1.2"}]
    case = {"id": "x", "relevant": {("DOC1", "1.2")}}
    row = rb.score_case("obliqa", case, chunks, _res([1, 4]), 1.0)
    assert row["ap_at_10"] == 1.0


def test_technova_evidence_must_be_visible_in_what_the_model_sees():
    chunks = [{"text": "Section 4: Retention\n" + "x" * 500 + "\n4.2 Customer PII retained 7 years",
               "policy_id": "POL-DP-2025", "section": "4", "source": "POL-DP-2025.txt"},
              {"text": "Section 4: Retention\n4.2 Customer PII retained 7 years",
               "policy_id": "POL-DP-2025", "section": "4.2", "source": "POL-DP-2025.txt"}]
    case = {"id": "x", "relevant": {("POL-DP-2025", "4")},
            "evidence": {"POL-DP-2025 4.2": "4.2 Customer PII retained 7 years"}}
    cut = rb.score_case("technova", case, chunks, _res([0]), 1.0)
    shown = rb.score_case("technova", case, chunks, _res([1]), 1.0)
    assert cut["recall_at_5"] == 1.0 and cut["evidence_recall_at_5"] == 0.0   # ranked, but cut off at 450 chars
    assert shown["evidence_recall_at_5"] == 1.0


def test_technova_ground_truth_uses_the_source_file_not_the_label():
    chunk = {"text": "t", "policy_id": "POL-WRONG-2025", "section": "4.2", "source": "POL-DP-2025.txt"}
    assert rb._key("technova", chunk) == ("POL-DP-2025", "4")


def test_heading_path():
    texts = {"1.": "INTRODUCTION", "1.1": "Jurisdiction", "1.1.1": "", "1.1.1.Guidance.2.": "long " * 50}
    assert rb._heading_path("1.1.1.Guidance.2.", texts) == ["INTRODUCTION", "Jurisdiction"]


def test_bootstrap_interval_contains_the_true_difference():
    a = [0.0] * 50
    b = [1.0] * 25 + [0.0] * 25
    lo, hi = rb.bootstrap_diff(a, b)
    assert lo <= 0.5 <= hi and lo > 0
