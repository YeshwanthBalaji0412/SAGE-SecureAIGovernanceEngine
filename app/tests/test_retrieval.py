"""B3 retrieval: BM25, RRF, the v1 scorer, reranking, query rewriting, chunking,
document extraction and embedding batching. No network and no model download."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from sage import llm, rag, retrieval
from sage.core import SAGEPipeline
from sage.retrieval import BM25, PRESETS, Retriever, format_context, rrf, tokenize


def chunk(text, pid="POL-AA-2025", sec="1", **kw):
    return {"text": text, "policy_id": pid, "section": sec, "chunk_id": f"{pid}-{sec}", **kw}


class FakeCollection:
    """ChromaDB-shaped stand-in: distances given per chunk index, nearest first."""

    def __init__(self, distances):
        self.distances = distances

    def query(self, query_texts, n_results, include=None):
        order = sorted(range(len(self.distances)), key=lambda i: self.distances[i])[:n_results]
        return {"ids": [[f"chunk_{i:05d}" for i in order]],
                "distances": [[self.distances[i] for i in order]],
                "documents": [[None for _ in order]], "metadatas": [[{} for _ in order]]}


# ── tokenizer, BM25, RRF ─────────────────────────────────────────────────────

def test_tokenize_keeps_codes_and_drops_stopwords():
    assert tokenize("Is the I-983 form required under §4.2 for AES-256 keys?") == \
        ["i-983", "form", "required", "under", "4.2", "aes-256", "key"]


def test_bm25_prefers_rare_matching_terms():
    bm = BM25(["vpn required on public wifi", "laptop policy", "vpn vpn vpn", "encryption at rest"])
    top = [i for i, _ in bm.top("public wifi vpn", 4)]
    assert top[0] == 0 and 3 not in top          # doc 3 shares no term
    assert bm.scores("nothing matches") == {}


def test_bm25_length_normalisation():
    bm = BM25(["mfa", "mfa " + "filler " * 50])
    s = bm.scores("mfa")
    assert s[0] > s[1]


def test_rrf_rewards_agreement():
    fused = [i for i, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[0] == 1 and fused.index(3) < fused.index(2)


# ── Retriever ────────────────────────────────────────────────────────────────

CHUNKS = [chunk("Remote work from any US location requires prior written manager approval.", sec="3"),
          chunk("Customer PII retained no longer than 7 years after end of relationship.", "POL-DP-2025", "4"),
          chunk("MFA is mandatory for all remote access to company systems.", "POL-IS-2025", "2"),
          chunk("Public Wi-Fi without VPN is strictly prohibited.", "POL-IS-2025", "4")]


def test_hybrid_fuses_vector_and_bm25():
    # vector side ranks chunk 2 first; BM25 ranks chunk 1 first ("retained", "pii")
    col = FakeCollection([0.9, 0.5, 0.2, 1.95])
    r = Retriever(CHUNKS, col, PRESETS["hybrid"])
    res = r.search("how long is customer PII retained", k=3)
    idx = [h.index for h in res.hits]
    assert set(idx[:2]) == {1, 2}
    assert 3 not in idx  # beyond the vector distance cutoff and no shared term


def test_lexical_only_without_collection():
    r = Retriever(CHUNKS, None, PRESETS["hybrid"])
    assert [h.index for h in r.search("public wifi vpn").hits][0] == 3


def test_no_candidates_gives_the_no_context_signal():
    r = Retriever(CHUNKS, None, PRESETS["bm25"])
    res = r.search("zebra quantum")
    assert res.hits == [] and format_context(CHUNKS, res) == retrieval.NO_CONTEXT_SIGNAL


def test_rerank_orders_by_cross_encoder_score():
    class Fake:
        def score(self, q, passages):
            return [10.0 if "VPN" in p else 0.0 for p in passages]
    r = Retriever(CHUNKS, FakeCollection([0.1, 0.2, 0.3, 0.4]),
                  PRESETS["hybrid-rerank"], reranker_factory=lambda name: Fake())
    res = r.search("remote access rules", k=2)
    assert res.hits[0].index == 3 and res.hits[0].detail["rerank"] == 10.0


def test_reranker_sees_context_but_model_does_not():
    seen = []

    class Fake:
        def score(self, q, passages):
            seen.extend(passages)
            return [0.0] * len(passages)
    chunks = [chunk("Requires prior written manager approval.", context="REMOTE WORK POLICY (POL-RW-2025)")]
    r = Retriever(chunks, None, PRESETS["hybrid-rerank"], reranker_factory=lambda n: Fake())
    res = r.search("manager approval")
    assert seen[0].startswith("REMOTE WORK POLICY") and "REMOTE WORK" not in format_context(chunks, res)


def test_rewrite_adds_queries_and_fails_open(monkeypatch):
    retrieval._REWRITE_CACHE.clear()
    calls = []

    def fake_complete(role, messages, api_key=None, max_tokens=0, temperature_=None):
        calls.append((role, temperature_))
        return SimpleNamespace(text='Sure: ["public wifi vpn requirement", "remote access MFA"]')
    monkeypatch.setattr(llm, "complete", fake_complete)
    r = Retriever(CHUNKS, None, retrieval.RetrievalConfig(vector=False, expand="rewrite"))
    res = r.search("can I work from a cafe?")
    assert res.queries == ["can I work from a cafe?", "public wifi vpn requirement", "remote access MFA"]
    assert calls == [("rewrite", 0.0)]
    r.search("can I work from a cafe?")
    assert len(calls) == 1  # cached

    monkeypatch.setattr(llm, "complete", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    assert retrieval.rewrite_query("another question", None) == []


def test_v1_preset_matches_v1_scoring():
    """0.6 x (1 - d/2) + 0.4 x normalised overlap, deduplicated by (policy, section)."""
    col = FakeCollection([0.4, 1.0, 1.2, 1.95])
    r = Retriever(CHUNKS, col, PRESETS["v1"])
    res = r.search("customer PII retained", k=7)
    by = {h.index: h.score for h in res.hits}
    assert by[1] == pytest.approx(0.6 * (1 - 1.0 / 2) + 0.4 * 1.0)
    assert by[0] == pytest.approx(0.6 * (1 - 0.4 / 2))
    assert 3 not in by


def test_v1_contact_queries_get_more_chunks_and_characters():
    many = [chunk(f"contact information line {i} " + "x" * 900, sec=str(i)) for i in range(12)]
    res = Retriever(many, None, PRESETS["v1"]).search("what is the phone number", k=7)
    assert len(res.hits) == 10 and res.char_limit == 1000


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("SAGE_RETRIEVAL", "v1")
    monkeypatch.setenv("SAGE_RETRIEVAL_RERANK", "minilm")
    cfg = retrieval.config_from_env()
    assert cfg.fusion == "weighted" and cfg.rerank == "minilm"
    monkeypatch.setenv("SAGE_RETRIEVAL", "nope")
    with pytest.raises(ValueError):
        retrieval.config_from_env()


def test_pipeline_falls_back_to_bm25_when_a_stage_fails(monkeypatch):
    p = SAGEPipeline(api_key="", system_prompt="", section_lookup={}, collection=None, chunks=CHUNKS)
    monkeypatch.setattr(p.retriever, "search", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("model missing")))
    out = p._rag_search("public wifi vpn")
    assert out.startswith("[1] POL-IS-2025 §4")


def test_search_without_rerank_skips_the_model():
    r = Retriever(CHUNKS, None, PRESETS["hybrid-rerank"],
                  reranker_factory=lambda n: pytest.fail("reranker loaded"))
    assert r.search("public wifi vpn", rerank=False).hits[0].index == 3


def test_agent_gate_skips_rerank_but_direct_path_keeps_it(monkeypatch):
    p = SAGEPipeline(api_key="", system_prompt="", section_lookup={}, collection=None, chunks=CHUNKS)
    calls = []
    monkeypatch.setattr(p, "_rag_search", lambda q, k=7, rerank=True: calls.append(rerank) or "[1] X §1\nt")
    monkeypatch.setattr(p, "_get_agent", lambda: (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(llm, "complete", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop")))
    from sage.core import SAGEConversationSession
    p.query("is vpn needed on public wifi?", SAGEConversationSession(), use_agent=True)
    p.query("is vpn needed on public wifi?", SAGEConversationSession(), use_agent=False)
    assert calls == [False, True]


# ── chunking and extraction ──────────────────────────────────────────────────

DOC = """TRAVEL POLICY (POL-TR-2025)
Effective Date: January 1, 2025

Section 1: Purpose
Sets the rules for business travel.

Section 2: Booking
Intro text for booking.
2.1 Flights must be booked through the travel portal.
2.2 Hotels above $250 per night need manager approval
    and a written reason.

Section 3: Expenses
3.1 Receipts are required for every expense.
"""


def test_subsection_chunks_carry_their_heading():
    chunks, _, _ = rag.chunk_documents([(DOC.encode(), "travel.txt")], "subsection", "none")
    secs = [c["section"] for c in chunks]
    assert secs == ["0", "1", "2", "2.1", "2.2", "3.1"]   # "0": the preamble (title, effective date), as in v1
    c22 = chunks[4]
    assert c22["text"].startswith("Section 2: Booking\n2.2 Hotels") and "written reason" in c22["text"]
    assert chunks[2]["text"] == "Section 2: Booking\nIntro text for booking."
    assert all(c["policy_id"] == "POL-TR-2025" and c["source"] == "travel.txt" for c in chunks)


def test_preamble_is_merged_into_the_first_section():
    chunks, _, _ = rag.chunk_documents([(DOC.encode(), "travel.txt")], "section-merged", "none")
    assert [c["section"] for c in chunks] == ["1", "2", "3"]
    assert chunks[0]["text"].startswith("TRAVEL POLICY (POL-TR-2025)\nEffective Date") and "Section 1: Purpose" in chunks[0]["text"]


def test_adaptive_splits_only_sections_longer_than_shown():
    long_doc = DOC.replace("2.2 Hotels", "2.15 " + "Long clause. " * 40 + "\n2.2 Hotels")
    chunks, _, _ = rag.chunk_documents([(long_doc.encode(), "travel.txt")], "adaptive", "none")
    secs = [c["section"] for c in chunks]
    assert "2.2" in secs and "3" in secs and "3.1" not in secs  # section 3 is short: kept whole


def test_title_context(monkeypatch):
    chunks, _, _ = rag.chunk_documents([(DOC.encode(), "travel.txt")], "section", "title")
    assert {c["context"] for c in chunks} == {"TRAVEL POLICY (POL-TR-2025)"}
    assert retrieval.index_text(chunks[1]).startswith("TRAVEL POLICY (POL-TR-2025)\n\nSection 1")


def test_default_modes_from_env(monkeypatch):
    assert rag.chunking_mode() == "section-merged" and rag.context_mode() == "none"
    assert retrieval.PRESETS["production"] == retrieval.PRESETS["hybrid"]
    monkeypatch.setenv("SAGE_CHUNKING", "pages")
    with pytest.raises(ValueError):
        rag.chunking_mode()


def test_html_keeps_headings_lists_tables_and_drops_scripts():
    html = b"""<html><head><style>p{}</style><script>alert(1)</script></head><body>
    <nav>Home | About</nav><h2>Section 4: Network</h2><p>4.1 VPN   required.</p>
    <ul><li>Public Wi-Fi</li></ul><table><tr><th>Item</th><th>Limit</th></tr>
    <tr><td>Hotel</td><td>$250</td></tr></table><footer>(c) 2025</footer></body></html>"""
    text = rag.extract_text_from_file(html, "rules.html")
    assert text.split("\n") == ["Section 4: Network", "4.1 VPN required.", "- Public Wi-Fi",
                                "Item\tLimit", "Hotel\t$250"]


def test_pdf_chunks_record_their_page(monkeypatch):
    pages = ["POLICY (POL-PG-2025)\nSection 1: Scope\nApplies to everyone in the company.",
             "Section 2: Rules\nNo tailgating at any door of the office."]
    monkeypatch.setattr(rag, "extract_pdf_pages", lambda b: pages)
    chunks, _, _ = rag.chunk_documents([(b"%PDF", "p.pdf")], "section", "none")
    assert {c["section"]: c["page"] for c in chunks} == {"1": 1, "2": 2}


# ── embedding requests ───────────────────────────────────────────────────────

def test_embeddings_are_batched_and_truncated(monkeypatch):
    sent = []

    def fake_embedding(model, input, api_key=None):
        sent.append(list(input))
        return SimpleNamespace(data=[{"index": i, "embedding": [float(len(t))]} for i, t in enumerate(input)],
                               usage=SimpleNamespace(prompt_tokens=1))
    monkeypatch.setattr(llm.litellm, "embedding", fake_embedding)
    monkeypatch.setattr(llm, "EMBED_BATCH", 3)
    texts = ["a", "b", "c", "d", "x" * (llm.EMBED_MAX_CHARS + 50)]
    out = llm.LiteLLMEmbeddingFunction()(texts)
    assert [len(b) for b in sent] == [3, 2]
    assert len(sent[1][1]) == llm.EMBED_MAX_CHARS
    assert [v[0] for v in out] == [1, 1, 1, 1, llm.EMBED_MAX_CHARS]


def test_cache_holds_a_matrix_and_merges_new_vectors(tmp_path):
    c = llm.EmbeddingCache()
    with c.recording():
        c.remember("m", "one", [1.0, 2.0])
    path = c.save(tmp_path / "e.npz")
    c2 = llm.EmbeddingCache(path, dtype="float32")
    with c2.recording():
        c2.remember("m", "two", [3.0, 4.0])
    c2.save(path)
    c3 = llm.EmbeddingCache(path)
    assert c3.get("m", "one") == [1.0, 2.0] and c3.get("m", "two") == [3.0, 4.0] and len(c3) == 2


def test_large_corpus_is_added_in_chromadb_sized_batches(monkeypatch):
    def fake_embedding(model, input, api_key=None):
        return SimpleNamespace(data=[{"index": i, "embedding": [1.0, float(i % 7)]} for i in range(len(input))],
                               usage=SimpleNamespace(prompt_tokens=1))
    monkeypatch.setattr(llm.litellm, "embedding", fake_embedding)
    chunks = [chunk(f"clause {i}", sec=str(i)) for i in range(6000)]
    col = rag.build_chromadb_collection(chunks, "")
    assert col is not None and col.count() == 6000
    assert col.get(ids=["chunk_05999"])["metadatas"][0]["section"] == "5999"
