"""
Retrieval benchmark: one scorer for every retrieval setting on two corpora.

  technova  The built-in demo corpus the answer cases are written against
            (3 policies; 24 section chunks or 58 subsection chunks), 52 cases.
  obliqa    ObliQA (RegNLP, Apache-2.0): 40 ADGM financial-regulation documents,
            13,012 non-empty passages, questions labelled with the passages that
            answer them. A fixed, seeded sample of the test split is used.

A setting is (preset, chunking, context); see app/sage/retrieval.py and
app/sage/rag.py. Retrieval runs through sage.retrieval.Retriever, the same
object SAGEPipeline uses, over a ChromaDB collection built by
rag.build_chromadb_collection, the same function the app uses.

Embeddings come from evals/cache/embeddings.npz when present (filled on first
use; delete it to re-embed), so a repeated run makes no embedding call and is
deterministic. Query rewrites are LLM calls (temperature 0) and are cached in
evals/cache/rewrites.json for the same reason.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
EVALS = ROOT / "evals"
CACHE = EVALS / "cache"
OBLIQA_DIR = EVALS / "data" / "obliqa"
sys.path.insert(0, str(ROOT / "app"))

from sage import llm, rag, retrieval  # noqa: E402

# ── ObliQA download (pinned) ─────────────────────────────────────────────────

OBLIQA_FILES = {
    # Hugging Face dataset RegNLP/ObliQA, revision 53d87b5b (questions + gold passages)
    "ObliQA_test.json": (
        "https://huggingface.co/datasets/RegNLP/ObliQA/resolve/"
        "53d87b5b72f9450c56e90cbde216885c8021dbf7/ObliQA/ObliQA_test.json",
        "cdca623b02f248ca736c2c2d98e9b6bebe4a82708f7984ef8f80f9fcd797e1b1"),
    # GitHub RegNLP/ObliQADataset, commit c1b2c3c0 (the 40 documents as passages)
    "StructuredRegulatoryDocuments.zip": (
        "https://github.com/RegNLP/ObliQADataset/raw/"
        "c1b2c3c04aee1f6ce75f76106ce13af672d48e02/StructuredRegulatoryDocuments.zip",
        "7f31af52e9bfacabfbe1f73c5bbd860afd93dd2aab72f05cb0608dd39ea1205d"),
    "DocumentMap.rtf": (
        "https://github.com/RegNLP/ObliQADataset/raw/"
        "c1b2c3c04aee1f6ce75f76106ce13af672d48e02/scripts/DocumentMap.rtf",
        None),
}


def fetch_obliqa() -> Path:
    """Download the pinned ObliQA files into evals/data/obliqa (git-ignored) and verify them."""
    OBLIQA_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in OBLIQA_FILES.items():
        path = OBLIQA_DIR / name
        if not path.exists():
            print(f"downloading {name} ...", flush=True)
            with urllib.request.urlopen(url, timeout=120) as r:
                path.write_bytes(r.read())
        if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            path.unlink()
            raise SystemExit(f"{name}: checksum mismatch; deleted, run again")
    docs = OBLIQA_DIR / "docs"
    if not docs.exists():
        with zipfile.ZipFile(OBLIQA_DIR / "StructuredRegulatoryDocuments.zip") as z:
            for m in z.namelist():
                if m.startswith("StructuredRegulatoryDocuments/") and m.endswith(".json"):
                    target = docs / Path(m).name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(m))
    return OBLIQA_DIR


def obliqa_titles() -> Dict[int, str]:
    """Document ID -> its longest name in DocumentMap.rtf ("Anti-Money Laundering ... (AML)")."""
    rtf = (OBLIQA_DIR / "DocumentMap.rtf").read_text(errors="replace")
    titles = {}
    for m in re.finditer(r"(\d+):\s*\[(.*?)\]", rtf, re.S):
        names = re.findall(r'"([^"]+)"', m.group(2))
        if names:
            titles[int(m.group(1))] = max(names, key=len)
    return titles


def _heading_path(pid: str, texts: Dict[str, str]) -> List[str]:
    """Texts of the passage's ancestors that look like headings ("1." INTRODUCTION > "1.1" Jurisdiction)."""
    parts = [p for p in pid.split(".") if p]
    out = []
    for n in range(1, len(parts)):
        for cand in (".".join(parts[:n]), ".".join(parts[:n]) + "."):
            t = texts.get(cand, "").strip()
            if t and len(t) <= 150:
                out.append(t)
                break
    return out


def obliqa_corpus(context: str) -> List[Dict]:
    """Every non-empty passage as a chunk; context "title" = document title > heading path."""
    fetch_obliqa()
    titles = obliqa_titles()
    chunks = []
    for f in sorted((OBLIQA_DIR / "docs").glob("*.json"), key=lambda p: int(p.stem)):
        passages = json.loads(f.read_text())
        texts = {p["PassageID"]: p.get("Passage") or "" for p in passages}
        for p in passages:
            text = (p.get("Passage") or "").strip()
            if not text:
                continue
            doc = int(p["DocumentID"])
            c = {"text": text, "policy_id": f"DOC{doc}", "section": p["PassageID"],
                 "chunk_id": p["ID"], "doc_title": titles.get(doc, f"Document {doc}")}
            if context == "title":
                c["context"] = " > ".join([c["doc_title"]] + _heading_path(p["PassageID"], texts))
            elif context != "none":
                raise ValueError(context)
            chunks.append(c)
    return chunks


def obliqa_cases(n: int, seed: int = 0) -> List[Dict]:
    """A fixed random sample of n test questions (all 2,786 if n <= 0)."""
    fetch_obliqa()
    qs = json.loads((OBLIQA_DIR / "ObliQA_test.json").read_text())
    if 0 < n < len(qs):
        qs = random.Random(seed).sample(qs, n)
    return [{"id": q["QuestionID"], "query": q["Question"], "group": q.get("Group"),
             "relevant": {(f"DOC{int(p['DocumentID'])}", p["PassageID"]) for p in q["Passages"]}}
            for q in qs]


# ── TechNova ground truth ────────────────────────────────────────────────────

ORG = "technova"


def technova_corpus(chunking: str, context: str) -> Tuple[List[Dict], Dict[str, str]]:
    chunks, lookup, _ = rag.chunk_documents(rag.demo_files(ORG), chunking, context)
    return chunks, lookup


def technova_evidence() -> Dict[Tuple[str, str], str]:
    """
    (policy, section) -> a line of the source text that proves it is visible:
    the subsection line itself ("4.2 Customer PII retained ..."), or for a
    top-level section the first line after its heading.
    """
    ev = {}
    for pid, (_, text) in rag.DEMO_ORGANIZATIONS[ORG]["policies"].items():
        lines = text.split("\n")
        for i, line in enumerate(lines):
            s = line.strip()
            m = re.match(r"^(?:Section\s+)?(\d+(?:\.\d+)?)\b", s)
            if not m:
                continue
            sec = m.group(1)
            if s.startswith("Section"):
                nxt = next((x.strip() for x in lines[i + 1:] if x.strip()), "")
                ev.setdefault((pid, sec), nxt)
            else:
                ev.setdefault((pid, sec), s)
    return ev


def technova_cases(cases_path: Path) -> List[Dict]:
    ev = technova_evidence()
    out = []
    for c in (json.loads(x) for x in cases_path.read_text().splitlines() if x.strip()):
        named = [tuple(x.split(" ", 1)) for x in c.get("expected_clauses", [])]     # v1.2: explicit pairs
        pairs = [(p, s) for p, s in (named or [(p, s) for p in c["expected_policies"] for s in c["expected_sections"]])
                 if (p, s) in ev]
        if not pairs:
            continue
        out.append({"id": c["id"], "query": c["query"], "category": c["category"],
                    "relevant": {(p, s.split(".")[0]) for p, s in pairs},       # section level, as in v1
                    "evidence": {f"{p} {s}": ev[(p, s)] for p, s in pairs}})  # exact lines to be visible
    return out


EVIDENCE_BUDGET = 1500   # characters; about what v1 showed in its top 5 (see results.md, B3)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


# ── running a setting ────────────────────────────────────────────────────────

class Bench:
    """Builds (and caches) corpora and collections, runs settings, scores them."""

    def __init__(self, api_key: Optional[str], offline: bool = False):
        self.api_key = api_key
        self.offline = offline
        self._collections: Dict[tuple, object] = {}
        self.cache_path = CACHE / "embeddings.npz"
        self.cache = llm.EmbeddingCache(self.cache_path if self.cache_path.exists() else None, dtype="float32")
        llm.reset_embedding_cache(self.cache)
        self.rewrites_path = CACHE / "rewrites.json"
        if self.rewrites_path.exists():
            retrieval._REWRITE_CACHE.update(json.loads(self.rewrites_path.read_text()))
        self.embed_calls = 0
        real = llm.litellm.embedding

        def counting(*a, **kw):
            self.embed_calls += 1
            return real(*a, **kw)
        llm.litellm.embedding = counting

    def save_caches(self) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        if self.cache._new:
            self.cache.save(self.cache_path)
        self.rewrites_path.write_text(json.dumps(retrieval._REWRITE_CACHE, indent=0, sort_keys=True))

    def corpus(self, dataset: str, chunking: str, context: str):
        key = (dataset, chunking, context)
        if key not in self._collections:
            chunks = obliqa_corpus(context) if dataset == "obliqa" else technova_corpus(chunking, context)[0]
            col = None
            if not self.offline:
                with self.cache.recording():
                    col = rag.build_chromadb_collection(chunks, self.api_key)
                if col is None:
                    raise SystemExit("collection build failed (see the error above)")
            self._collections[key] = (chunks, col)
        return self._collections[key]

    def run(self, dataset: str, cases: List[Dict], preset: str, chunking: str = "section",
            context: str = "none", k: int = 10, label: str = "", **overrides) -> Dict:
        cfg = replace(retrieval.PRESETS[preset], **overrides)
        if self.offline:
            cfg = replace(cfg, vector=False)
        chunks, col = self.corpus(dataset, chunking, context)
        r = retrieval.Retriever(chunks, col, cfg, api_key=self.api_key)
        rows = []
        calls0 = self.embed_calls
        with self.cache.recording():
            for c in cases:
                t0 = time.perf_counter()
                # scored on the first k; 20 for the budget metric. v1's weighted scorer fetches
                # 2k semantic candidates, so it runs at k itself to stay exactly v1.
                res = r.search(c["query"], k if cfg.fusion == "weighted" else max(k, 20))
                ms = (time.perf_counter() - t0) * 1000
                res.hits_all = res.hits
                res.hits = res.hits[:k]
                rows.append(score_case(dataset, c, chunks, res, ms))
        self.save_caches()
        summary = summarize(dataset, rows)
        summary.update({"label": label or cfg.label(), "preset": preset, "config": cfg.__dict__,
                        "chunking": chunking, "context": context, "corpus_chunks": len(chunks),
                        "k": k, "embedding_calls_during_search": self.embed_calls - calls0})
        return {"summary": summary, "rows": rows}


def _key(dataset: str, chunk: Dict) -> Tuple[str, str]:
    if dataset == "obliqa":
        return (chunk["policy_id"], chunk["section"])
    true_pid = Path(chunk["source"]).stem          # one demo file = one policy
    return (true_pid, chunk["section"].split(".")[0])


def score_case(dataset: str, case: Dict, chunks: List[Dict], res, ms: float) -> Dict:
    keys = [_key(dataset, chunks[h.index]) for h in res.hits]
    rel = case["relevant"]
    first = next((i + 1 for i, k in enumerate(keys) if k in rel), None)
    row = {"id": case["id"], "returned": len(keys), "latency_ms": round(ms, 1),
           "ranked": [list(k) for k in keys], "queries": res.queries,
           "recall_at_5": len(rel & set(keys[:5])) / len(rel),
           "recall_at_10": len(rel & set(keys[:10])) / len(rel),
           "hit_at_5": bool(rel & set(keys[:5])),
           "rr_at_10": 1 / first if first and first <= 10 else 0.0}
    # MAP@10: precision at each rank holding a new relevant item, over min(|rel|, 10)
    seen, hits, ap = set(), 0, 0.0
    for i, k in enumerate(keys[:10], start=1):
        if k in rel and k not in seen:
            seen.add(k)
            hits += 1
            ap += hits / i
    row["ap_at_10"] = ap / min(len(rel), 10)
    if "evidence" in case:
        shown = _norm(" ".join(chunks[h.index]["text"][:res.char_limit] for h in res.hits[:5]))
        found = {name: _norm(line)[:60] in shown for name, line in case["evidence"].items()}
        row["evidence_recall_at_5"] = sum(found.values()) / len(found)
        row["evidence_missing"] = [n for n, ok in found.items() if not ok]
        row["context_chars_top5"] = sum(min(len(chunks[h.index]["text"]), res.char_limit) for h in res.hits[:5])
        # Same question at an equal amount of text: chunks in rank order until EVIDENCE_BUDGET characters
        parts, used = [], 0
        for h in getattr(res, "hits_all", res.hits):
            if used >= EVIDENCE_BUDGET:
                break
            t = chunks[h.index]["text"][:res.char_limit][:EVIDENCE_BUDGET - used]
            parts.append(t)
            used += len(t)
        shown_b = _norm(" ".join(parts))
        row["evidence_recall_at_budget"] = sum(_norm(line)[:60] in shown_b
                                               for line in case["evidence"].values()) / len(case["evidence"])
        row["category"] = case.get("category")
    return row


def summarize(dataset: str, rows: List[Dict]) -> Dict:
    n = len(rows)
    lat = sorted(r["latency_ms"] for r in rows)
    s = {"dataset": dataset, "cases": n,
         "recall_at_5": round(sum(r["recall_at_5"] for r in rows) / n, 3),
         "recall_at_10": round(sum(r["recall_at_10"] for r in rows) / n, 3),
         "hit_at_5": round(sum(r["hit_at_5"] for r in rows) / n, 3),
         "mrr_at_10": round(sum(r["rr_at_10"] for r in rows) / n, 3),
         "map_at_10": round(sum(r["ap_at_10"] for r in rows) / n, 3),
         "p50_latency_ms": lat[n // 2] if n else None,
         "p95_latency_ms": lat[min(n - 1, int(n * 0.95))] if n else None}
    if rows and "evidence_recall_at_5" in rows[0]:
        s["evidence_recall_at_5"] = round(sum(r["evidence_recall_at_5"] for r in rows) / n, 3)
        s["avg_context_chars_top5"] = round(sum(r["context_chars_top5"] for r in rows) / n)
        s["evidence_recall_at_1500_chars"] = round(sum(r["evidence_recall_at_budget"] for r in rows) / n, 3)
    return s


def bootstrap_diff(a: List[float], b: List[float], iters: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95% paired bootstrap interval for mean(b) - mean(a) over the same cases."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return round(diffs[int(iters * 0.025)], 3), round(diffs[int(iters * 0.975)], 3)
