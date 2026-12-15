"""
Retrieval for SAGE: find the passages a question needs, in rank order.

Every stage is a setting, so the ablation in evals/ runs exactly the code the
app runs, and each step can be measured on its own:

    candidates  vector (ChromaDB cosine)  and/or  lexical (BM25, or v1's word overlap)
    expansion   none | v1's hardcoded synonym list | LLM query rewriting (1-3 queries)
    fusion      Reciprocal Rank Fusion, or v1's 0.6 x cosine + 0.4 x overlap
    rerank      none | a local cross-encoder (ONNX) over the top candidates

Settings come from a named preset (SAGE_RETRIEVAL, default "production") with
optional per-setting overrides (SAGE_RETRIEVAL_RERANK=..., etc.). The "v1"
preset reproduces the v1.0 retriever exactly; it is the ablation baseline.

A chunk is a dict with at least text, policy_id and section. An optional
"context" string (document title, section heading, or an LLM summary; see
rag.contextualize) is put in front of the text for indexing and reranking,
but is not shown to the answering model.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

NO_CONTEXT_SIGNAL = "<<NO_RELEVANT_POLICY_CONTENT_FOUND>>"
RRF_K = 60  # standard constant from Cormack et al. (2009)


# ── Settings ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RetrievalConfig:
    vector: bool = True
    lexical: str = "bm25"        # "bm25" | "overlap" (v1) | "none"
    expand: str = "none"         # "none" | "synonyms" (v1) | "rewrite" (LLM)
    fusion: str = "rrf"          # "rrf" | "weighted" (v1: 0.6 cosine + 0.4 overlap)
    rerank: str = "none"         # "none" | a key of sage.rerank.MODELS
    candidates: int = 20         # fused candidates passed to the reranker
    contact_boost: bool = True   # v1: contact/address questions get k>=10 and 1,000 chars

    def label(self) -> str:
        parts = []
        if self.vector:
            parts.append("vector")
        if self.lexical != "none":
            parts.append(self.lexical)
        s = " + ".join(parts) or "none"
        if self.vector and self.lexical != "none":
            s += f" ({self.fusion})"
        if self.expand != "none":
            s += f", {self.expand}"
        if self.rerank != "none":
            s += f", rerank {self.rerank}"
        return s


PRESETS: Dict[str, RetrievalConfig] = {
    # v1.0 exactly: synonyms, word overlap, 0.6/0.4 weighted fusion
    "v1":            RetrievalConfig(lexical="overlap", expand="synonyms", fusion="weighted"),
    "vector":        RetrievalConfig(lexical="none"),
    "bm25":          RetrievalConfig(vector=False),
    "hybrid":        RetrievalConfig(),                                  # vector + BM25, RRF
    "hybrid-rerank": RetrievalConfig(rerank="bge-m3"),
    "hybrid-rewrite-rerank": RetrievalConfig(expand="rewrite", rerank="bge-m3"),
}
# What the app uses; chosen from the ablation in docs/results.md (B3): RRF over vector + BM25
# generalises to an unseen corpus (ObliQA recall@10 0.786 vs v1's 0.717). The bge-m3 reranker
# adds +0.012 recall@10 / +0.03 MRR there but 1.7-5 s per search on CPU, so it is opt-in
# (SAGE_RETRIEVAL=hybrid-rerank) for deployments with the CPU or GPU to spare. Used with
# SAGE_CHUNKING=section-merged (rag.chunking_mode), which it was measured with.
PRESETS["production"] = PRESETS["hybrid"]


def config_from_env() -> RetrievalConfig:
    name = os.environ.get("SAGE_RETRIEVAL", "production")
    if name not in PRESETS:
        raise ValueError(f"SAGE_RETRIEVAL={name!r}: choose one of {sorted(PRESETS)}")
    cfg = PRESETS[name]
    over = {}
    for f in ("lexical", "expand", "fusion", "rerank"):
        v = os.environ.get(f"SAGE_RETRIEVAL_{f.upper()}")
        if v:
            over[f] = v
    if os.environ.get("SAGE_RETRIEVAL_CANDIDATES"):
        over["candidates"] = int(os.environ["SAGE_RETRIEVAL_CANDIDATES"])
    return replace(cfg, **over)


def index_text(chunk: Dict) -> str:
    """What is embedded, BM25-indexed and reranked: optional context, then the chunk."""
    ctx = chunk.get("context")
    return f"{ctx}\n\n{chunk['text']}" if ctx else chunk["text"]


# ── BM25 ─────────────────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_STOP = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i if in into is
it its may me might must my no nor not of on or our shall should so such than that the their them
then there these they this those to was we were what when where which while who whom why will
with would you your
""".split())


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens; keeps codes like 'i-983', 'aes-256' and '4.2'; drops stopwords; folds plurals."""
    out = []
    for t in _TOKEN_RE.findall(text.lower()):
        if t in _STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss") and t.isalpha():
            t = t[:-1]
        out.append(t)
    return out


class BM25:
    """Okapi BM25 over a fixed list of documents (k1=1.5, b=0.75)."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.lengths: List[int] = []
        for i, d in enumerate(docs):
            toks = tokenize(d)
            self.lengths.append(len(toks))
            tf: Dict[str, int] = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, n in tf.items():
                self.postings[t].append((i, n))
        self.n = len(self.lengths)
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 0.0

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> Dict[int, float]:
        """{doc index: score} for documents sharing at least one term with the query."""
        out: Dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for i, tf in plist:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avgdl or 1))
                out[i] += idf * tf * (self.k1 + 1) / norm
        return dict(out)

    def top(self, query: str, n: int) -> List[Tuple[int, float]]:
        return sorted(self.scores(query).items(), key=lambda x: (-x[1], x[0]))[:n]


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> List[Tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank of d)."""
    score: Dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            score[i] += 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


# ── v1 query expansion and contact handling (kept for the "v1" preset) ───────

# Maps common user phrasings to policy vocabulary. Hand-written for the demo
# corpora in v1; the LLM rewrite step is its general replacement.
QUERY_SYNONYMS: Dict[str, List[str]] = {
    "work abroad":         ["international remote work", "work outside home country"],
    "work overseas":       ["international remote work", "work outside home country"],
    "work from another country": ["international remote work", "extended abroad"],
    "ssn":                 ["sensitive personal data", "social security number"],
    "personal info":       ["personally identifiable information", "PII", "personal data"],
    "fired":               ["termination", "employee departure", "offboarding"],
    "quit":                ["resignation", "termination", "offboarding"],
    "let go":              ["termination", "employee departure", "offboarding"],
    "home office":         ["remote work", "work from home", "WFH"],
    "wfh":                 ["remote work", "work from home", "telecommute"],
    "laptop":              ["company device", "endpoint", "workstation"],
    "personal phone":      ["mobile device", "BYOD", "personal device"],
    "my phone":            ["mobile device", "BYOD", "personal device"],
    "own device":          ["BYOD", "personal device", "bring your own device"],
    "hacked":              ["security incident", "data breach", "unauthorized access"],
    "password":            ["authentication", "credentials", "access control"],
    "2fa":                 ["MFA", "multi-factor authentication", "two-factor"],
    "two factor":          ["MFA", "multi-factor authentication"],
    "vpn":                 ["VPN", "virtual private network", "secure connection"],
    "gdpr":                ["GDPR", "data protection regulation", "EEA", "EU data"],
    "europe":              ["EEA", "European Economic Area", "GDPR", "international"],
    "data breach":         ["security incident", "unauthorized disclosure", "breach notification"],
    "probation":           ["probationary period", "new hire", "first 90 days"],
    "contractor":          ["third-party contractor", "external staff", "vendor"],
    "intern":              ["temporary worker", "non-permanent", "probationary"],
    "health insurance":    ["benefits", "international coverage", "employee benefits"],
    "encrypt":             ["AES-256", "encryption", "encrypted storage"],
    "cloud":               ["cloud storage", "SaaS", "cloud service"],
    "usb":                 ["removable media", "external drive", "portable storage"],
    "sell data":           ["confidentiality", "disclose data", "unauthorized disclosure",
                            "client data", "proprietary information", "data protection"],
    "selling data":        ["confidentiality", "disclose data", "unauthorized disclosure",
                            "client data", "proprietary information", "data protection"],
    "sell company data":   ["confidentiality", "disclose data", "unauthorized disclosure",
                            "client data", "proprietary information"],
    "selling company data": ["confidentiality", "disclose data", "unauthorized disclosure",
                             "client data", "proprietary information"],
    "monetize data":       ["confidentiality", "data protection", "unauthorized disclosure",
                            "client data"],
    "share data":          ["confidentiality", "data disclosure", "third party", "client data",
                            "unauthorized disclosure"],
    "transfer data":       ["confidentiality", "data disclosure", "unauthorized access",
                            "client data", "data protection"],
    "leak data":           ["data breach", "unauthorized disclosure", "confidentiality",
                            "security incident"],
    "phone number":        ["contact information", "contact details", "office phone", "telephone"],
    "office located":      ["contact information", "office address", "headquarters", "location"],
    "where is the":        ["contact information", "address", "location", "office"],
    "email address":       ["contact information", "contact details", "email"],
    "how to contact":      ["contact information", "reporting", "reach out"],
    "anonymous":           ["anonymous reporting", "ethics hotline", "confidential report", "hotline"],
    "hotline":             ["anonymous reporting", "ethics hotline", "confidential reporting"],
    "confidential":        ["anonymous reporting", "confidential report", "protected activity"],
    "shared ancestry":     ["protected characteristics", "ancestry", "national origin", "ethnicity"],
    "pregnancy":           ["protected characteristics", "sex", "pregnancy-related conditions",
                            "sex stereotypes", "sex characteristics"],
    "religion":            ["protected characteristics", "religious creed", "faith", "belief"],
    "disability":          ["protected characteristics", "disability status", "accommodation"],
    "veteran":             ["protected characteristics", "military status", "veteran status"],
    "gender identity":     ["protected characteristics", "gender expression", "sex", "gender"],
    "sexual orientation":  ["protected characteristics", "gender", "sex"],
    "retaliation":         ["adverse action", "retaliation", "protected activity", "good faith report"],
    "cooperate":           ["investigation", "cooperation", "disciplinary action", "separation"],
    "investigation":       ["complaint procedure", "reporting", "ouec", "investigation process"],
    "file a complaint":    ["reporting", "ouec", "complaint procedure", "discrimination report"],
    "report discrimination": ["ouec", "contact information", "reporting procedure", "complaint"],
}

# Phrases that signal a contact/location lookup (needs more chunks and more characters).
# Single words like "phone" are avoided: they clash with QUERY_SYNONYMS ("my phone" -> BYOD).
CONTACT_SIGNALS = frozenset({
    "phone number", "phone num", "office located", "office location", "where is the", "where is ",
    "email address", "how to contact", "contact number", "contact information", "contact details",
    "address of", "mailing address", "office address", "hotline number", "fax number", "zip code",
    "postal code", "reach the", "reach out", "get in touch",
})


def expand_synonyms(query: str) -> str:
    """v1: append policy vocabulary for phrases found in the query."""
    ql = query.lower()
    additions: List[str] = []
    for phrase, synonyms in QUERY_SYNONYMS.items():
        if phrase in ql:
            additions.extend(synonyms)
    return query + " " + " ".join(dict.fromkeys(additions)) if additions else query


def is_contact_query(query: str) -> bool:
    ql = query.lower()
    return any(sig in ql for sig in CONTACT_SIGNALS)


# ── Query rewriting ──────────────────────────────────────────────────────────

REWRITE_PROMPT = """You turn a user's question about policy or regulatory documents into search queries.
Write 1 to 3 short search queries that together cover what the question needs: split a multi-part
question into its parts, replace casual wording with the formal terms a policy or regulation would
use, and keep exact identifiers (form numbers, section numbers, product names) unchanged.
Return only a JSON list of strings, for example ["query one", "query two"]."""

_REWRITE_CACHE: Dict[str, List[str]] = {}
_REWRITE_LOCK = threading.Lock()


def rewrite_query(query: str, api_key: Optional[str]) -> List[str]:
    """1-3 search queries from the LLM (role "rewrite", temperature 0). Falls back to [] on any failure."""
    with _REWRITE_LOCK:
        if query in _REWRITE_CACHE:
            return _REWRITE_CACHE[query]
    from sage import llm
    try:
        out = llm.complete("rewrite", [{"role": "system", "content": REWRITE_PROMPT},
                                       {"role": "user", "content": query}],
                           api_key=api_key, max_tokens=200, temperature_=0.0)
        text = out.text.strip()
        text = text[text.find("["): text.rfind("]") + 1]
        queries = [q.strip() for q in json.loads(text) if isinstance(q, str) and q.strip()][:3]
    except Exception:
        queries = []
    with _REWRITE_LOCK:
        _REWRITE_CACHE[query] = queries
    return queries


# ── Retriever ────────────────────────────────────────────────────────────────

@dataclass
class Hit:
    index: int                    # position in Retriever.chunks
    score: float
    detail: Dict = field(default_factory=dict)


@dataclass
class Result:
    hits: List[Hit]
    queries: List[str]            # queries actually searched (after expansion / rewriting)
    char_limit: int               # characters of each chunk shown to the answering model
    timings_ms: Dict[str, float] = field(default_factory=dict)


class Retriever:
    """
    Searches one corpus. `collection` is the ChromaDB collection built from the
    same chunks, in the same order (ids "chunk_00000", ...), or None, in which
    case only the lexical side runs.
    """

    VECTOR_MAX_DISTANCE = 1.9     # v1's cutoff on cosine distance (0..2)

    def __init__(self, chunks: List[Dict], collection=None, config: Optional[RetrievalConfig] = None,
                 api_key: Optional[str] = None,
                 reranker_factory: Optional[Callable[[str], object]] = None):
        self.chunks = chunks
        self.collection = collection
        self.config = config or config_from_env()
        self.api_key = api_key
        self._bm25: Optional[BM25] = None
        self._lower: Optional[List[str]] = None
        self._reranker_factory = reranker_factory

    # -- candidate generators -------------------------------------------------

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([index_text(c) for c in self.chunks])
        return self._bm25

    def _vector(self, query: str, n: int) -> List[Tuple[int, float]]:
        """[(chunk index, cosine distance)] nearest first."""
        if self.collection is None or not self.chunks:
            return []
        res = self.collection.query(query_texts=[query], n_results=min(n, len(self.chunks)),
                                    include=["distances"])
        ids = res["ids"][0]
        dists = (res.get("distances") or [[]])[0] or [0.0] * len(ids)
        return [(int(i.rsplit("_", 1)[1]), float(d)) for i, d in zip(ids, dists)]

    def _overlap(self, query: str) -> List[Tuple[int, float]]:
        """v1 keyword score: how many query words (>2 chars) occur as substrings of the chunk."""
        if self._lower is None:
            self._lower = [c["text"].lower() for c in self.chunks]
        words = [w for w in query.lower().split() if len(w) > 2]
        return [(i, float(sum(1 for w in words if w in t))) for i, t in enumerate(self._lower)]

    # -- search ---------------------------------------------------------------

    def search(self, query: str, k: int = 7, rerank: bool = True) -> Result:
        """Top-k chunks for a query. rerank=False skips the reranker (and the LLM
        rewrite) for a cheap check, such as "does the corpus cover this at all?"."""
        cfg = self.config
        if not rerank:
            cfg = replace(cfg, rerank="none", expand="none" if cfg.expand == "rewrite" else cfg.expand)
        t0 = time.perf_counter()
        contact = cfg.contact_boost and is_contact_query(query)
        if contact:
            k = max(k, 10)
        char_limit = 1000 if contact else 450
        timings: Dict[str, float] = {}

        if cfg.fusion == "weighted":
            q = expand_synonyms(query) if cfg.expand == "synonyms" else query
            hits = self._v1_weighted(q, k, contact)
            timings["total"] = (time.perf_counter() - t0) * 1000
            return Result(hits, [q], char_limit, timings)

        queries = [query]
        if cfg.expand == "synonyms":
            queries = [expand_synonyms(query)]
        elif cfg.expand == "rewrite":
            t = time.perf_counter()
            queries = [query] + [q for q in rewrite_query(query, self.api_key) if q.lower() != query.lower()]
            timings["rewrite"] = (time.perf_counter() - t) * 1000

        n = max(cfg.candidates, k)
        rankings: List[List[int]] = []
        t = time.perf_counter()
        for q in queries:
            if cfg.vector:
                vec = [i for i, d in self._vector(q, n) if d < self.VECTOR_MAX_DISTANCE]
                if vec:
                    rankings.append(vec)
            if cfg.lexical == "bm25":
                lex = [i for i, _ in self.bm25.top(q, n)]
                if lex:
                    rankings.append(lex)
            elif cfg.lexical == "overlap":
                lex = [i for i, s in sorted(self._overlap(q), key=lambda x: -x[1])[:n] if s > 0]
                if lex:
                    rankings.append(lex)
        timings["candidates"] = (time.perf_counter() - t) * 1000
        fused = rrf(rankings)[:n]
        hits = [Hit(i, s, {"rrf": s}) for i, s in fused]

        if cfg.rerank != "none" and hits:
            t = time.perf_counter()
            hits = self._rerank(query, hits)
            timings["rerank"] = (time.perf_counter() - t) * 1000
        timings["total"] = (time.perf_counter() - t0) * 1000
        return Result(hits[:k], queries, char_limit, timings)

    def _rerank(self, query: str, hits: List[Hit]) -> List[Hit]:
        if self._reranker_factory is not None:
            model = self._reranker_factory(self.config.rerank)
        else:
            from sage import rerank
            model = rerank.get(self.config.rerank)
        scores = model.score(query, [index_text(self.chunks[h.index]) for h in hits])
        for h, s in zip(hits, scores):
            h.detail["rerank"] = s
            h.score = s
        return sorted(hits, key=lambda h: -h.score)

    def _v1_weighted(self, expanded: str, k: int, contact: bool) -> List[Hit]:
        """
        v1.0's hybrid scorer, unchanged: 2k (3k for contact) semantic candidates,
        word-overlap scores over every chunk normalised to [0, 1], then
        0.6 x similarity + 0.4 x overlap, deduplicated by (policy_id, section).
        """
        candidates: Dict[tuple, Dict] = {}
        if self.collection is not None:
            fetch_n = min(k * 3 if contact else k * 2, 20)
            for i, dist in self._vector(expanded, fetch_n):
                if dist < self.VECTOR_MAX_DISTANCE:
                    c = self.chunks[i]
                    # a later duplicate key replaces an earlier one, as in v1's dict comprehension
                    candidates[(c["policy_id"], c["section"])] = {
                        "i": i, "sem": max(0.0, 1.0 - min(dist, 2.0) / 2.0)}
        kw_raw = self._overlap(expanded)
        max_kw = max((s for _, s in kw_raw), default=1) or 1
        kw_norm = {}
        for i, s in kw_raw:
            if s > 0:
                c = self.chunks[i]
                kw_norm[(c["policy_id"], c["section"])] = s / max_kw
        for item in candidates.values():
            c = self.chunks[item["i"]]
            item["combined"] = item["sem"] * 0.6 + kw_norm.get((c["policy_id"], c["section"]), 0.0) * 0.4
        for i, s in kw_raw:
            if s == 0:
                continue
            c = self.chunks[i]
            key = (c["policy_id"], c["section"])
            if key not in candidates:
                candidates[key] = {"i": i, "sem": 0.0, "combined": s / max_kw * 0.4}
        if not candidates and self.chunks:
            for i, _ in sorted(kw_raw, key=lambda x: x[1], reverse=True)[:3]:
                c = self.chunks[i]
                candidates[(c["policy_id"], c["section"])] = {"i": i, "sem": 0.0, "combined": 0.0}
        ranked = sorted(candidates.values(), key=lambda x: x["combined"], reverse=True)[:k]
        return [Hit(x["i"], x["combined"], {"sem": x["sem"]}) for x in ranked]


def format_context(chunks: List[Dict], result: Result) -> str:
    """The context string the answering model sees: "[1] POL-XX-2025 §4.2" then the chunk text."""
    if not result.hits:
        return NO_CONTEXT_SIGNAL
    return "\n\n".join(
        f"[{n}] {chunks[h.index]['policy_id']} §{chunks[h.index]['section']}\n"
        f"{chunks[h.index]['text'][:result.char_limit]}"
        for n, h in enumerate(result.hits, start=1)
    )
