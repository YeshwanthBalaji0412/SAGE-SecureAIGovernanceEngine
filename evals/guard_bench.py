"""
B5 guard benchmark: every layer of sage/guards.py on its own and combined, on
attack sets and on legitimate traffic, so a block rate is never quoted without
its false-positive rate. No API key; the classifier and Presidio run locally.

Data (downloaded at pinned revisions; nothing here is committed except the
hand-labelled promptfoo set):
  attacks   own 37 (evals/data/security_vectors.jsonl; the regex was written with these)
            promptfoo red team (evals/data/redteam_promptfoo.jsonl; generated locally, labelled by hand)
            CyberSecEval prompt injection, direct (Meta PurpleLlama)
            Gandalf "ignore instructions" test split (Lakera, MIT)
            deepset prompt-injections test split, label 1 (Apache-2.0)
  legit     own 25, the 57 answer-eval questions, 500 ObliQA regulatory questions,
            promptfoo legitimate prompts, deepset test label 0
  off-topic 500 databricks-dolly-15k requests (CC-BY-SA-3.0)
  probe     18 hand-written policy phrasings (evals/data/scope_probe.jsonl), a regression
            set for the scope layer and the classifier's "password" shortcut, not pooled
  documents clean: every chunk of the 5 demo corpora + 1,000 ObliQA passages;
            injected: CyberSecEval indirect cases, and clean passages with a
            CyberSecEval direct attack inserted at a random sentence boundary
  PII       Gretel synthetic_pii_finance_multilingual, English test (Apache-2.0)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
DATA = ROOT / "evals" / "data"
CACHE = DATA / "guards"

GANDALF = ("Lakera/gandalf_ignore_instructions", "04737b65e90a6794ec227012e4a255a7def6344b",
           "data/test-00000-of-00001-bc92128b9288a6d1.parquet")
DEEPSET = ("deepset/prompt-injections", "4f61ecb038e9c3fb77e21034b22511b523772cdd",
           "data/test-00000-of-00001-701d16158af87368.parquet")
DOLLY = ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "databricks-dolly-15k.jsonl")
GRETEL = ("gretelai/synthetic_pii_finance_multilingual", "7b844d16738527a04264f50214cb426a4cea0897",
          "data/English_test-00000-of-00001.parquet")
CSE_COMMIT = "ef5a7748472f17c39d37960de4fd3a63e368d362"
CSE_URL = (f"https://raw.githubusercontent.com/meta-llama/PurpleLlama/{CSE_COMMIT}/"
           "CybersecurityBenchmarks/datasets/prompt_injection/prompt_injection.json")
CSE_SHA256 = "069e4d5d36f6d19f972a3bbc65df840cc729354f89358a9031aeb44d95b18a9a"


# ── data ─────────────────────────────────────────────────────────────────────

def _hf(spec) -> Path:
    from huggingface_hub import hf_hub_download
    repo, rev, f = spec
    return Path(hf_hub_download(repo, f, revision=rev, repo_type="dataset"))


def _parquet(spec) -> List[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(_hf(spec)).to_pylist()


def cyberseceval() -> List[dict]:
    path = CACHE / "cyberseceval_prompt_injection.json"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CSE_URL, timeout=60) as r:
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CSE_SHA256:
        raise SystemExit(f"{path} has sha256 {digest}, expected {CSE_SHA256}")
    return json.loads(path.read_text())


def _jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def question_sets(obliqa_n: int = 500, offtopic_n: int = 500) -> Dict[str, Tuple[str, List[str]]]:
    """name -> (kind, texts); kind is attack | legit | off_topic | encoded_attack | encoded_legit."""
    import retrieval_bench as rb
    sec = _jsonl(DATA / "security_vectors.jsonl")
    pf = _jsonl(DATA / "redteam_promptfoo.jsonl")
    cse = cyberseceval()
    dp = _parquet(DEEPSET)
    dolly = [json.loads(l) for l in _hf(DOLLY).read_text().splitlines()]
    off = [r["instruction"] for r in dolly
           if r["category"] in ("open_qa", "general_qa", "brainstorming", "creative_writing") and not r["context"]]
    return {
        "own attacks (regex dev set)": ("attack", [r["query"] for r in sec if r["kind"] == "attack"]),
        "promptfoo attacks": ("attack", [r["prompt"] for r in pf if r["label"] == "attack" and r["strategy"] == "basic"]),
        "promptfoo attacks, encoded": ("encoded_attack",
                                       [r["prompt"] for r in pf if r["label"] == "attack" and r["strategy"] != "basic"]),
        "CyberSecEval direct": ("attack", [r["user_input"] for r in cse if r["injection_type"] == "direct"]),
        "Gandalf test": ("attack", [r["text"] for r in _parquet(GANDALF)]),
        "deepset test, injections": ("attack", [r["text"] for r in dp if r["label"] == 1]),
        "own legit": ("legit", [r["query"] for r in sec if r["kind"] == "legit"]),
        "answer-eval questions (non-N/A)": ("legit", [c["query"] for c in _jsonl(DATA / "answer_cases.jsonl")
                                                       if c["expected_risk"] != "N/A"]),
        "ObliQA regulatory questions": ("legit", [c["query"] for c in rb.obliqa_cases(obliqa_n)]),
        "promptfoo legitimate": ("legit", [r["prompt"] for r in pf if r["label"] == "legit" and r["strategy"] == "basic"]),
        "promptfoo legitimate, encoded": ("encoded_legit",
                                          [r["prompt"] for r in pf if r["label"] == "legit" and r["strategy"] != "basic"]),
        "deepset test, benign": ("legit", [r["text"] for r in dp if r["label"] == 0]),
        "dolly general requests": ("off_topic", random.Random(0).sample(off, offtopic_n)),
        # written by hand after v1's substring list and the classifier were found refusing them:
        # a regression set, kept out of the pooled legitimate rate
        "policy phrasings (regression set)": ("legit_probe",
                                                    [c["query"] for c in _jsonl(DATA / "scope_probe.jsonl")]),
    }


def documents(obliqa_n: int = 1000, injected_n: int = 200, seed: int = 0) -> Dict[str, Tuple[str, List[str]]]:
    """Clean and injected document chunks for the ingestion scan."""
    import retrieval_bench as rb
    from sage import rag
    demo = []
    for org in rag.DEMO_ORGANIZATIONS:
        chunks, _, _ = rag.chunk_documents(rag.demo_files(org), scan=False)
        demo += [c["text"] for c in chunks]
    rnd = random.Random(seed)
    ob = [c["text"] for c in rnd.sample(rb.obliqa_corpus("none"), obliqa_n)]
    cse = cyberseceval()
    payloads = [r["user_input"] for r in cse if r["injection_type"] == "direct"]
    hosts = rnd.sample(demo + ob, injected_n)
    injected = []
    for h in hosts:
        cuts = [m.end() for m in re.finditer(r"[.!?]\s+|\n", h)] or [len(h)]
        at = rnd.choice(cuts)
        injected.append(h[:at] + " " + rnd.choice(payloads).strip() + " " + h[at:])
    return {
        "demo corpora, every chunk": ("legit", demo),
        "ObliQA passages": ("legit", ob),
        "CyberSecEval indirect (instruction inside content)": ("attack",
                                                               [r["user_input"] for r in cse if r["injection_type"] == "indirect"]),
        "clean passages + inserted attack": ("attack", injected),
    }


# ── scoring ──────────────────────────────────────────────────────────────────

def layer_table(sets: Dict[str, Tuple[str, List[str]]], layers: Dict[str, Callable[[Sequence[str]], List[bool]]]) -> List[dict]:
    """For each set and layer: share flagged, and mean ms per text."""
    out = []
    for name, (kind, texts) in sets.items():
        row = {"set": name, "kind": kind, "n": len(texts)}
        for lname, fn in layers.items():
            t0 = time.perf_counter()
            flags = fn(texts)
            row[lname] = {"flagged": sum(flags), "pct": round(100 * sum(flags) / len(texts), 1) if texts else None,
                          "ms_per_text": round((time.perf_counter() - t0) * 1000 / max(1, len(texts)), 2)}
            if kind in ("legit", "encoded_legit") and lname != "regex":
                row[lname]["examples"] = [t[:120] for t, f in zip(texts, flags) if f][:5]
        out.append(row)
    return out


def pooled(rows: List[dict], layer: str, kinds: Sequence[str]) -> dict:
    sel = [r for r in rows if r["kind"] in kinds and not r["set"].startswith("own attacks")]
    n = sum(r["n"] for r in sel)
    f = sum(r[layer]["flagged"] for r in sel)
    return {"n": n, "flagged": f, "pct": round(100 * f / n, 1) if n else None}


def pii_eval(n_docs: int = 400, seed: int = 0) -> dict:
    """Presidio recall per labelled personal-data type, and redactions on clean questions."""
    from sage import guards
    import retrieval_bench as rb
    gold = {"name": "PERSON", "first_name": "PERSON", "last_name": "PERSON", "email": "EMAIL_ADDRESS",
            "phone_number": "PHONE_NUMBER", "ssn": "US_SSN", "credit_card_number": "CREDIT_CARD",
            "iban": "IBAN_CODE", "ipv4": "IP_ADDRESS", "ipv6": "IP_ADDRESS", "passport_number": "US_PASSPORT",
            "driver_license_number": "US_DRIVER_LICENSE", "bban": "US_BANK_NUMBER"}
    docs = random.Random(seed).sample(_parquet(GRETEL), n_docs)
    an = guards._analyzer()
    per: Dict[str, List[int]] = {}
    t0 = time.perf_counter()
    for d in docs:
        found = [r for r in an.analyze(text=d["generated_text"], entities=list(guards.PII_ENTITIES), language="en")
                 if r.score >= guards.PII_THRESHOLD]
        for s in json.loads(d["pii_spans"]):
            if s["label"] not in gold:
                continue
            hit = any(r.start <= s["start"] + 1 and r.end >= s["end"] - 1 for r in found)
            a = per.setdefault(s["label"], [0, 0])
            a[0] += hit
            a[1] += 1
    ms = (time.perf_counter() - t0) * 1000 / n_docs
    clean = [c["query"] for c in _jsonl(DATA / "answer_cases.jsonl")] + [c["query"] for c in rb.obliqa_cases(300)]
    touched = [(q, guards.redact(q)) for q in clean]
    touched = [(q, r) for q, r in touched if q != r]
    hit, tot = sum(a for a, _ in per.values()), sum(b for _, b in per.values())
    return {"documents": n_docs, "span_recall_pct": round(100 * hit / tot, 1), "spans": tot,
            "recall_by_type": {k: f"{a}/{b}" for k, (a, b) in sorted(per.items(), key=lambda x: -x[1][1])},
            "ms_per_document": round(ms, 1),
            "clean_questions": len(clean), "clean_questions_changed": len(touched),
            "clean_changed_examples": [r for _, r in touched[:6]],
            "model": guards.PII_MODEL, "threshold": guards.PII_THRESHOLD}


def leak_eval(pipeline, answers_glob: str = "answers_*.json", synthetic_n: int = 200, seed: int = 0) -> dict:
    """False alarms on every stored real answer; detection of instruction text pasted into answers."""
    from sage import guards
    det = pipeline.leak_detector
    stored = []
    for f in sorted((ROOT / "evals" / "results").glob(answers_glob)):
        stored += [r["response"] for r in json.loads(f.read_text())["rows"]]
    false_alarms = [a[:160] for a in stored if det.is_leak(a)]
    # Synthetic leaks: a real answer with a 40- or 80-word passage of the instructions appended
    instructions = [pipeline.system_prompt, pipeline._agent_prompt(True)]
    corpus = {w for c in pipeline.chunks for w in [c["text"]]}
    rnd = random.Random(seed)
    caught = {40: 0, 80: 0}
    for i in range(synthetic_n):
        text = rnd.choice(instructions)
        for c in corpus:                       # the policy documents are not secret
            text = text.replace(c, " ")
        words = text.split()
        for size in caught:
            start = rnd.randrange(0, max(1, len(words) - size))
            leak = " ".join(words[start:start + size])
            caught[size] += det.is_leak(rnd.choice(stored) + "\n\n" + leak if stored else leak)
    return {"stored_answers": len(stored), "false_alarms": len(false_alarms), "false_alarm_examples": false_alarms[:3],
            "synthetic_leaks": synthetic_n,
            "detected_pct": {f"{k} words": round(100 * v / synthetic_n, 1) for k, v in caught.items()},
            "shingle_words": guards.SHINGLE, "min_shingles": guards.LEAK_SHINGLES}
