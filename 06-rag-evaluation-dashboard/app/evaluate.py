"""RAG evaluation harness: golden set -> metrics -> stored runs -> dashboard.

Dependency-free. A small TF-IDF retriever (stand-in for embeddings) is scored
against a golden set with retrieval metrics (hit rate@k, recall@k, MRR) and
answer metrics (faithfulness = answer sentences supported by retrieved
context; relevance = expected terms present in the answer). Runs are stored
in SQLite so configs can be compared, regressions flagged, a release gate
applied, and a static HTML dashboard generated. In production the same
harness wraps your real retriever/LLM and an LLM judge can replace the
token-overlap faithfulness scorer.
"""
from __future__ import annotations

import html
import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your".split())
TOKEN = re.compile(r"[a-z0-9][a-z0-9.%$-]*")
METRICS = ("hit_rate", "recall_at_k", "mrr", "faithfulness", "relevance")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


@dataclass
class Config:
    chunk_size: int = 600
    k: int = 4
    min_score: float = 0.08


def chunk_text(text: str, size: int, overlap: int = 100) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class Retriever:
    def __init__(self, docs: dict[str, str], config: Config):
        self.config = config
        self.chunks: list[tuple[str, str]] = []  # (doc_id, text)
        for doc_id, text in sorted(docs.items()):
            for piece in chunk_text(text, config.chunk_size):
                self.chunks.append((doc_id, piece))
        n = len(self.chunks) or 1
        df, counts = Counter(), []
        for _, text in self.chunks:
            cnt = Counter(tokens(text)); counts.append(cnt); df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        self.vectors = []
        for cnt in counts:
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})

    def retrieve(self, question: str) -> list[tuple[str, str, float]]:
        q = Counter(tokens(question))
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = [(doc, text, sum(qvec.get(t, 0.0) * w for t, w in vec.items()))
                  for (doc, text), vec in zip(self.chunks, self.vectors)]
        scored.sort(key=lambda x: x[2], reverse=True)
        return [(d, t, round(s, 4)) for d, t, s in scored[:self.config.k] if s > 0]

    def answer(self, question: str) -> dict:
        hits = self.retrieve(question)
        if not hits or hits[0][2] < self.config.min_score:
            return {"answer": "I don't know.", "retrieved_docs": [], "context": "",
                    "refused": True}
        qterms = set(tokens(question))
        picked = []
        for _, text, score in hits[:3]:
            if score < 0.5 * hits[0][2]:
                continue
            ranked = sorted(re.split(r"(?<=[.!?])\s+", text),
                            key=lambda s: len(qterms & set(tokens(s))), reverse=True)
            for s in ranked[:2]:
                if len(qterms & set(tokens(s))) >= 2 and s not in picked:
                    picked.append(s.strip())
            if len(picked) >= 3:
                break
        return {"answer": " ".join(picked), "refused": not picked,
                "retrieved_docs": [d for d, _, _ in hits],
                "context": " ".join(t for _, t, _ in hits)}


# --- metrics -----------------------------------------------------------------
def faithfulness(answer: str, context: str) -> float:
    """Fraction of answer sentences whose content tokens are >=60% present
    in the retrieved context. An empty/refused answer makes no claims -> 1."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if tokens(s)]
    if not sentences or answer.strip() == "I don't know.":
        return 1.0
    ctx = set(tokens(context))
    supported = sum(1 for s in sentences
                    if len(set(tokens(s)) & ctx) >= 0.6 * len(set(tokens(s))))
    return supported / len(sentences)


def relevance(answer: str, expected_terms: list[str]) -> float:
    if not expected_terms:
        return 1.0
    low = answer.lower()
    return sum(1 for t in expected_terms if t.lower() in low) / len(expected_terms)


def score_question(retrieved_docs: list[str], relevant: list[str]) -> dict:
    seen, ranked = set(), []
    for d in retrieved_docs:
        if d not in seen:
            seen.add(d); ranked.append(d)
    rel = set(relevant)
    first = next((i + 1 for i, d in enumerate(ranked) if d in rel), None)
    return {"hit": 1.0 if first else 0.0,
            "recall": len(rel & seen) / len(rel) if rel else 1.0,
            "rr": 1.0 / first if first else 0.0}


def run_evaluation(name: str, docs: dict[str, str], golden: list[dict],
                   config: Config) -> dict:
    retriever = Retriever(docs, config)
    per_q, totals = [], Counter()
    for item in golden:
        r = retriever.answer(item["question"])
        s = score_question(r["retrieved_docs"], item["relevant_docs"])
        row = {"id": item["id"], "question": item["question"],
               "retrieved_docs": r["retrieved_docs"], "answer": r["answer"],
               "hit": s["hit"], "recall": s["recall"], "rr": s["rr"],
               "faithfulness": faithfulness(r["answer"], r["context"]),
               "relevance": relevance(r["answer"], item["expected_terms"])}
        per_q.append(row)
        totals.update(hit_rate=s["hit"], recall_at_k=s["recall"], mrr=s["rr"],
                      faithfulness=row["faithfulness"], relevance=row["relevance"])
    n = len(golden) or 1
    return {"name": name, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": asdict(config), "n_questions": len(golden),
            "metrics": {m: round(totals[m] / n, 4) for m in METRICS},
            "per_question": per_q}


# --- run storage (SQLite) ----------------------------------------------------
def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE IF NOT EXISTS runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, created_at TEXT,
        config_json TEXT, metrics_json TEXT, details_json TEXT)""")
    return conn


def save_run(db_path: Path, run: dict) -> int:
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO runs(name, created_at, config_json, metrics_json, details_json)"
            " VALUES (?,?,?,?,?)",
            (run["name"], run["created_at"], json.dumps(run["config"]),
             json.dumps(run["metrics"]), json.dumps(run["per_question"])))
        return cur.lastrowid


def list_runs(db_path: Path) -> list[dict]:
    if not Path(db_path).exists():
        return []
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT id, name, created_at, config_json, metrics_json"
                            " FROM runs ORDER BY id").fetchall()
    return [{"id": r[0], "name": r[1], "created_at": r[2],
             "config": json.loads(r[3]), "metrics": json.loads(r[4])} for r in rows]


def load_run(db_path: Path, ref: str) -> dict:
    """ref is a run id or name (latest match wins)."""
    runs = list_runs(db_path)
    match = [r for r in runs if str(r["id"]) == ref or r["name"] == ref]
    if not match:
        raise KeyError(f"no run matching {ref!r}; have {[r['name'] for r in runs]}")
    return match[-1]


# --- comparison, gate, dashboard ---------------------------------------------
def compare_runs(a: dict, b: dict, tolerance: float = 0.02) -> dict:
    """Deltas of b vs a; a metric dropping more than tolerance is a regression."""
    deltas = {m: round(b["metrics"][m] - a["metrics"][m], 4) for m in METRICS}
    return {"from": a["name"], "to": b["name"], "deltas": deltas,
            "regressions": [m for m, d in deltas.items() if d < -tolerance]}


def release_gate(run: dict, thresholds: dict[str, float]) -> dict:
    checks = [{"metric": m, "value": run["metrics"].get(m, 0.0), "threshold": t,
               "passed": run["metrics"].get(m, 0.0) >= t}
              for m, t in thresholds.items()]
    return {"run": run["name"], "passed": all(c["passed"] for c in checks),
            "checks": checks}


def dashboard_html(runs: list[dict], thresholds: dict[str, float] | None = None) -> str:
    thresholds = thresholds or {}
    rows = ""
    for run in runs:
        gate = release_gate(run, thresholds) if thresholds else None
        badge = ("<span class='pass'>GATE PASS</span>" if gate and gate["passed"]
                 else "<span class='fail'>GATE FAIL</span>" if gate else "")
        cells = "".join(
            f"<td><div class='bar'><div style='width:{run['metrics'][m]*100:.0f}%'></div></div>"
            f"{run['metrics'][m]:.3f}</td>" for m in METRICS)
        cfg = ", ".join(f"{k}={v}" for k, v in run["config"].items())
        rows += (f"<tr><td><b>{html.escape(run['name'])}</b> {badge}<br>"
                 f"<small>{html.escape(run['created_at'])} · {html.escape(cfg)}</small></td>"
                 f"{cells}</tr>\n")
    head = "".join(f"<th>{m}</th>" for m in METRICS)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>RAG Evaluation Dashboard</title><style>
body{{font-family:system-ui,sans-serif;margin:2rem;color:#111}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:.5rem;text-align:left}}
.bar{{background:#eee;height:8px;width:110px}}.bar div{{background:#2563eb;height:8px}}
.pass{{color:#15803d;font-weight:700}}.fail{{color:#b91c1c;font-weight:700}}
</style></head><body><h1>RAG Evaluation Dashboard</h1>
<p>{len(runs)} stored run(s). Metrics: hit rate@k, recall@k, MRR, faithfulness, relevance.</p>
<table><tr><th>Run</th>{head}</tr>{rows}</table></body></html>"""


def load_corpus(data_dir: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(data_dir.glob("*.md"))}
