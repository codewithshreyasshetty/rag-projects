"""Agentic RAG research assistant: plan -> route -> grade -> re-retrieve -> cite.

Dependency-free core. A heuristic planner splits compound questions into
sub-questions (an LLM planner is the production upgrade), a router sends each
sub-question to the right tool — document search (TF-IDF), a metrics database
(CSV loaded into SQLite), or a clearly-labelled web stub (canned results; swap
in a real search API) — evidence is graded A/B/C, weak evidence triggers
re-retrieval with an expanded query, and the final answer is synthesised per
sub-question with citations. Step and cost limits bound the loop, and every
action is recorded in a trace. A single-pass baseline (one document retrieval
for the whole question) is included for the eval comparison.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your".split())
TOKEN = re.compile(r"[a-z0-9][a-z0-9.%$-]*")
METRICS = ["active users", "revenue", "headcount", "churn", "nps"]
WEB_HINTS = ("market", "competitor", "industry", "latest", "news", "trend")
SYNONYMS = {"earnings": "revenue", "staff": "headcount", "employees": "headcount",
            "attrition": "churn", "satisfaction": "nps", "sales": "revenue"}
TOOL_COST = {"docs": 1, "database": 1, "web": 3}  # web calls cost more


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


# --- planner -----------------------------------------------------------------
def plan(question: str) -> list[str]:
    """Split a compound question into sub-questions on 'and' / ';'."""
    parts = [p.strip(" ?.").strip() for p in re.split(r"\s+and\s+|;\s*", question)]
    parts = [p for p in parts if len(tokens(p)) >= 2]
    return parts or [question.strip(" ?.")]


def route(sub_question: str) -> str:
    q = sub_question.lower()
    if any(m in q for m in METRICS):
        return "database"
    if any(h in q for h in WEB_HINTS):
        return "web"
    return "docs"


def expand(query: str) -> str:
    return query + " " + " ".join(SYNONYMS[t] for t in tokens(query) if t in SYNONYMS)


def grade(score: float) -> str:
    return "A" if score >= 0.35 else "B" if score >= 0.18 else "C" if score > 0 else "none"


# --- tools -------------------------------------------------------------------
class DocSearch:
    def __init__(self, data_dir: Path):
        self.chunks: list[tuple[str, str]] = []
        for path in sorted(data_dir.glob("*.md")):
            for para in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                para = " ".join(para.split()).lstrip("# ").strip()
                if len(para) > 40:
                    self.chunks.append((path.name, para))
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

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = Counter(tokens(query))
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = [(src, text, sum(qvec.get(t, 0.0) * w for t, w in vec.items()))
                  for (src, text), vec in zip(self.chunks, self.vectors)]
        scored.sort(key=lambda x: x[2], reverse=True)
        qterms = set(tokens(query))
        # A query term absent from the whole corpus (e.g. "earnings" when the
        # docs/DB say "revenue") means the key concept is missing: penalise
        # the grade so the agent re-retrieves with an expanded query.
        unknown = qterms - set(self.idf)
        out = []
        for src, text, score in scored[:k]:
            if score <= 0:
                continue
            if unknown:
                score *= 0.3
            ranked = sorted(re.split(r"(?<=[.!?])\s+", text),
                            key=lambda s: len(qterms & set(tokens(s))), reverse=True)
            best = " ".join(s.strip() for s in ranked[:2]) if ranked else text
            out.append({"tool": "docs", "text": best, "score": round(score, 4),
                        "citation": f"[docs:{src}]"})
        return out


class MetricsDB:
    """CSV metrics loaded into SQLite; exact metric+year lookup."""

    def __init__(self, csv_path: Path):
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE TABLE metrics(metric TEXT, entity TEXT,"
                          " year INTEGER, value TEXT, unit TEXT)")
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = [(r["metric"], r["entity"], int(r["year"]), r["value"], r["unit"])
                    for r in csv.DictReader(f)]
        self.conn.executemany("INSERT INTO metrics VALUES (?,?,?,?,?)", rows)

    def search(self, query: str) -> list[dict]:
        q = query.lower()
        metric = next((m for m in METRICS if m in q), None)
        if not metric:
            return []
        year = re.search(r"\b(20\d{2})\b", q)
        sql = "SELECT entity, year, value, unit FROM metrics WHERE metric=?"
        params: list = [metric]
        if year:
            sql += " AND year=?"; params.append(int(year.group(1)))
        out = []
        for entity, yr, value, unit in self.conn.execute(sql, params):
            out.append({"tool": "database", "score": 1.0 if year else 0.6,
                        "text": f"{metric.capitalize()} for {entity} in {yr} was {value} {unit}.",
                        "citation": "[db:metrics]"})
        return out


class WebStub:
    """Canned web results from data/web_stub.json — NOT live web search.
    Swap in a real search API (Bing/Tavily/Serper) behind this interface."""

    def __init__(self, stub_path: Path):
        self.entries = json.loads(stub_path.read_text(encoding="utf-8"))

    def search(self, query: str) -> list[dict]:
        qterms = set(tokens(query))
        out = []
        for e in self.entries:
            overlap = len(qterms & set(tokens(" ".join(e["keywords"]))))
            if overlap:
                out.append({"tool": "web", "text": e["snippet"],
                            "score": round(min(0.3 + 0.1 * overlap, 0.8), 4),
                            "citation": f"[web-stub:{e['title']}]"})
        out.sort(key=lambda x: x["score"], reverse=True)
        return out[:2]


# --- agent -------------------------------------------------------------------
class ResearchAgent:
    def __init__(self, data_dir: Path, max_steps: int = 12, max_cost: int = 20,
                 max_retries: int = 1):
        self.tools = {"docs": DocSearch(data_dir),
                      "database": MetricsDB(data_dir / "metrics.csv"),
                      "web": WebStub(data_dir / "web_stub.json")}
        self.max_steps, self.max_cost, self.max_retries = max_steps, max_cost, max_retries

    def _call(self, tool: str, query: str, trace: list, state: dict) -> list[dict]:
        if state["steps"] >= self.max_steps or \
                state["cost"] + TOOL_COST[tool] > self.max_cost:
            state["truncated"] = True
            trace.append({"step": state["steps"], "action": "limit",
                          "detail": f"step/cost limit reached before {tool} call"})
            return []
        state["steps"] += 1
        state["cost"] += TOOL_COST[tool]
        hits = self.tools[tool].search(query)
        best = grade(hits[0]["score"]) if hits else "none"
        trace.append({"step": state["steps"], "action": f"tool:{tool}",
                      "query": query, "hits": len(hits), "best_grade": best,
                      "cost_so_far": state["cost"]})
        return hits

    def _solve(self, sub_q: str, trace: list, state: dict) -> dict | None:
        tool = route(sub_q)
        trace.append({"action": "route", "sub_question": sub_q, "tool": tool})
        hits = self._call(tool, sub_q, trace, state)
        attempts = 0
        while (not hits or grade(hits[0]["score"]) in ("C", "none")) \
                and attempts < self.max_retries and not state["truncated"]:
            attempts += 1
            expanded = expand(sub_q)
            retry_tool = route(expanded)
            if retry_tool == tool and expanded == sub_q:
                retry_tool = "docs" if tool != "docs" else "database"
            trace.append({"action": "re-retrieve", "sub_question": sub_q,
                          "expanded_query": expanded, "tool": retry_tool,
                          "reason": "evidence grade too low"})
            hits = self._call(retry_tool, expanded, trace, state) or hits
            tool = retry_tool
        if hits and grade(hits[0]["score"]) != "none":
            return {**hits[0], "grade": grade(hits[0]["score"])}
        return None

    def answer(self, question: str) -> dict:
        trace, state = [], {"steps": 0, "cost": 0, "truncated": False}
        sub_questions = plan(question)
        trace.append({"action": "plan", "sub_questions": sub_questions})
        lines, citations = [], []
        for sub_q in sub_questions:
            evidence = self._solve(sub_q, trace, state)
            if evidence:
                lines.append(f"- {sub_q}: {evidence['text']} {evidence['citation']}"
                             f" (grade {evidence['grade']})")
                citations.append(evidence["citation"])
            else:
                lines.append(f"- {sub_q}: no reliable evidence found.")
        return {"question": question, "sub_questions": sub_questions,
                "answer": "\n".join(lines), "citations": citations,
                "trace": trace, "steps": state["steps"], "cost": state["cost"],
                "truncated": state["truncated"]}

    def baseline_answer(self, question: str) -> dict:
        """Single-pass baseline: one docs retrieval for the whole question."""
        hits = self.tools["docs"].search(question, k=3)
        text = " ".join(h["text"] for h in hits)
        return {"question": question, "answer": text,
                "citations": [h["citation"] for h in hits], "steps": 1, "cost": 1}
