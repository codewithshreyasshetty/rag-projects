"""Codebase Q&A assistant — dependency-free RAG core.

How it differs from document RAG:
- Chunking follows code structure: the `ast` module splits each file
  into one chunk per function / class / method (plus a module chunk),
  so a chunk is a complete, citable unit of code.
- Every chunk carries metadata: file, qualified symbol name, kind,
  and exact start/end line numbers, so answers cite `file.py:12-30`.
- Retrieval is hybrid: TF-IDF cosine over docstrings + code tokens,
  blended with exact keyword/symbol matching (code questions often
  name the identifier, e.g. "where is verify_webhook_signature?").
- Re-indexing is incremental: files are SHA-256 hashed and only
  added/changed files are re-parsed; deleted files drop their chunks.

Swap TF-IDF for code embeddings (e.g. Voyage code, CodeBERT) and add
an LLM to synthesise answers from the retrieved symbols for scale.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your which".split())


def tokens(text: str) -> list[str]:
    """Split identifiers: verify_webhook_signature -> verify webhook signature,
    and camelCase -> camel case, so natural-language questions match code."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOP and len(t) > 1]


@dataclass
class CodeChunk:
    file: str            # path relative to repo root
    symbol: str          # qualified name, e.g. Order.total_paise
    kind: str            # module | class | function | method
    start_line: int
    end_line: int
    docstring: str
    code: str
    vector: dict = field(default_factory=dict, repr=False)

    @property
    def ref(self) -> str:
        return f"{self.file}:{self.start_line}-{self.end_line}"

    def searchable(self) -> str:
        # Symbol name repeated: identifier matches should rank strongly.
        return f"{self.symbol} {self.symbol} {self.docstring} {self.code}"


def parse_file(path: Path, root: Path) -> list[CodeChunk]:
    source = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source)
    lines = source.splitlines()
    rel = str(path.relative_to(root))
    chunks = [CodeChunk(rel, path.stem, "module", 1, max(len(lines), 1),
                        ast.get_docstring(tree) or "", source[:800])]

    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbol = f"{prefix}{child.name}"
                kind = ("class" if isinstance(child, ast.ClassDef)
                        else "method" if prefix else "function")
                segment = ast.get_source_segment(source, child) or ""
                chunks.append(CodeChunk(
                    rel, symbol, kind, child.lineno, child.end_lineno or child.lineno,
                    ast.get_docstring(child) or "", segment))
                visit(child, prefix=f"{symbol}.")
            else:
                visit(child, prefix)

    visit(tree)
    return chunks


class CodeIndex:
    def __init__(self):
        self.chunks: list[CodeChunk] = []
        self.idf: dict[str, float] = {}
        self.file_hashes: dict[str, str] = {}

    # -- indexing -----------------------------------------------------
    def index_repo(self, root: Path, state_path: Path | None = None) -> dict:
        """Incrementally (re)index a repo. With a state file, unchanged
        files (same SHA-256) keep their chunks and are not re-parsed."""
        root = Path(root)
        old_chunks: dict[str, list[CodeChunk]] = {}
        if state_path and Path(state_path).exists():
            state = json.loads(Path(state_path).read_text(encoding="utf-8"))
            self.file_hashes = state.get("file_hashes", {})
            for c in state.get("chunks", []):
                old_chunks.setdefault(c["file"], []).append(CodeChunk(**c))
        stats = {"added": 0, "changed": 0, "unchanged": 0, "removed": 0, "reparsed": 0}
        current, new_hashes, new_chunks = {}, {}, []
        for path in sorted(root.rglob("*.py")):
            rel = str(path.relative_to(root))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            current[rel], new_hashes[rel] = path, digest
            if self.file_hashes.get(rel) == digest and rel in old_chunks:
                stats["unchanged"] += 1
                new_chunks.extend(old_chunks[rel])
            else:
                stats["changed" if rel in self.file_hashes else "added"] += 1
                stats["reparsed"] += 1
                new_chunks.extend(parse_file(path, root))
        stats["removed"] = len(set(self.file_hashes) - set(current))
        self.chunks, self.file_hashes = new_chunks, new_hashes
        self._build()
        if state_path:
            Path(state_path).write_text(json.dumps({
                "file_hashes": self.file_hashes,
                "chunks": [{k: getattr(c, k) for k in
                            ("file", "symbol", "kind", "start_line", "end_line",
                             "docstring", "code")} for c in self.chunks]},
                indent=1), encoding="utf-8")
        stats["files"] = len(current)
        stats["chunks"] = len(self.chunks)
        return stats

    def _build(self) -> None:
        n = len(self.chunks) or 1
        df, counts = Counter(), []
        for c in self.chunks:
            cnt = Counter(tokens(c.searchable()))
            counts.append(cnt)
            df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        for c, cnt in zip(self.chunks, counts):
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            c.vector = {t: v / norm for t, v in vec.items()}

    # -- retrieval ----------------------------------------------------
    def retrieve(self, question: str, k: int = 4) -> list[tuple[CodeChunk, float]]:
        """Hybrid score = 0.6 * TF-IDF cosine + 0.4 * keyword overlap,
        with an exact-symbol bonus when the question names an identifier."""
        qterms = set(tokens(question))
        if not qterms or not self.chunks:
            return []
        q = Counter(tokens(question))
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        lowered = question.lower()
        scored = []
        for c in self.chunks:
            cosine = sum(qvec.get(t, 0.0) * w for t, w in c.vector.items())
            keyword = len(qterms & set(tokens(c.searchable()))) / len(qterms)
            bonus = 0.5 if c.symbol.lower() in lowered and c.kind != "module" else 0.0
            scored.append((c, 0.6 * cosine + 0.4 * keyword + bonus))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(c, round(s, 4)) for c, s in scored[:k] if s > 0]

    def answer(self, question: str, k: int = 4, min_score: float = 0.15) -> dict:
        started = time.perf_counter()
        hits = self.retrieve(question, k)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if not hits or hits[0][1] < min_score:
            return {"answer": "I don't know — nothing in this codebase matches that.",
                    "citations": [], "retrieved": [], "refused": True,
                    "latency_ms": latency_ms}
        top = hits[0][0]
        summary = top.docstring.split("\n")[0] if top.docstring else "No docstring."
        answer = f"`{top.symbol}` ({top.kind}) in {top.ref}: {summary}"
        if len(hits) > 1:
            answer += " See also: " + ", ".join(
                f"`{c.symbol}` ({c.ref})" for c, _ in hits[1:3]) + "."
        return {"answer": answer, "refused": False,
                "citations": [{"file": c.file, "symbol": c.symbol, "kind": c.kind,
                               "start_line": c.start_line, "end_line": c.end_line,
                               "ref": c.ref} for c, _ in hits[:3]],
                "retrieved": [{"ref": c.ref, "symbol": c.symbol, "kind": c.kind,
                               "score": s} for c, s in hits],
                "latency_ms": latency_ms}
