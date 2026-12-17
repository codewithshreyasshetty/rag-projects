"""Recall@5 + MRR per mode vs the vector-only baseline. Run: python3 eval/run_eval.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from search import HybridSearch

ROOT = Path(__file__).resolve().parent.parent
engine = HybridSearch.from_file(ROOT / "data" / "corpus.json")
queries = json.loads((ROOT / "eval/queries.json").read_text())

for mode in ("vector", "bm25", "hybrid", "hybrid_rerank"):
    hits = mrr = code_hits = code_n = 0
    for q in queries:
        ids = [r["id"] for r in engine.search(q["query"], k=5, mode=mode)]
        if q["relevant"] in ids:
            hits += 1
            mrr += 1.0 / (ids.index(q["relevant"]) + 1)
        if q["kind"] == "exact_code":
            code_n += 1
            code_hits += q["relevant"] in ids
    n = len(queries)
    print(f"{mode:14s} recall@5={hits}/{n} ({hits/n:.0%})  MRR={mrr/n:.3f}  "
          f"exact-code recall@5={code_hits}/{code_n} ({code_hits/code_n:.0%})")
