"""Usage: python3 app/cli.py "ERR-4021" [--mode vector|bm25|hybrid|hybrid_rerank]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import HybridSearch

engine = HybridSearch.from_file(Path(__file__).resolve().parent.parent / "data" / "corpus.json")

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--mode")]
    mode = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--mode=")),
                "hybrid_rerank")
    query = " ".join(args) or "ERR-4021"
    for mode_name in ((mode,) if "--mode" in " ".join(sys.argv) else
                      ("vector", "bm25", "hybrid", "hybrid_rerank")):
        print(f"[{mode_name}] {query!r}")
        for r in engine.search(query, k=5, mode=mode_name):
            print(f"  {r['score']:>8}  {r['id']:10s} {r['title']}")
