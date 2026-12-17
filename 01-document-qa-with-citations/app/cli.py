"""CLI: python3 app/cli.py "your question" [files...]  (defaults to data/)"""
import sys
from pathlib import Path
from rag import RagIndex

ROOT = Path(__file__).resolve().parent.parent
index = RagIndex()
files = [Path(p) for p in sys.argv[2:]] or sorted((ROOT / "data").glob("*"))
for f in files:
    if f.suffix.lower() in {".txt", ".md", ".pdf"}:
        print(f"indexed {f.name}: {index.add_document(f)} chunks")
result = index.answer(sys.argv[1] if len(sys.argv) > 1 else "What is this about?")
print("\n" + result["answer"])
for c in result["citations"]:
    print(f"  [{c['source']}, page {c['page']}]")
print(f"({result['latency_ms']} ms, refused={result['refused']})")
