"""CLI: python3 app/cli.py "What was revenue in the third quarter of 2025?"
Add --baseline to run the naive text-only pipeline instead."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from multimodal import MultimodalIndex

ROOT = Path(__file__).resolve().parent.parent
baseline = "--baseline" in sys.argv
question = " ".join(a for a in sys.argv[1:] if a != "--baseline") or \
    "What was revenue in the third quarter of 2025?"
index = MultimodalIndex(baseline=baseline)
for doc in sorted((ROOT / "data").glob("*.md")):
    index.add_document(doc)
r = index.answer(question)
print(f"({'baseline' if baseline else 'multimodal'}) {r['answer']}")
if r["citations"]:
    print("Citation:", r["citation_text"])
print(f"refused={r['refused']}  latency={r['latency_ms']} ms  parts={len(index.parts)}")
for hit in r["retrieved"]:
    print(f"  {hit['score']:.3f}  {hit['kind']:5s} {hit['label'] or '-':9s} "
          f"{hit['source']} p.{hit['page']}")
