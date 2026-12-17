"""Hit rate@k + refusal accuracy across chunk sizes. Run: python3 eval/run_eval.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from rag import RagIndex

ROOT = Path(__file__).resolve().parent.parent
questions = json.loads((ROOT / "eval/questions.json").read_text())
for size in (300, 600, 1000):
    index = RagIndex(chunk_size=size, overlap=size // 5)
    for doc in sorted((ROOT / "data").glob("*.txt")):
        index.add_document(doc)
    hits = refusals = answerable = unanswerable = 0
    for q in questions:
        result = index.answer(q["question"], k=4)
        if q["answerable"]:
            answerable += 1
            if any(r["source"] == q["expected_source"] for r in result["retrieved"]):
                hits += 1
        else:
            unanswerable += 1
            refusals += int(result["refused"])
    print(f"chunk_size={size:5d}  hit_rate@4={hits}/{answerable} ({hits/answerable:.0%})  "
          f"refusal_accuracy={refusals}/{unanswerable} ({refusals/unanswerable:.0%})  chunks={len(index.chunks)}")
