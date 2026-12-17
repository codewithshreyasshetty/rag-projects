"""Table/figure/text value accuracy: multimodal vs text-only baseline.
Run: python3 eval/run_eval.py"""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from multimodal import MultimodalIndex

ROOT = Path(__file__).resolve().parent.parent
questions = json.loads((ROOT / "eval/questions.json").read_text())

for name, baseline in (("multimodal", False), ("text-only baseline", True)):
    index = MultimodalIndex(baseline=baseline)
    for doc in sorted((ROOT / "data").glob("*.md")):
        index.add_document(doc)
    correct, by_kind, totals = 0, defaultdict(int), defaultdict(int)
    for q in questions:
        r = index.answer(q["question"])
        ok = (not r["refused"]) and q["expected"] in r["answer"]
        if not baseline and q["expected_label"]:
            ok = ok and r["citations"] and r["citations"][0]["label"] == q["expected_label"]
        correct += ok; by_kind[q["kind"]] += ok; totals[q["kind"]] += 1
        if not ok:
            print(f"  MISS [{name}] {q['question']} -> {r['answer'][:90]}")
    detail = "  ".join(f"{k}={by_kind[k]}/{totals[k]}" for k in ("table", "image", "text"))
    print(f"{name:18s} accuracy={correct}/{len(questions)} "
          f"({correct/len(questions):.0%})  {detail}  parts={len(index.parts)}")
