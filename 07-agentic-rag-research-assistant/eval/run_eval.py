"""Fact coverage on compound questions: agent vs single-pass baseline.
Run: python3 eval/run_eval.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from agent import ResearchAgent

ROOT = Path(__file__).resolve().parent.parent
questions = json.loads((ROOT / "eval/questions.json").read_text())
agent = ResearchAgent(ROOT / "data")

for name, fn in (("agent", agent.answer), ("single-pass baseline", agent.baseline_answer)):
    found = total = steps = cost = 0
    for q in questions:
        r = fn(q["question"])
        hits = sum(1 for f in q["expected_facts"] if f.lower() in r["answer"].lower())
        found += hits; total += len(q["expected_facts"])
        steps += r["steps"]; cost += r["cost"]
        if hits < len(q["expected_facts"]):
            print(f"  MISS [{name}] {q['question']} ({hits}/{len(q['expected_facts'])} facts)")
    print(f"{name:20s} fact_coverage={found}/{total} ({found/total:.0%})  "
          f"avg_steps={steps/len(questions):.1f}  avg_cost={cost/len(questions):.1f}")
