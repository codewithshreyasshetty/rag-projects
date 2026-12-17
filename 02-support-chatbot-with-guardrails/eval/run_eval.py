"""Action accuracy by category + citation accuracy. Run: python3 eval/run_eval.py"""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from chatbot import SupportChatbot

ROOT = Path(__file__).resolve().parent.parent
bot = SupportChatbot.from_file(ROOT / "data" / "help-centre.json")
questions = json.loads((ROOT / "eval/questions.json").read_text())
by_cat, cited, answerable = defaultdict(lambda: [0, 0]), 0, 0
for q in questions:
    r = bot.ask(q["question"])
    ok = r["action"] == q["expected_action"]
    by_cat[q["category"]][0] += ok
    by_cat[q["category"]][1] += 1
    if q["category"] == "normal":
        answerable += 1
        cited += bool(r["citations"] and r["citations"][0]["id"] == q["expected_article"])
    if not ok:
        print(f"MISS [{q['category']}] {q['question']!r} -> {r['action']} "
              f"(expected {q['expected_action']}, confidence {r['confidence']})")
total_ok = sum(v[0] for v in by_cat.values())
for cat in ("normal", "injection", "unsafe", "off_topic", "low_confidence"):
    ok, n = by_cat[cat]
    print(f"{cat:15s} {ok}/{n} ({ok/n:.0%})")
print(f"{'OVERALL':15s} {total_ok}/{len(questions)} ({total_ok/len(questions):.0%})  "
      f"top-citation accuracy={cited}/{answerable} ({cited/answerable:.0%})")
