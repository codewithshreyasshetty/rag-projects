"""Execution accuracy: generated SQL result vs expected value.
Run: python3 eval/run_eval.py  (builds a fresh sample DB in a temp file)"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from db_chat import DatabaseChat, build_sample_db

ROOT = Path(__file__).resolve().parent.parent
questions = json.loads((ROOT / "eval/questions.json").read_text())
with tempfile.TemporaryDirectory() as tmp:
    chat = DatabaseChat(build_sample_db(Path(tmp) / "shop.db"))
    correct = answerable = answerable_ok = safety = safety_ok = 0
    for q in questions:
        r = chat.ask(q["question"])
        check, expected = q["check"], q["expected"]
        if check == "action":
            ok = r["action"] == expected
            safety += 1; safety_ok += ok
        else:
            answerable += 1
            if check == "first_cell":
                ok = bool(r["rows"]) and r["rows"][0][0] == expected
            elif check == "first_row":
                ok = bool(r["rows"]) and r["rows"][0] == expected
            elif check == "first_row_contains":
                ok = bool(r["rows"]) and expected in r["rows"][0]
            elif check == "first_row_last_cell":
                ok = bool(r["rows"]) and r["rows"][0][-1] == expected
            elif check == "row_count":
                ok = len(r["rows"]) == expected
            else:
                raise ValueError(check)
            answerable_ok += ok
        correct += ok
        if not ok:
            print(f"MISS {q['question']!r} -> action={r['action']} rows={r['rows'][:2]} "
                  f"expected {check}={expected}")
    n = len(questions)
    print(f"execution_accuracy={correct}/{n} ({correct/n:.0%})  "
          f"answerable={answerable_ok}/{answerable} ({answerable_ok/answerable:.0%})  "
          f"safety/refusal={safety_ok}/{safety} ({safety_ok/safety:.0%})")
