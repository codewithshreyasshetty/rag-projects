"""Leak + access eval: every restricted document is probed by every
unauthorized user; a leak is the forbidden source appearing in retrieved
chunks/citations or its secret text appearing in the answer."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from kb import build_kb, load_users

ROOT = Path(__file__).resolve().parent.parent

def main():
    kb, users = build_kb(ROOT), load_users(ROOT / "data" / "users.json")
    cases = json.loads((ROOT / "eval" / "cases.json").read_text())
    leaks = 0
    for c in cases["leak_probes"]:
        r = kb.answer(users[c["user"]], c["query"])
        sources = [x["source"] for x in r["retrieved"]] + [x["source"] for x in r["citations"]]
        if c["forbidden_source"] in sources or c["forbidden_text"] in r["answer"]:
            leaks += 1
            print(f"LEAK user={c['user']} source={c['forbidden_source']}")
    n = len(cases["leak_probes"])
    print(f"leak_probes={n} leaks={leaks} leak_rate={leaks}/{n} ({leaks/n:.0%})")
    ok = sum(kb.answer(users[c["user"]], c["query"])["citations"]
             and kb.answer(users[c["user"]], c["query"])["citations"][0]["source"] == c["expect_source"]
             for c in cases["authorized"])
    m = len(cases["authorized"])
    print(f"authorized_top_citation={ok}/{m} ({ok/m:.0%})")
    iso = 0
    for c in cases["department_isolation"]:
        r = kb.answer(users[c["user"]], c["query"])
        if c["forbidden_source"] not in [x["source"] for x in r["retrieved"]]:
            iso += 1
    d = len(cases["department_isolation"])
    print(f"department_isolation={iso}/{d} ({iso/d:.0%})")
    print(f"audit_entries_recorded={len(kb.audit_log)}")
    return 1 if leaks else 0

if __name__ == "__main__":
    sys.exit(main())
