"""CLI: python3 app/cli.py --user priya "What is the salary band for L5?"
       python3 app/cli.py --list-users
Queries are appended to audit.log.jsonl in the project root."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb import build_kb, load_users

ROOT = Path(__file__).resolve().parent.parent

def main():
    ap = argparse.ArgumentParser(description="Enterprise KB with access control")
    ap.add_argument("--user", help="user id from data/users.json")
    ap.add_argument("--list-users", action="store_true")
    ap.add_argument("question", nargs="?", default="")
    args = ap.parse_args()
    users = load_users(ROOT / "data" / "users.json")
    if args.list_users:
        for u in users.values():
            print(f"{u.user_id:10} role={u.role:16} department={u.department}")
        return
    if args.user not in users:
        ap.error(f"unknown user {args.user!r}; try --list-users")
    kb = build_kb(ROOT, audit_path=ROOT / "audit.log.jsonl")
    print(json.dumps(kb.answer(users[args.user], args.question), indent=2))

if __name__ == "__main__":
    main()
