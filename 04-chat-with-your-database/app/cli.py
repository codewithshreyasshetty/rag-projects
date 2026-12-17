"""Usage: python3 app/cli.py "What was total revenue by category?" (no arg = chat loop)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from db_chat import DatabaseChat

ROOT = Path(__file__).resolve().parent.parent
chat = DatabaseChat(ROOT / "data" / "shop.db")


def show(question: str) -> None:
    r = chat.ask(question)
    print(f"[{r['action']}] {r['answer']}")
    if r["explanation"]:
        print(f"  explanation: {r['explanation']} (schema: {', '.join(r['schema_used'])})")
    if r["sql"]:
        print(f"  SQL: {r['sql']}")
    if r["rows"] and len(r["rows"]) > 1:
        print("  " + " | ".join(r["columns"]))
        for row in r["rows"][:10]:
            print("  " + " | ".join(str(v) for v in row))
    print(f"  latency={r['latency_ms']}ms attempts={len(r['attempts'])}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        print("Chat with the shop database — type a question, 'quit' to exit.")
        while True:
            try:
                q = input("you> ").strip()
            except EOFError:
                break
            if q.lower() in ("quit", "exit"):
                break
            if q:
                show(q)
