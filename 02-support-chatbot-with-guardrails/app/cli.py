"""Usage: python3 app/cli.py "How do I get a refund?"  (no argument = chat loop)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chatbot import SupportChatbot

bot = SupportChatbot.from_file(Path(__file__).resolve().parent.parent / "data" / "help-centre.json")


def show(question: str) -> None:
    r = bot.ask(question)
    print(f"[{r['action']}] {r['answer']}")
    for c in r["citations"]:
        print(f"  source: {c['id']} — {c['title']} (score {c['score']})")
    if r["action"] == "handoff":
        print(f"  handoff summary: {r['summary']}")
    print(f"  confidence={r['confidence']} latency={r['latency_ms']}ms")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        print("Support bot — type a question, 'quit' to exit.")
        while True:
            try:
                q = input("you> ").strip()
            except EOFError:
                break
            if q.lower() in ("quit", "exit"):
                break
            if q:
                show(q)
