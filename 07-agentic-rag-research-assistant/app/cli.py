"""CLI: python3 app/cli.py "What was Acme revenue in 2025 and what is the churn rate in 2025?"
Options: --trace (show plan/route/grade steps), --baseline (single-pass),
--max-steps N, --max-cost N."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import ResearchAgent

ROOT = Path(__file__).resolve().parent.parent
args, opts, question_parts = sys.argv[1:], {}, []
i = 0
while i < len(args):
    if args[i] in ("--max-steps", "--max-cost"):
        opts[args[i]] = int(args[i + 1]); i += 2
    elif args[i].startswith("--"):
        opts[args[i]] = True; i += 1
    else:
        question_parts.append(args[i]); i += 1
question = " ".join(question_parts) or \
    "What was Acme revenue in 2025 and what is the churn rate in 2025?"
agent = ResearchAgent(ROOT / "data",
                      max_steps=opts.get("--max-steps", 12),
                      max_cost=opts.get("--max-cost", 20))
r = agent.baseline_answer(question) if opts.get("--baseline") else agent.answer(question)
print(r["answer"])
print(f"\nsteps={r['steps']} cost={r['cost']} citations={r['citations']}")
if opts.get("--trace") and "trace" in r:
    print("\nTRACE:")
    for entry in r["trace"]:
        print(" ", json.dumps(entry))
