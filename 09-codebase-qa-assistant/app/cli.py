"""CLI: python3 app/cli.py "Where is the webhook signature verified?"
       python3 app/cli.py --repo path/to/repo --reindex
Index state is cached in .index-state.json (delete it for a full rebuild)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from codebase import CodeIndex

ROOT = Path(__file__).resolve().parent.parent

def main():
    ap = argparse.ArgumentParser(description="Codebase Q&A assistant")
    ap.add_argument("--repo", default=str(ROOT / "sample_repo"))
    ap.add_argument("--reindex", action="store_true", help="only (re)index and print stats")
    ap.add_argument("question", nargs="?", default="")
    args = ap.parse_args()
    index = CodeIndex()
    stats = index.index_repo(Path(args.repo), state_path=ROOT / ".index-state.json")
    if args.reindex or not args.question:
        print(json.dumps(stats, indent=2))
        return
    print(json.dumps(index.answer(args.question), indent=2))

if __name__ == "__main__":
    main()
