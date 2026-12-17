"""CLI:
  python3 app/cli.py run --name baseline --chunk-size 600 --k 4
  python3 app/cli.py list
  python3 app/cli.py compare baseline degraded
  python3 app/cli.py gate baseline          (exit 1 if the gate fails)
  python3 app/cli.py dashboard              (writes eval/dashboard.html)
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (Config, compare_runs, dashboard_html, list_runs, load_corpus,
                      load_run, release_gate, run_evaluation, save_run, METRICS)

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "eval/runs.db"

def show(run):
    m = run["metrics"]
    print(f"{run['name']:16s} " + "  ".join(f"{k}={m[k]:.3f}" for k in METRICS))

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--name", required=True)
    r.add_argument("--chunk-size", type=int, default=600)
    r.add_argument("--k", type=int, default=4)
    r.add_argument("--min-score", type=float, default=0.08)
    sub.add_parser("list")
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    g = sub.add_parser("gate"); g.add_argument("run")
    d = sub.add_parser("dashboard"); d.add_argument("--out", default=str(ROOT / "eval/dashboard.html"))
    args = p.parse_args()

    if args.cmd == "run":
        golden = json.loads((ROOT / "eval/golden.json").read_text())
        run = run_evaluation(args.name, load_corpus(ROOT / "data"), golden,
                             Config(args.chunk_size, args.k, args.min_score))
        run["id"] = save_run(DB, run); show(run)
    elif args.cmd == "list":
        for run in list_runs(DB):
            print(f"#{run['id']} ", end=""); show(run)
    elif args.cmd == "compare":
        result = compare_runs(load_run(DB, args.a), load_run(DB, args.b))
        print(f"{result['from']} -> {result['to']}")
        for m, d in result["deltas"].items():
            print(f"  {m:14s} {d:+.3f}" + ("  REGRESSION" if m in result["regressions"] else ""))
    elif args.cmd == "gate":
        thresholds = json.loads((ROOT / "eval/gate.json").read_text())
        result = release_gate(load_run(DB, args.run), thresholds)
        for c in result["checks"]:
            print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['metric']:14s} "
                  f"{c['value']:.3f} >= {c['threshold']:.3f}")
        print("RELEASE GATE:", "PASS" if result["passed"] else "FAIL")
        sys.exit(0 if result["passed"] else 1)
    elif args.cmd == "dashboard":
        thresholds = json.loads((ROOT / "eval/gate.json").read_text())
        Path(args.out).write_text(dashboard_html(list_runs(DB), thresholds))
        print("Wrote", args.out)

if __name__ == "__main__":
    main()
