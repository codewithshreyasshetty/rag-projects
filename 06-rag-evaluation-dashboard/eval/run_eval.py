"""Run three configs, store them, compare, gate, and build the dashboard.
Reproducible: resets eval/runs.db first. Run: python3 eval/run_eval.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from evaluate import (Config, compare_runs, dashboard_html, list_runs, load_corpus,
                      release_gate, run_evaluation, save_run, METRICS)

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "eval/runs.db"
DB.unlink(missing_ok=True)
golden = json.loads((ROOT / "eval/golden.json").read_text())
docs = load_corpus(ROOT / "data")
thresholds = json.loads((ROOT / "eval/gate.json").read_text())

runs = {}
for name, cfg in (("baseline-k4", Config(chunk_size=600, k=4)),
                  ("small-chunks", Config(chunk_size=250, k=4)),
                  ("degraded-k1", Config(chunk_size=600, k=1))):
    run = run_evaluation(name, docs, golden, cfg)
    run["id"] = save_run(DB, run); runs[name] = run
    print(f"{name:14s} " + "  ".join(f"{m}={run['metrics'][m]:.3f}" for m in METRICS))

cmp = compare_runs(runs["baseline-k4"], runs["degraded-k1"])
print(f"\ncompare baseline-k4 -> degraded-k1: regressions={cmp['regressions']}")
for name in runs:
    gate = release_gate(runs[name], thresholds)
    failed = [c["metric"] for c in gate["checks"] if not c["passed"]]
    print(f"gate {name:14s} {'PASS' if gate['passed'] else 'FAIL ' + str(failed)}")

out = ROOT / "eval/dashboard.html"
out.write_text(dashboard_html(list_runs(DB), thresholds))
print(f"\ndashboard: {out}  ({len(list_runs(DB))} runs stored in eval/runs.db)")
