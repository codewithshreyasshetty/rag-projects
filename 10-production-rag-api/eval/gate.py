"""CI eval gate: fail the build if quality or latency regresses.
Thresholds: accuracy >= 85%, refusal correct, p95 <= 500 ms, no errors."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_eval import run

THRESHOLDS = {"accuracy": 0.85, "latency_p95_ms": 500}


def check(result: dict) -> list[str]:
    failures = []
    if result["accuracy"] < THRESHOLDS["accuracy"]:
        failures.append(f"accuracy {result['accuracy']:.0%} < {THRESHOLDS['accuracy']:.0%}")
    if result["refusal_correct"] < 1:
        failures.append("refusal case failed (answered an unanswerable question)")
    if result["latency_p95_ms"] > THRESHOLDS["latency_p95_ms"]:
        failures.append(f"p95 {result['latency_p95_ms']}ms > {THRESHOLDS['latency_p95_ms']}ms")
    if result["errors"]:
        failures.append(f"{result['errors']} request errors")
    return failures


if __name__ == "__main__":
    failures = check(run())
    if failures:
        print("EVAL GATE FAILED: " + "; ".join(failures))
        sys.exit(1)
    print("EVAL GATE PASSED")
