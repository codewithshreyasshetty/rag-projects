"""Eval + load check: answer accuracy, refusal, cache behaviour, p95.
Also used as the CI quality gate (see eval/gate.py)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from service import RateLimiter, build_service

ROOT = Path(__file__).resolve().parent.parent


def run() -> dict:
    service = build_service(ROOT, limiter=RateLimiter(capacity=10000, refill_per_second=10000),
                            log=lambda line: None)
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())
    correct = refused_ok = answerable = 0
    for item in questions:
        _, payload = service.ask(item["q"], client_id="eval")
        if item["expect_source"] is None:
            refused_ok += int(payload["refused"])
        else:
            answerable += 1
            correct += int(item["expect_source"] in payload["citations"] and not payload["refused"])
    # Repeat every question: second pass should be served from cache.
    for item in questions:
        service.ask(item["q"], client_id="eval")
    m = service.metrics_snapshot()
    result = {"answerable": answerable, "correct": correct,
              "accuracy": round(correct / answerable, 4) if answerable else 0,
              "refusal_correct": refused_ok,
              "cache_hit_rate": m["cache_hit_rate"],
              "latency_p50_ms": m["latency_p50_ms"],
              "latency_p95_ms": m["latency_p95_ms"],
              "requests": m["requests"], "errors": m["errors"]}
    print(f"accuracy={correct}/{answerable} ({result['accuracy']:.0%})  "
          f"refusal={refused_ok}/1  cache_hit_rate={m['cache_hit_rate']:.0%}  "
          f"p50={m['latency_p50_ms']}ms  p95={m['latency_p95_ms']}ms  "
          f"requests={m['requests']} errors={m['errors']}")
    return result


if __name__ == "__main__":
    run()
