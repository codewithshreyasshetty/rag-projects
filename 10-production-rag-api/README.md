# 10 — Production RAG API

**Level:** Advanced · RAG Project 10 of 10

The same RAG core as Project 01, wrapped in everything a real service
needs: streaming, caching, rate limiting, tracing, timeouts with
fallback, health/metrics endpoints, a Dockerfile, CI, and an eval
gate that fails the build when quality or latency regresses.
Standard library only — the service core (`app/service.py`) is
framework-agnostic, so swapping the stdlib HTTP layer for FastAPI
later changes nothing else.

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness + indexed chunks + cache hit rate (Docker healthcheck target) |
| `GET /metrics` | Request/error counts, cache hits/misses + hit rate, p50/p95 latency, rate-limited + timeout counts |
| `POST /ask` | `{"question": "..."}` → answer, citations, `trace_id`, latency; `X-Cache` / `X-Trace-Id` headers |
| `POST /ask/stream` | Server-Sent Events: `token` events streamed as produced, then a `done` event with citations |

## Production pieces

- **Streaming (SSE):** tokens are flushed per event, not buffered.
- **Response cache:** thread-safe LRU + TTL (128 entries, 300 s),
  keyed by normalised question; refusals are never cached.
- **Rate limiting:** per-client token bucket (burst 20, refill
  5/s); excess gets HTTP 429 + `Retry-After`. Client id from the
  `X-Client-Id` header or IP.
- **Tracing:** every request gets a trace id and structured JSON log
  lines with per-stage timings (retrieve ms, total latency, cache
  hit, fallback) — ready to ship to any log aggregator.
- **Timeouts + fallback:** generation runs under a 2 s deadline; on
  timeout the caller still gets a fast extractive answer flagged
  `"fallback": true` instead of a 500.
- **Refusal:** weak retrieval evidence → "I don't know", no citations.
- **Dockerfile:** `python:3.12-slim`, no pip installs, healthcheck
  against `/health`.
- **CI + eval gate:** `.github/workflows/ci.yml` runs the tests and
  `eval/gate.py`, which fails if accuracy < 85%, the refusal case
  breaks, p95 > 500 ms, or any request errors. (In a monorepo, copy
  the workflow to the repo root and adjust paths.)

## Run it

```bash
python3 app/server.py --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "How much does the Pro plan cost per month?"}'
curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \
     -d '{"question": "What is the refund policy?"}'
curl localhost:8000/metrics
python3 eval/run_eval.py     # accuracy, refusal, cache hit rate, p50/p95
python3 eval/gate.py         # CI quality gate (exit 1 on regression)
python3 -m unittest discover -s tests -v
docker build -t rag-api . && docker run -p 8000:8000 rag-api
```

No API keys, no dependencies. Tests use core logic directly plus
localhost-only HTTP on an ephemeral port.

## Measured results (8-question eval, each asked twice = 16 requests)

```text
accuracy=7/7 (100%)  refusal=1/1  cache_hit_rate=44%  p50=0.03ms  p95=0.8ms  requests=16 errors=0
EVAL GATE PASSED
```

All 7 answerable questions cited the correct document and the
unanswerable one was refused. Cache hit rate is 44% (7/16) because
the second pass is fully cached except the refusal, which is
deliberately never cached. p95 latency is under 1 ms locally with
extractive generation; with a real LLM the same metrics would track
provider latency and the cache/timeout/fallback paths matter far
more. 14 tests pass (cache TTL/LRU, rate-limit burst → 429, timeout
fallback, SSE streaming, metrics, gate thresholds, HTTP endpoints).

## Interview talking point

"A RAG demo becomes a product with the boring parts: cache repeated
questions, rate-limit per client, trace every request with stage
timings, put generation under a deadline with a graceful fallback,
expose health and p95/cache metrics, and gate CI on an eval set so
a prompt or chunking change can't silently regress quality."

## Next steps

- FastAPI + uvicorn behind a reverse proxy; Redis for shared cache
  and rate limits across replicas.
- Real LLM generation (streaming tokens from the provider) and
  embeddings + vector DB retrieval.
- OpenTelemetry traces + Prometheus metrics; auth (API keys/JWT).
- Load test (k6/locust) and autoscaling on p95 + queue depth.
