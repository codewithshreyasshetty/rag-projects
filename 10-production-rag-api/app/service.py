"""Production RAG API core — dependency-free, framework-agnostic.

The pieces that make a demo into a service:
- Response cache (LRU + TTL) keyed by normalised question.
- Per-client token-bucket rate limiting.
- Tracing: every request gets a trace id and structured JSON log lines
  with per-stage timings (cache / retrieve / generate).
- Timeouts with fallback: generation runs under a deadline; on timeout
  the caller still gets a fast extractive answer instead of an error.
- Metrics: request/error counts, cache hit rate, p50/p95 latency.
- Streaming: answers can be yielded token-by-token (SSE in server.py).

Generation here is extractive (no API key needed); plug an LLM call
into `generate()` and the cache/timeout/fallback/tracing all still apply.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path

STOP = set("a an the is are was were be been to of in on for and or with as at by from that this it its how many much what when where who can could do does did i you we they get give tell me my your".split())
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


@dataclass
class Chunk:
    text: str
    source: str
    vector: dict = field(default_factory=dict, repr=False)


class RagEngine:
    """TF-IDF retrieval + extractive generation over text documents."""

    def __init__(self, chunk_size: int = 500):
        self.chunk_size = chunk_size
        self.chunks: list[Chunk] = []
        self.idf: dict[str, float] = {}

    def add_document(self, path: Path) -> int:
        text = re.sub(r"\s+", " ", path.read_text(encoding="utf-8")).strip()
        pieces = [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size - 80)]
        for piece in pieces:
            if piece.strip():
                self.chunks.append(Chunk(piece.strip(), path.name))
        self._build()
        return len(pieces)

    def _build(self) -> None:
        n = len(self.chunks) or 1
        df, counts = Counter(), []
        for c in self.chunks:
            cnt = Counter(tokens(c.text))
            counts.append(cnt)
            df.update(cnt.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        for c, cnt in zip(self.chunks, counts):
            vec = {t: (1 + math.log(v)) * self.idf[t] for t, v in cnt.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            c.vector = {t: v / norm for t, v in vec.items()}

    def retrieve(self, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        q = Counter(tokens(question))
        if not q or not self.chunks:
            return []
        qvec = {t: (1 + math.log(v)) * self.idf.get(t, 0.0) for t, v in q.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scored = [(c, sum(qvec.get(t, 0.0) * w for t, w in c.vector.items()))
                  for c in self.chunks]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(c, round(s, 4)) for c, s in scored[:k] if s > 0]

    def generate(self, question: str, hits: list[tuple[Chunk, float]]) -> str:
        """Extractive answer. Replace with an LLM call in production."""
        qterms = set(tokens(question))
        picked = []
        for chunk, score in hits[:3]:
            if hits and score < 0.5 * hits[0][1]:
                continue
            sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
            ranked = sorted(sentences, key=lambda s: len(qterms & set(tokens(s))), reverse=True)
            for s in ranked[:2]:
                if len(qterms & set(tokens(s))) >= 2 and s not in picked:
                    picked.append(s.strip())
            if len(picked) >= 3:
                break
        return " ".join(picked[:3])


class ResponseCache:
    """Thread-safe LRU cache with per-entry TTL."""

    def __init__(self, max_size: int = 128, ttl_seconds: float = 300):
        self.max_size, self.ttl = max_size, ttl_seconds
        self._store: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(question: str) -> str:
        return " ".join(question.lower().split()).strip(" ?.")

    def get(self, question: str) -> dict | None:
        with self._lock:
            entry = self._store.get(self.key(question))
            if entry and time.monotonic() - entry[0] < self.ttl:
                self._store.move_to_end(self.key(question))
                self.hits += 1
                return entry[1]
            self.misses += 1
            return None

    def put(self, question: str, value: dict) -> None:
        with self._lock:
            self._store[self.key(question)] = (time.monotonic(), value)
            self._store.move_to_end(self.key(question))
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0


class RateLimiter:
    """Per-client token bucket: `capacity` burst, refills at rate/sec."""

    def __init__(self, capacity: int = 20, refill_per_second: float = 5.0):
        self.capacity, self.refill = capacity, refill_per_second
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_id: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            tokens_left, last = self._buckets.get(client_id, (float(self.capacity), now))
            tokens_left = min(self.capacity, tokens_left + (now - last) * self.refill)
            if tokens_left >= 1:
                self._buckets[client_id] = (tokens_left - 1, now)
                return True, 0.0
            self._buckets[client_id] = (tokens_left, now)
            return False, round((1 - tokens_left) / self.refill, 3)


class Metrics:
    def __init__(self, max_samples: int = 1000):
        self.requests = self.errors = self.rate_limited = self.timeouts = 0
        self.latencies_ms: deque = deque(maxlen=max_samples)
        self._lock = threading.Lock()

    def record(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self.requests += 1
            self.errors += int(error)
            self.latencies_ms.append(latency_ms)

    def percentile(self, p: float) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1)
        return round(ordered[max(idx, 0)], 2)

    def snapshot(self, cache: ResponseCache) -> dict:
        return {"requests": self.requests, "errors": self.errors,
                "rate_limited": self.rate_limited, "timeouts": self.timeouts,
                "cache_hits": cache.hits, "cache_misses": cache.misses,
                "cache_hit_rate": cache.hit_rate,
                "latency_p50_ms": self.percentile(50),
                "latency_p95_ms": self.percentile(95)}


class RagService:
    def __init__(self, engine: RagEngine, cache: ResponseCache | None = None,
                 limiter: RateLimiter | None = None, timeout_ms: float = 2000,
                 log=lambda line: print(line, flush=True)):
        self.engine = engine
        self.cache = cache or ResponseCache()
        self.limiter = limiter or RateLimiter()
        self.metrics = Metrics()
        self.timeout_ms = timeout_ms
        self.log = log
        self._executor = ThreadPoolExecutor(max_workers=4)

    def _trace(self, trace_id: str, event: str, **fields) -> None:
        self.log(json.dumps({"trace_id": trace_id, "event": event, **fields}))

    def ask(self, question: str, client_id: str = "anonymous") -> tuple[int, dict]:
        """Return (http_status, payload)."""
        trace_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        allowed, retry_after = self.limiter.allow(client_id)
        if not allowed:
            self.metrics.rate_limited += 1
            self._trace(trace_id, "rate_limited", client=client_id)
            return 429, {"error": "rate limit exceeded", "retry_after_seconds": retry_after,
                         "trace_id": trace_id}
        cached = self.cache.get(question)
        if cached is not None:
            latency = round((time.perf_counter() - started) * 1000, 2)
            self.metrics.record(latency)
            self._trace(trace_id, "cache_hit", latency_ms=latency)
            return 200, {**cached, "cached": True, "trace_id": trace_id,
                         "latency_ms": latency}
        t0 = time.perf_counter()
        hits = self.engine.retrieve(question)
        retrieve_ms = round((time.perf_counter() - t0) * 1000, 2)
        refused = not hits or hits[0][1] < 0.08
        fallback = False
        if refused:
            answer = "I don't know — the documents don't contain enough evidence to answer that."
        else:
            future = self._executor.submit(self.engine.generate, question, hits)
            try:
                answer = future.result(timeout=self.timeout_ms / 1000)
            except FutureTimeout:
                # Deadline missed: serve the top chunk verbatim, fast,
                # rather than failing the request.
                self.metrics.timeouts += 1
                fallback = True
                answer = hits[0][0].text.split(". ")[0] + "."
                self._trace(trace_id, "generation_timeout_fallback")
        payload = {"answer": answer, "refused": refused, "cached": False,
                   "fallback": fallback, "trace_id": trace_id,
                   "citations": sorted({c.source for c, _ in hits}) if not refused else [],
                   "retrieved": [{"source": c.source, "score": s} for c, s in hits]}
        latency = round((time.perf_counter() - started) * 1000, 2)
        payload["latency_ms"] = latency
        if not refused:
            self.cache.put(question, {k: payload[k] for k in
                                      ("answer", "refused", "fallback", "citations", "retrieved")})
        self.metrics.record(latency)
        self._trace(trace_id, "ask", client=client_id, retrieve_ms=retrieve_ms,
                    latency_ms=latency, refused=refused, fallback=fallback)
        return 200, payload

    def ask_stream(self, question: str, client_id: str = "anonymous"):
        """Yield SSE-ready event dicts: token events, then a done event."""
        status, payload = self.ask(question, client_id)
        if status != 200:
            yield {"event": "error", "data": payload}
            return
        for word in payload["answer"].split(" "):
            yield {"event": "token", "data": {"token": word + " "}}
        yield {"event": "done", "data": {k: payload[k] for k in
                                         ("citations", "refused", "cached",
                                          "trace_id", "latency_ms")}}

    def health(self) -> dict:
        return {"status": "ok", "chunks_indexed": len(self.engine.chunks),
                "cache_hit_rate": self.cache.hit_rate}

    def metrics_snapshot(self) -> dict:
        return self.metrics.snapshot(self.cache)


def build_service(root: Path, **kwargs) -> RagService:
    engine = RagEngine()
    for doc in sorted((root / "data").glob("*.txt")):
        engine.add_document(doc)
    return RagService(engine, **kwargs)
