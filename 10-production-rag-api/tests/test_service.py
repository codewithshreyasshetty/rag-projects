import json, sys, threading, time, unittest, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from service import RateLimiter, ResponseCache, build_service
from server import make_handler
import gate

ROOT = Path(__file__).resolve().parent.parent
Q = "How much does the Pro plan cost per month?"

def fresh_service(**kw):
    kw.setdefault("log", lambda line: None)
    return build_service(ROOT, **kw)

class TestServiceCore(unittest.TestCase):
    def test_answer_with_citation_and_trace(self):
        status, p = fresh_service().ask(Q)
        self.assertEqual(status, 200)
        self.assertIn("999 rupees", p["answer"])
        self.assertIn("product-docs.txt", p["citations"])
        self.assertTrue(p["trace_id"])

    def test_refusal_when_no_evidence(self):
        _, p = fresh_service().ask("What is the capital of France?")
        self.assertTrue(p["refused"])
        self.assertEqual(p["citations"], [])

    def test_cache_hit_second_time(self):
        s = fresh_service()
        _, first = s.ask(Q)
        _, second = s.ask(Q.upper().replace("?", ""))  # normalised key
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(first["answer"], second["answer"])
        self.assertGreater(s.cache.hit_rate, 0)

    def test_cache_ttl_expiry_and_lru(self):
        cache = ResponseCache(max_size=2, ttl_seconds=0.05)
        cache.put("a", {"x": 1}); cache.put("b", {"x": 2}); cache.put("c", {"x": 3})
        self.assertIsNone(cache.get("a"))       # evicted (LRU)
        self.assertIsNotNone(cache.get("c"))
        time.sleep(0.06)
        self.assertIsNone(cache.get("c"))       # expired (TTL)

    def test_rate_limiter_blocks_burst(self):
        s = fresh_service(limiter=RateLimiter(capacity=3, refill_per_second=0.01))
        statuses = [s.ask(Q, client_id="burst")[0] for _ in range(5)]
        self.assertEqual(statuses[:3], [200, 200, 200])
        self.assertEqual(statuses[3:], [429, 429])
        self.assertEqual(s.metrics_snapshot()["rate_limited"], 2)
        # A different client is unaffected.
        self.assertEqual(s.ask(Q, client_id="other")[0], 200)

    def test_timeout_falls_back_instead_of_failing(self):
        s = fresh_service(timeout_ms=10)
        s.engine.generate = lambda q, hits: (time.sleep(0.5), "too late")[1]
        status, p = s.ask(Q)
        self.assertEqual(status, 200)
        self.assertTrue(p["fallback"])
        self.assertTrue(p["answer"])            # extractive fallback text
        self.assertEqual(s.metrics_snapshot()["timeouts"], 1)

    def test_streaming_yields_tokens_then_done(self):
        events = list(fresh_service().ask_stream(Q))
        self.assertTrue(all(e["event"] == "token" for e in events[:-1]))
        self.assertEqual(events[-1]["event"], "done")
        streamed = "".join(e["data"]["token"] for e in events[:-1]).strip()
        self.assertIn("999 rupees", streamed)
        self.assertIn("product-docs.txt", events[-1]["data"]["citations"])

    def test_metrics_p95_and_counts(self):
        s = fresh_service(limiter=RateLimiter(capacity=1000, refill_per_second=1000))
        for _ in range(20):
            s.ask(Q)
        m = s.metrics_snapshot()
        self.assertEqual(m["requests"], 20)
        self.assertEqual(m["errors"], 0)
        self.assertGreaterEqual(m["latency_p95_ms"], m["latency_p50_ms"])
        self.assertAlmostEqual(m["cache_hit_rate"], 19 / 20, places=3)

    def test_tracing_logs_are_structured(self):
        lines = []
        s = fresh_service(log=lines.append)
        s.ask(Q)
        entry = json.loads(lines[-1])
        self.assertEqual(entry["event"], "ask")
        self.assertIn("trace_id", entry)
        self.assertIn("retrieve_ms", entry)

    def test_eval_gate_thresholds(self):
        good = {"accuracy": 1.0, "refusal_correct": 1, "latency_p95_ms": 5, "errors": 0}
        bad = {"accuracy": 0.5, "refusal_correct": 0, "latency_p95_ms": 900, "errors": 2}
        self.assertEqual(gate.check(good), [])
        self.assertEqual(len(gate.check(bad)), 4)

class TestHttpApi(unittest.TestCase):
    """Localhost-only integration tests on an ephemeral port."""
    @classmethod
    def setUpClass(cls):
        service = fresh_service(limiter=RateLimiter(capacity=1000, refill_per_second=1000))
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as r:
            return r.status, json.loads(r.read())

    def _post(self, path, payload):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.headers, r.read().decode()

    def test_health_and_metrics(self):
        status, health = self._get("/health")
        self.assertEqual((status, health["status"]), (200, "ok"))
        self.assertGreater(health["chunks_indexed"], 0)
        status, metrics = self._get("/metrics")
        self.assertEqual(status, 200)
        self.assertIn("latency_p95_ms", metrics)
        self.assertIn("cache_hit_rate", metrics)

    def test_ask_endpoint_and_cache_header(self):
        status, headers, body = self._post("/ask", {"question": Q})
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("X-Trace-Id"))
        self.assertIn("999 rupees", json.loads(body)["answer"])
        _, headers2, _ = self._post("/ask", {"question": Q})
        self.assertEqual(headers2.get("X-Cache"), "hit")

    def test_stream_endpoint_is_sse(self):
        status, headers, body = self._post("/ask/stream", {"question": Q})
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type"))
        self.assertIn("event: token", body)
        self.assertIn("event: done", body)
        self.assertIn("999", body)

    def test_bad_request_and_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/ask", {"nope": 1})
        self.assertEqual(ctx.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/nope")
        self.assertEqual(ctx.exception.code, 404)

if __name__ == "__main__":
    unittest.main()
