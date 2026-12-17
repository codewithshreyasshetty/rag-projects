"""Stdlib HTTP API (no framework needed):

  GET  /health        -> {"status": "ok", ...}
  GET  /metrics       -> counts, cache hit rate, p50/p95 latency
  POST /ask           -> {"question": "..."}  (JSON answer, X-Trace-Id header)
  POST /ask/stream    -> Server-Sent Events: token events, then done

Run: python3 app/server.py [--port 8000]
In production put this behind a reverse proxy / swap in FastAPI;
the service core (service.py) is framework-agnostic.
"""
import argparse, json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from service import build_service

ROOT = Path(__file__).resolve().parent.parent


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # tracing logs replace access logs
            pass

        def _send_json(self, status, payload, headers=None):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, service.health())
            elif self.path == "/metrics":
                self._send_json(200, service.metrics_snapshot())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/ask", "/ask/stream"):
                return self._send_json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                question = str(body["question"]).strip()
                if not question:
                    raise ValueError("empty question")
            except Exception:
                return self._send_json(400, {"error": "body must be JSON with a non-empty 'question'"})
            client = self.headers.get("X-Client-Id", self.client_address[0])
            if self.path == "/ask":
                status, payload = service.ask(question, client)
                headers = {"X-Trace-Id": payload.get("trace_id", ""),
                           "X-Cache": "hit" if payload.get("cached") else "miss"}
                if status == 429:
                    headers["Retry-After"] = str(payload["retry_after_seconds"])
                self._send_json(status, payload, headers)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for event in service.ask_stream(question, client):
                    chunk = f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"
                    self.wfile.write(chunk.encode())
                    self.wfile.flush()  # stream each event as it is produced

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    service = build_service(ROOT)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(service))
    print(f"RAG API on http://localhost:{args.port}  (GET /health, POST /ask)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
