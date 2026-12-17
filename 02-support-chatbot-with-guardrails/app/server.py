"""Tiny stdlib web UI + JSON API. Run: python3 app/server.py -> http://localhost:8001"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chatbot import SupportChatbot

bot = SupportChatbot.from_file(Path(__file__).resolve().parent.parent / "data" / "help-centre.json")
PAGE = """<!doctype html><title>Support Chatbot</title>
<h1>Support Chatbot with Guardrails</h1>
<input id=q size=60 placeholder="Ask about billing, shipping, accounts...">
<button onclick=ask()>Ask</button><pre id=out></pre>
<script>async function ask(){const r=await fetch('/ask',{method:'POST',
headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q.value})});
out.textContent=JSON.stringify(await r.json(),null,2)}</script>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = PAGE.encode()
        self.send_response(200); self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        question = json.loads(self.rfile.read(length) or b"{}").get("question", "")
        body = json.dumps(bot.ask(question)).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("http://localhost:8001")
    HTTPServer(("localhost", 8001), Handler).serve_forever()
