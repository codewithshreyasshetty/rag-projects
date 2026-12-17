"""Zero-dependency web UI + JSON API. Run: python3 app/server.py -> http://localhost:8000"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from rag import RagIndex

ROOT = Path(__file__).resolve().parent.parent
index = RagIndex()
for doc in sorted((ROOT / "data").glob("*")):
    if doc.suffix.lower() in {".txt", ".md"}:
        index.add_document(doc)

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Document Q&A with Citations</title>
<style>body{font-family:system-ui;max-width:760px;margin:40px auto;padding:0 16px;line-height:1.6}
input{width:75%;padding:10px}button{padding:10px 16px}.cite{color:#555;font-size:14px}
.chunk{background:#f4f4f8;border-radius:10px;padding:10px 14px;margin:8px 0;font-size:14px}</style>
<h1>📄 Document Q&amp;A with Citations</h1>
<p>Answers come only from the documents. Weak evidence = “I don't know”.</p>
<input id=q placeholder="Ask a question about the documents…"><button onclick=ask()>Ask</button>
<div id=out></div>
<script>
async function ask(){const q=document.getElementById('q').value;
const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
const d=await r.json();
document.getElementById('out').innerHTML='<p>'+d.answer+'</p>'+
(d.citations.length?'<p class=cite>Sources: '+d.citations.map(c=>c.source+' p.'+c.page).join(', ')+'</p>':'')+
'<p class=cite>'+d.latency_ms+' ms</p>'+
d.retrieved.map(c=>'<div class=chunk><b>'+c.source+' p.'+c.page+'</b> · score '+c.score+'<br>'+c.text+'</div>').join('');}
</script>"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = PAGE.encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        body = json.dumps(index.answer(data.get("question", ""))).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

if __name__ == "__main__":
    print(f"Indexed {len(index.chunks)} chunks. Open http://localhost:8000")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
