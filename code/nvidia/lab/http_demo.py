# Provenance: copied unchanged (below this header) from the author's Spark run
# directory, ~/file.transformer/runs/27b/http_demo.py (2026-10-06 11:55 CDT,
# sha256 2f5d90f7...01b5f696 before this header), for Chapter 27b §27b.3.
# Run from the repository root: .venv/bin/python code/nvidia/lab/http_demo.py
# It listens on 127.0.0.1:8274 only and writes no files.
"""Loopback JSON echo lab: no model, external requests, or GPU."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class Handler(BaseHTTPRequestHandler):
    def respond(self, code, obj, head=False):
        data=(json.dumps(obj)+'\n').encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        if not head: self.wfile.write(data)
    def do_HEAD(self): self.respond(200, {'status':'ok'}, True)
    def do_GET(self):
        if self.path == '/redirect':
            self.send_response(302); self.send_header('Location','/health'); self.end_headers(); return
        if self.path == '/auth' and self.headers.get('Authorization') != 'Basic ZGVtbzpkZW1v':
            self.respond(401, {'error':'authentication required'}); return
        self.respond(200 if self.path in ('/health','/auth') else 404,
                     {'status':'ok'} if self.path in ('/health','/auth') else {'error':'not found'})
    def do_POST(self):
        data=self.rfile.read(int(self.headers.get('Content-Length','0')))
        try: self.respond(200, {'received':json.loads(data)})
        except json.JSONDecodeError: self.respond(400, {'error':'invalid JSON'})
if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1',8274),Handler).serve_forever()
