#!/usr/bin/env python3
"""Serve the built slides (dist/) locally; unknown paths fall back to index.html (Slidev SPA routing).
Paths under /en/ fall back to en/index.html (the English deck, built with `just build-en`).
Usage: python3 scripts/serve.py [port]   → http://localhost:4317
"""
import http.server
import os
import sys
from pathlib import Path

DIST = Path(__file__).resolve().parent.parent / "dist"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 4317


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(DIST), **kw)

    def send_head(self):
        p = self.translate_path(self.path)
        if not os.path.exists(p):
            self.path = "/en/index.html" if self.path.startswith("/en/") else "/index.html"
        return super().send_head()

    def log_message(self, *a):
        pass


H.extensions_map.update({".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"})
print(f"http://localhost:{PORT}  (Ctrl+C to stop)")
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
