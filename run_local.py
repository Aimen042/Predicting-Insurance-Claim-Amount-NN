"""Run the Vercel app on your own computer (no Vercel account needed).

    python run_local.py        ->  open http://localhost:8000

Serves vercel_app/index.html and sends POST /api/predict to the same
handler Vercel uses, so what works here works after deployment.
"""
import os
import sys
from http.server import HTTPServer

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vercel_app")
sys.path.insert(0, os.path.join(APP_DIR, "api"))
from predict import handler as ApiHandler  # noqa: E402


class LocalHandler(ApiHandler):
    def do_GET(self):
        if self.path.startswith("/api/predict"):
            return super().do_GET()
        with open(os.path.join(APP_DIR, "index.html"), "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.startswith("/api/predict"):
            return super().do_POST()
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"App running at http://localhost:{port}  (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), LocalHandler).serve_forever()
