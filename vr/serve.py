"""
Простой сервер для виртуального цеха.
  python vr/serve.py         -> http://localhost:8000
Отдаёт статические файлы и REST-эндпоинт GET /api/state
(тот же state.json, который формирует src/export_vr.py).
"""
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = HERE / "data" / "state.json"


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] == "/api/state":
            if not STATE.exists():
                self.send_error(404, "state.json не найден, запустите python run_all.py")
                return
            with open(STATE, encoding="utf-8") as fh:
                body = json.dumps(json.load(fh), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(HERE)))
    print(f"Виртуальный цех: http://localhost:{port}")
    srv.serve_forever()
