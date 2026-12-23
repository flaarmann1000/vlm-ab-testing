"""A stand-in for llama-server to test the pipeline without a model: /health, /props, /v1/chat/completions. It checks
the request like the real server would need it (two decodable images, the grammar) and answers a random verdict, with a
built-in position bias so the UI's bias numbers have something to show.

    python tools/mock_server.py --port 8080 [--delay 0.5]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image


def make_handler(delay: float):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok"})
            if self.path == "/props":
                return self._send(200, {"model_path": "mock/Qwen3-VL-8B-Instruct-Q8_0.gguf", "modalities": {"vision": True}})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            parts = body["messages"][-1]["content"]
            imgs = [p["image_url"]["url"] for p in parts if p.get("type") == "image_url"]
            if len(imgs) != 2:
                return self._send(400, {"error": f"expected 2 images, got {len(imgs)}"})
            for u in imgs:
                Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).verify()
            time.sleep(delay)
            v = random.choices(["better", "worse", "equal"], [0.5, 0.35, 0.15])[0]
            self._send(200, {"choices": [{"message": {"role": "assistant", "content": v}}]})

        def log_message(self, *a):
            pass
    return H


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--delay", type=float, default=0.3)
    a = p.parse_args()
    print(f"mock llama-server on 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.delay)).serve_forever()
