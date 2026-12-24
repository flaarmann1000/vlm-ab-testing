"""A stand-in for llama-server to test the pipeline without a model: /health, /props, /v1/chat/completions. It checks
the request like the real server would need it (decodable images) and answers a random verdict with a built-in position
bias (the first prediction is called worse more often), in the requested form: one word or reasoning + "Verdict: <word>"
(when the grammar asks for it): the name of the better prediction (A / B or 1 / 2) or equal, with OpenAI-style
logprobs / top_logprobs when asked.

    python tools/mock_server.py --port 8090 [--delay 0.3]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

WORDS = ("better", "worse", "equal")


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
            imgs = [p["image_url"]["url"] for p in body["messages"][-1]["content"] if p.get("type") == "image_url"]
            if len(imgs) not in (1, 2):
                return self._send(400, {"error": f"expected 1 or 2 images, got {len(imgs)}"})
            for u in imgs:
                Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).verify()
            time.sleep(delay)
            raw = [random.random() * w for w in (0.6, 1.4, 0.4)]         # position bias: 'worse' favoured
            p = {w: r / sum(raw) for w, r in zip(WORDS, raw)}
            word = max(p, key=p.get)
            gr = body.get("grammar") or ""
            reason = "Verdict" in gr
            # the answer names the better prediction: "A" / "B" (layout pair) or "1" / "2" (layout separate), or equal --
            # from the grammar, without one from the question ("Prediction 1" in the text: separate)
            text = " ".join(x.get("text", "") for x in body["messages"][-1]["content"])
            sep = '"1"' in gr if gr else "Prediction 1" in text
            names = dict(zip(WORDS, ("1", "2", "equal") if sep else ("A", "B", "equal")))
            # one token each, as in Qwen3; the probabilities also list a lowercase variant and an unrelated token
            head = ["The left one has more fragmented vessels.", "\n", "Verdict", ":", " "] if reason else []
            pieces = head + [names[word]]
            toks = [dict(token=t, logprob=0.0, top_logprobs=[]) for t in pieces]
            toks[len(head)] = dict(token=names[word], logprob=math.log(p[word]),
                                   top_logprobs=[dict(token=names[w], logprob=math.log(p[w] * 0.9)) for w in WORDS]
                                   + [dict(token=names[w].lower() if w != "equal" else "Equal", logprob=math.log(p[w] * 0.1)) for w in WORDS]
                                   + [dict(token="The", logprob=-9.0)])
            msg = {"role": "assistant", "content": "".join(pieces)}
            ch = {"message": msg, **({"logprobs": {"content": toks}} if body.get("logprobs") else {})}
            self._send(200, {"choices": [ch]})

        def log_message(self, *a):
            pass
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--delay", type=float, default=0.3)
    a = ap.parse_args()
    print(f"mock llama-server on 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.delay)).serve_forever()
