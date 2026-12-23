"""llama-server (OpenAI-compatible /v1/chat/completions) with a vision model, e.g. Qwen3-VL-8B-Instruct-GGUF:Q8_0 started
with its --mmproj. Standard library only."""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request

VERDICTS = ("better", "worse", "equal")
GRAMMAR = 'root ::= "better" | "worse" | "equal"'                 # llama.cpp GBNF: the reply can only be one of the three


class Server:
    def __init__(self, url: str = "http://127.0.0.1:8080", timeout: float = 600.0, grammar: bool = True):
        self.url, self.timeout, self.grammar = url.rstrip("/"), timeout, grammar

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.loads(r.read().decode())

    def check(self) -> dict:
        """Raises unless the server is up and (where /props says so) has vision; -> /props (or {})."""
        try:
            h = self._get("/health")
        except (urllib.error.URLError, OSError) as e:
            raise ConnectionError(f"no llama-server at {self.url} ({e})") from e
        if h.get("status") not in (None, "ok"):
            raise ConnectionError(f"llama-server at {self.url} is not ready: {h}")
        try:
            props = self._get("/props")
        except (urllib.error.URLError, OSError):
            return {}
        if (props.get("modalities") or {}).get("vision") is False:
            raise RuntimeError(f"llama-server at {self.url} has no vision (start it with the model's --mmproj)")
        return props

    def judge(self, system: str, question: str, img1, img2, max_tokens: int = 8) -> tuple[str, str, float]:
        """Two PIL images -> (verdict better | worse | equal | invalid, raw reply, seconds). 'better' = image 1 is better."""
        def url(im):
            buf = io.BytesIO(); im.save(buf, "PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        body = dict(messages=[dict(role="system", content=system),
                              dict(role="user", content=[dict(type="text", text="Prediction 1:"),
                                                         dict(type="image_url", image_url=dict(url=url(img1))),
                                                         dict(type="text", text="Prediction 2:"),
                                                         dict(type="image_url", image_url=dict(url=url(img2))),
                                                         dict(type="text", text=question)])],
                    temperature=0.0, max_tokens=max_tokens, stream=False)
        if self.grammar:
            body["grammar"] = GRAMMAR
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"llama-server: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e
        raw = (out["choices"][0]["message"].get("content") or "").strip()
        return parse(raw), raw, time.time() - t0


def parse(raw: str) -> str:
    """The first of better / worse / equal in the reply; 'invalid' if none (never guessed)."""
    low = raw.lower()
    hits = sorted((low.find(v), v) for v in VERDICTS if v in low)
    return hits[0][1] if hits else "invalid"
