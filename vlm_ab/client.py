"""llama-server (OpenAI-compatible /v1/chat/completions) with a vision model, e.g. Qwen3-VL-8B-Instruct-GGUF:Q8_0 started
with its --mmproj. Standard library only."""
from __future__ import annotations

import base64
import io
import json
import math
import re
import time
import urllib.error
import urllib.request

VERDICTS = ("better", "worse", "equal")
MARK = "Verdict:"
# llama.cpp GBNF: the reply is one of the three words, or (reason) one line of reasoning, then "Verdict: " and the NAME of
# the better prediction or "equal" -- after a comparison in words, "better" is read as "there is a better one" (it came
# out whichever prediction the reasoning favoured), a name is unambiguous
GRAMMAR_WORD = 'root ::= "better" | "worse" | "equal"'


def grammar_reason(labels: tuple[str, str]) -> str:
    return 'root ::= [^\\n]+ "\\n' + MARK + ' " ("' + labels[0] + '" | "' + labels[1] + '" | "equal")'


def vocab(reason: bool, labels: tuple[str, str] | None) -> dict:
    """answer word -> verdict about the first prediction: better / worse / equal, or (reason) first name / second name / equal"""
    if reason:
        if not labels:
            raise ValueError("reason: the names of the two predictions are needed (labels)")
        return {labels[0].lower(): "better", labels[1].lower(): "worse", "equal": "equal"}
    return {v: v for v in VERDICTS}


def image_url(im) -> str:
    buf = io.BytesIO(); im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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

    def ask(self, system: str, parts: list, reason: bool = False, probs: bool = False, labels: tuple[str, str] | None = None) -> dict:
        """parts: text strings and PIL images, in order -> dict(verdict, raw, probs, seconds). verdict about the first
        prediction: better | worse | equal | invalid (never guessed); with reason the model names the better one (labels:
        the names of the first / second prediction, e.g. ("A", "B")) and that is mapped back. probs (probs=True): the
        model's probabilities of the three answers at the verdict position, renormalised, + 'mass' (their share before
        renormalising), or None when none of them was among the top candidates."""
        content = [dict(type="text", text=p) if isinstance(p, str) else dict(type="image_url", image_url=dict(url=image_url(p)))
                   for p in parts]
        body = dict(messages=[dict(role="system", content=system), dict(role="user", content=content)],
                    temperature=0.0, max_tokens=400 if reason else 8, stream=False)
        if self.grammar:
            body["grammar"] = grammar_reason(labels) if reason else GRAMMAR_WORD
        if probs:
            body.update(logprobs=True, top_logprobs=20)               # pre-grammar probabilities (llama-server default)
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"llama-server: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e
        ch = out["choices"][0]
        raw = (ch["message"].get("content") or "").strip()
        p = None
        if probs:
            toks = (ch.get("logprobs") or {}).get("content")
            if not toks:
                raise RuntimeError("llama-server returned no logprobs (needs a build with OpenAI-style logprobs / top_logprobs)")
            p = verdict_probs(toks, reason, labels)
        return dict(verdict=parse(raw, reason, labels), raw=raw, probs=p, seconds=round(time.time() - t0, 2))


def parse(raw: str, reason: bool = False, labels: tuple[str, str] | None = None) -> str:
    """The verdict about the first prediction: (reason) the answer after the last 'Verdict:' -- a name or equal -- else
    the first of the three words; 'invalid' if there is none."""
    voc = vocab(reason, labels)
    if reason:
        i = raw.lower().rfind(MARK.lower())
        if i < 0:
            return "invalid"
        ans = re.sub(r"[^A-Za-z0-9]+$", "", raw[i + len(MARK):].strip().split()[0] if raw[i + len(MARK):].strip() else "")
        return voc.get(ans.lower(), "invalid")
    m = re.search(r"\b(better|worse|equal)\b", raw.lower())
    return m.group(1) if m else "invalid"


def verdict_probs(toks: list[dict], reason: bool, labels: tuple[str, str] | None = None) -> dict | None:
    """The token where the answer starts (the first token, or the one after 'Verdict:') -> the probabilities of the three
    answers among its top candidates, as better / worse / equal about the first prediction. A candidate counts for an
    answer it equals (names like A / 1) or starts (words, >= 2 letters), case-insensitive."""
    voc = vocab(reason, labels)
    pos = 0
    if reason:
        text, pos = "", None
        for i, t in enumerate(toks):
            if text.rstrip().endswith(MARK):
                pos = i; break
            text += t["token"]
        if pos is None:
            return None
    while pos < len(toks) and not toks[pos]["token"].strip():         # a lone space token before the answer
        pos += 1
    if pos >= len(toks):
        return None
    mass = {v: 0.0 for v in VERDICTS}
    for c in toks[pos].get("top_logprobs") or []:
        w = c["token"].strip().lower()
        if not w:
            continue
        for ans, v in voc.items():
            if w == ans or (len(ans) > 1 and len(w) >= 2 and (ans.startswith(w) or w.startswith(ans))):
                mass[v] += math.exp(c["logprob"]); break
    if sum(mass.values()) <= 0:
        return None
    # an answer that is not among the top candidates gets the smallest listed probability (an upper bound of its own):
    # the log-odds stay finite and on the cautious side
    floor = min(math.exp(c["logprob"]) for c in toks[pos]["top_logprobs"])
    floored = [v for v in VERDICTS if mass[v] == 0.0]
    for v in floored:
        mass[v] = floor
    tot = sum(mass.values())
    return {**{v: mass[v] / tot for v in VERDICTS}, "mass": tot, "logodds": math.log(mass["better"]) - math.log(mass["worse"]),
            "floored": floored}
