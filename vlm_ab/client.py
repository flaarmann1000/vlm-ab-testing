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
# The answer is the NAME of the better prediction (A / B, or 1 / 2) or "equal" -- with or without reasoning first:
# - symmetric: the question does not single out the first one ("is the first better?" invites a yes)
# - one token each in Qwen3 (A, B, 1, 2, equal), so their probabilities can be read at a single position
#   ('worse' was 'w' + 'orse'); after a comparison in words, "better" was read as "there is a better one"
# llama.cpp GBNF: the answer alone, or (reason) one line of reasoning, then "Verdict: " and the answer.
def grammar(labels: tuple[str, str], reason: bool = False) -> str:
    ans = '("' + labels[0] + '" | "' + labels[1] + '" | "equal")'
    return 'root ::= ' + ('[^\\n]+ "\\n' + MARK + ' " ' if reason else '') + ans


def vocab(labels: tuple[str, str] | None) -> dict:
    """answer -> verdict about the first prediction: first name -> better, second name -> worse, equal -> equal"""
    if not labels:
        raise ValueError("the names of the two predictions are needed (labels)")
    return {labels[0].lower(): "better", labels[1].lower(): "worse", "equal": "equal"}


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
        prediction: better | worse | equal | invalid (never guessed); the model names the better one (labels: the names
        of the first / second prediction, e.g. ("A", "B")) or says equal, and that is mapped back. probs (probs=True): the
        model's probabilities of the three answers at the verdict position, renormalised, + 'mass' (their share before
        renormalising), or None when none of them was among the top candidates; top (probs=True): those candidates."""
        content = [dict(type="text", text=p) if isinstance(p, str) else dict(type="image_url", image_url=dict(url=image_url(p)))
                   for p in parts]
        body = dict(messages=[dict(role="system", content=system), dict(role="user", content=content)],
                    temperature=0.0, max_tokens=400 if reason else 8, stream=False)
        if self.grammar:
            body["grammar"] = grammar(labels, reason)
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
        p = top = None
        if probs:
            toks = (ch.get("logprobs") or {}).get("content")
            if not toks:
                raise RuntimeError("llama-server returned no logprobs (needs a build with OpenAI-style logprobs / top_logprobs)")
            top = candidates(toks, reason)
            p = verdict_probs(top, reason, labels)
        return dict(verdict=parse(raw, reason, labels), raw=raw, probs=p, seconds=round(time.time() - t0, 2),
                    **({"top": top} if probs else {}))


def parse(raw: str, reason: bool = False, labels: tuple[str, str] | None = None) -> str:
    """The verdict about the first prediction: the answer -- a name or equal -- at the start of the reply or (reason)
    after the last 'Verdict:'; 'invalid' if there is none (never guessed)."""
    voc = vocab(labels)
    if reason:
        i = raw.lower().rfind(MARK.lower())
        if i < 0:
            return "invalid"
        raw = raw[i + len(MARK):]
    words = raw.strip().split()
    ans = re.sub(r"[^A-Za-z0-9]+$", "", words[0]) if words else ""
    return voc.get(ans.lower(), "invalid")


def answer_pos(toks: list[dict], reason: bool) -> int | None:
    """The index of the token where the answer starts: the first token, or (reason) the one after 'Verdict:'; a lone
    space token before the answer is skipped. None if there is no such token."""
    pos = 0
    if reason:
        text, pos = "", None
        for i, t in enumerate(toks):
            if text.rstrip().endswith(MARK):
                pos = i; break
            text += t["token"]
        if pos is None:
            return None
    while pos < len(toks) and not toks[pos]["token"].strip():
        pos += 1
    return pos if pos < len(toks) else None


def candidates(toks: list[dict], reason: bool) -> list[list] | None:
    """The top candidates at the answer position as [[token, logprob], ...] (stored with every probs call, so the
    probabilities can be recomputed from the judgements alone), or None."""
    pos = answer_pos(toks, reason)
    if pos is None:
        return None
    return [[c["token"], c["logprob"]] for c in toks[pos].get("top_logprobs") or []]


def answer_of(token: str, voc: dict) -> str | None:
    """The verdict a candidate token stands for, case-insensitive: the answer it equals, the one answer it is a prefix
    of (the tokenizer splits words: Qwen3 has 'worse' = 'w' + 'orse', 'Worse' = 'W' + 'orse', so the first token of an
    answer can be a single letter; with better / worse / equal or A / B / equal every first letter is unambiguous), or
    the word answer it starts with. None for anything else."""
    w = token.strip().lower()
    if not w:
        return None
    if w in voc:
        return voc[w]
    pre = [ans for ans in voc if ans.startswith(w)]
    if len(pre) == 1:
        return voc[pre[0]]
    for ans, v in voc.items():
        if len(ans) > 1 and w.startswith(ans):
            return v
    return None


def verdict_probs(cands: list[list] | None, reason: bool, labels: tuple[str, str] | None = None) -> dict | None:
    """The top candidates at the answer position (see candidates) -> the probabilities of the three answers, as better /
    worse / equal about the first prediction (see answer_of for which candidate counts for which answer)."""
    if not cands:
        return None
    voc = vocab(labels)
    mass = {v: 0.0 for v in VERDICTS}
    for tok, lp in cands:
        v = answer_of(tok, voc)
        if v is not None:
            mass[v] += math.exp(lp)
    if sum(mass.values()) <= 0:
        return None
    # an answer that is not among the top candidates gets the smallest listed probability (an upper bound of its own):
    # the log-odds stay finite and on the cautious side
    floor = min(math.exp(lp) for _, lp in cands)
    floored = [v for v in VERDICTS if mass[v] == 0.0]
    for v in floored:
        mass[v] = floor
    tot = sum(mass.values())
    return {**{v: mass[v] / tot for v in VERDICTS}, "mass": tot, "logodds": math.log(mass["better"]) - math.log(mass["worse"]),
            "floored": floored}
