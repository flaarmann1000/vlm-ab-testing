"""Automated A/B judging of a saftview A/B export with a vision LLM on llama-server.

Per group (data version x sample) N pairs of items are drawn, balanced so every item appears about equally often; every
pair is judged in both orders (Prediction 1 = a, then = b). The judge answers better / worse / equal for Prediction 1.
Combined: both orders agree -> that verdict; they disagree -> equal (the position decided it, not the images).

    data/ab_results/<export>/<run>/run.json          settings of the run (a different prompt / scale / model needs a new --run)
    data/ab_results/<export>/<run>/plan.json         the pairs per group (growing N keeps the pairs judged so far)
    data/ab_results/<export>/<run>/judgements.jsonl  one line per call: pair, order, verdict, raw reply, seconds
    data/ab_results/<export>/<run>/votes.csv         combined votes in the viewer's import format (a, b, winner, rater, time, comment)

Resumable: a rerun skips every (pair, order) already in judgements.jsonl.

    python -m vlm_ab.judge data/ab_tests/ab_261223-104516 --pairs-per-group 30
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from .client import Server
from .exports import RESULTS, Export, load

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
WINNER = {"better": "A", "worse": "B", "equal": "tie"}             # verdict of the order a-b -> viewer winner


def prompts() -> tuple[str, str]:
    return (PROMPTS / "system.md").read_text(encoding="utf-8").strip(), (PROMPTS / "question.md").read_text(encoding="utf-8").strip()


# ------------------------------------------------------------------------------------------------- images
def compose(paths: dict[str, Path], scale: int = 2, gap: int = 6) -> Image.Image:
    """One image per prediction: the top view (xy) above the two side views (xz, yz), scaled up by an integer factor
    (nearest: no smoothing of thin vessels); the vision encoder sees small panels as few tokens."""
    ims = [Image.open(paths[v]).convert("RGB") for v in ("xy", "xz", "yz")]
    if scale != 1:
        ims = [im.resize((im.width * scale, im.height * scale), Image.NEAREST) for im in ims]
    w = max(im.width for im in ims); h = sum(im.height for im in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (w, h), (255, 255, 255)); y = 0
    for im in ims:
        out.paste(im, (0, y)); y += im.height + gap
    return out


# ------------------------------------------------------------------------------------------------- plan
def plan_pairs(items: list[str], n: int, have: list[list[str]], rng: random.Random) -> list[list[str]]:
    """have + new pairs up to n (capped at all pairs): each new pair joins the two items with the fewest pairs so far."""
    pairs = [list(p) for p in have]
    used = {frozenset(p) for p in pairs}
    cnt = {i: 0 for i in items}
    for a, b in pairs:
        cnt[a] += 1; cnt[b] += 1
    free = [p for p in itertools.combinations(items, 2) if frozenset(p) not in used]
    rng.shuffle(free)
    while len(pairs) < n and free:
        k = min(range(len(free)), key=lambda j: cnt[free[j][0]] + cnt[free[j][1]])
        a, b = free.pop(k)
        pairs.append([a, b]); cnt[a] += 1; cnt[b] += 1
    return pairs


class Run:
    """One judging run of an export: settings, plan, judgements; thread-safe appends."""

    def __init__(self, export: Export, run: str = "default", base: Path = RESULTS):
        self.export, self.dir = export, Path(base) / export.name / run
        self.lock = threading.Lock()

    # -- files
    def load_judgements(self) -> list[dict]:
        p = self.dir / "judgements.jsonl"
        if not p.exists():
            return []
        out = []
        for i, line in enumerate(open(p, encoding="utf-8")):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:                    # a crash mid-write: say where, do not drop it silently
                    raise ValueError(f"{p} line {i + 1} is not JSON ({e}) -- remove it and rerun") from e
        return out

    def load_plan(self) -> dict:
        p = self.dir / "plan.json"
        return json.load(open(p, encoding="utf-8")) if p.exists() else {}

    def settings(self) -> dict | None:
        p = self.dir / "run.json"
        return json.load(open(p, encoding="utf-8")) if p.exists() else None

    def prepare(self, n: int, settings: dict, seed: int = 0) -> dict:
        """Check the settings against the run's, extend the plan to n pairs per group -> plan."""
        self.dir.mkdir(parents=True, exist_ok=True)
        old = self.settings()
        if old is not None and old != settings:
            diff = {k: (old.get(k), settings.get(k)) for k in set(old) | set(settings) if old.get(k) != settings.get(k)}
            raise ValueError(f"run {self.dir.name!r} was made with other settings {diff} -- use another --run name")
        json.dump(settings, open(self.dir / "run.json", "w", encoding="utf-8"), indent=1)
        plan = self.load_plan()
        for gid, g in self.export.groups.items():
            plan[gid] = plan_pairs(g.items, n, plan.get(gid, []), random.Random(f"{seed}:{gid}"))
        json.dump(plan, open(self.dir / "plan.json", "w", encoding="utf-8"), indent=1)
        return plan

    def tasks(self, plan: dict) -> list[tuple[str, str, str]]:
        """[(group, first, second)] still to judge: both orders of every pair, round-robin over the groups (early results
        cover every group)."""
        done = {(j["group"], j["first"], j["second"]) for j in self.load_judgements()}
        per = [[(gid, x, y) for a, b in pairs for x, y in ((a, b), (b, a))] for gid, pairs in sorted(plan.items())]
        order = [t for rnd in itertools.zip_longest(*per) for t in rnd if t is not None]
        return [t for t in order if t not in done]

    def append(self, rec: dict):
        with self.lock:
            with open(self.dir / "judgements.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    # -- results
    def votes(self, judgements: list[dict] | None = None, rater: str = "vlm") -> pd.DataFrame:
        """Pairs with both orders judged (valid) -> viewer votes; a-b as planned."""
        js = self.load_judgements() if judgements is None else judgements
        by = {(j["group"], j["first"], j["second"]): j for j in js}
        rows = []
        for gid, pairs in sorted(self.load_plan().items()):
            for a, b in pairs:
                j1, j2 = by.get((gid, a, b)), by.get((gid, b, a))
                if not j1 or not j2 or "invalid" in (j1["verdict"], j2["verdict"]):
                    continue
                w1 = WINNER[j1["verdict"]]
                w2 = {"A": "B", "B": "A", "tie": "tie"}[WINNER[j2["verdict"]]]   # b first: better = b wins
                rows.append(dict(a=a, b=b, winner=w1 if w1 == w2 else "tie", rater=rater, group=gid,
                                 time=max(j1["time"], j2["time"]),
                                 comment=f"1={a}: {j1['verdict']}; 1={b}: {j2['verdict']}" + ("" if w1 == w2 else " (orders disagree)")))
        return pd.DataFrame(rows, columns=["a", "b", "winner", "rater", "group", "time", "comment"])

    def write_votes(self, rater: str) -> Path:
        p = self.dir / "votes.csv"
        self.votes(rater=rater).drop(columns="group").to_csv(p, index=False)
        return p


def settings_of(server: Server, props: dict, scale: int, system: str, question: str) -> dict:
    model = props.get("model_path") or (props.get("default_generation_settings") or {}).get("model") or "?"
    return dict(server=server.url, model=Path(str(model)).name, scale=scale, grammar=server.grammar,
                prompt=hashlib.sha1((system + "\n---\n" + question).encode()).hexdigest()[:12])


def run_all(run: Run, server: Server, tasks, scale: int, concurrency: int = 1, stop: threading.Event | None = None,
            on_result=None) -> int:
    """Judge the tasks (resumable); -> number judged. stop: set it to end after the calls in flight."""
    system, question = prompts()
    ex = run.export

    def one(t):
        if stop is not None and stop.is_set():
            return None
        gid, first, second = t
        g = ex.groups[gid]
        verdict, raw, sec = server.judge(system, question, compose(g.images[first], scale), compose(g.images[second], scale))
        rec = dict(group=gid, first=first, second=second, verdict=verdict, raw=raw, seconds=round(sec, 2),
                   time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        run.append(rec)
        if on_result:
            on_result(rec)
        return rec

    n = 0
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for rec in pool.map(one, tasks):
            n += rec is not None
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", help="an export folder data/ab_tests/ab_<time> (with manifest.json)")
    p.add_argument("--pairs-per-group", type=int, default=30, help="pairs per data version x sample (each judged twice)")
    p.add_argument("--run", default="default", help="results subfolder; other prompt / scale / model -> another name")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--scale", type=int, default=2, help="integer upscaling of the panels before they go to the model")
    p.add_argument("--concurrency", type=int, default=1, help="parallel requests (llama-server -np slots)")
    p.add_argument("--no-grammar", action="store_true", help="do not constrain the reply to better / worse / equal")
    p.add_argument("--rater", default="qwen3-vl-8b", help="the rater name in votes.csv (the user of the votes in the viewer)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ex = load(a.export)
    server = Server(a.server, grammar=not a.no_grammar)
    props = server.check()
    system, question = prompts()
    run = Run(ex, a.run)
    plan = run.prepare(a.pairs_per_group, settings_of(server, props, a.scale, system, question), a.seed)
    todo = run.tasks(plan)
    n_pairs = sum(len(v) for v in plan.values())
    print(f"{ex.name}: {len(ex.groups)} groups, {n_pairs} pairs, {2 * n_pairs - len(todo)} of {2 * n_pairs} calls done, "
          f"{len(todo)} to go -> {run.dir}", flush=True)
    t0 = time.time()

    def show(rec):
        print(f"  {rec['group']} {rec['first']} vs {rec['second']}: {rec['verdict']:<7} ({rec['seconds']:.1f} s)"
              + ("" if rec["verdict"] != "invalid" else f"  raw: {rec['raw']!r}"), flush=True)
    try:
        n = run_all(run, server, todo, a.scale, a.concurrency, on_result=show)
    finally:
        vp = run.write_votes(a.rater)
        print(f"votes: {vp} ({len(pd.read_csv(vp))} pairs) | {time.time() - t0:.0f} s")
    print(f"judged {n}")


if __name__ == "__main__":
    main()
