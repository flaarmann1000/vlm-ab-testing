"""Automated A/B judging of a saftview A/B export with a vision LLM on llama-server.

Per group (data version x sample) N pairs of items are drawn, balanced so every item appears about equally often; every
pair is judged in both orders (first = a, then first = b). The judge names the better one (A / B, or 1 / 2) or says
equal; stored as better / worse / equal about the first one.

Options (all part of a run's settings: another combination needs another --run):
  --layout separate   two images, "Prediction 1" and "Prediction 2"
           pair       one image, A (left) | B (right): no multi-image order effect, left / right is still swapped
  --score  words      the answer per order; both orders agree -> that verdict, else equal
           probs      the model's probabilities of the answers per order (logprobs), as better / worse / equal of the
                      first one, as log-odds
                      L = ln P(better) - ln P(worse) of the first one (log-odds: a saturated P(better) ~ 0.99 in both
                      orders still keeps the differences); pref = (L1 - L2) / 2 (> 0: a is better): a constant position
                      bias cancels; |pref| <= --margin -> equal. The orders agree when both lie on the same side of the
                      data version's mean L (the position bias), i.e. after removing it
  --views  all        every prediction as the projections of the view set stacked (xy above xz above yz)
           one        one projection per pair (the same in both orders), the views of the set spread evenly over the pairs
           xy|xz|yz   always this projection
  --view-set xy,yz    the projections all stacks / one spreads over; default xy,xz,yz
  --reason            one or two sentences on the differences first, then "Verdict: " and the answer

    data/ab_results/<export>/<run>/run.json          the settings of the run
    data/ab_results/<export>/<run>/plan.json         the pairs per group (growing N keeps the pairs judged so far);
                                                     --views one: [a, b, view]
    data/ab_results/<export>/<run>/judgements.jsonl  one line per call: pair, order, verdict, probabilities, raw reply, seconds
    data/ab_results/<export>/<run>/votes.csv         combined votes in the viewer's import format (a, b, winner, rater, time, comment,
                                                     view: all | xy | xz | yz -> per-view Elo columns in the viewer)

Resumable: a rerun skips every (pair, order) already in judgements.jsonl.

    python -m vlm_ab.judge data/ab_tests/ab_261223-104516 --pairs-per-group 30 --layout pair --score probs --run pair-probs
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .client import Server
from .exports import RESULTS, Export, load

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
LAYOUTS, SCORES = ("separate", "pair"), ("words", "probs")
PANEL_VIEWS = ("xy", "xz", "yz")
VIEWS = ("all", "one") + PANEL_VIEWS                               # --views
NAMES = {"separate": ("Prediction 1", "Prediction 2"), "pair": ("A (left)", "B (right)")}
LABELS = {"separate": ("1", "2"), "pair": ("A", "B")}               # --reason: the verdict names the better one
WINNER = {"better": "A", "worse": "B", "equal": "tie"}             # verdict of the order a-b -> viewer winner
FLIP = {"A": "B", "B": "A", "tie": "tie"}
# --score probs: how the answer probabilities are read from the top candidates. 1 (runs without the key): a single-letter
# first token was dropped -- Qwen3 splits 'worse' into 'w' + 'orse', so P(worse) was lost and these runs are not valid;
# 2: every candidate that is a prefix of exactly one answer counts, and the candidates are stored ('top')
PROBS_READER = 2
VOTE_COLS = ["a", "b", "winner", "rater", "time", "comment", "view"]   # votes.csv: the viewer's import format


def check_view_set(view_set) -> tuple[str, ...]:
    """The projections a run uses (stacked with --views all, spread over the pairs with --views one), in the order
    xy, xz, yz; at least one."""
    vs = tuple(v for v in PANEL_VIEWS if v in set(view_set))
    if not vs or set(view_set) - set(PANEL_VIEWS):
        raise ValueError(f"view set {list(view_set)!r}: one or more of {', '.join(PANEL_VIEWS)}")
    return vs


def view_set_of(settings: dict) -> tuple[str, ...]:
    return tuple(settings.get("view_set") or PANEL_VIEWS)              # (runs from before the option: all three)


def prompts(layout: str = "separate", reason: bool = False, panels: str = "alpha", view: str = "all",
            view_set=PANEL_VIEWS) -> tuple[str, str]:
    """(system, question) with the layout's, the views' and the panels' (alpha | mip) description and the names of the
    two predictions filled in. view: all (the projections of view_set stacked) | xy | xz | yz."""
    if view not in ("all",) + PANEL_VIEWS:
        raise ValueError(f"view {view!r}: one of all, {', '.join(PANEL_VIEWS)}")
    rd = lambda n: (PROMPTS / n).read_text(encoding="utf-8").strip()
    first, second = NAMES[layout]
    shown = check_view_set(view_set) if view == "all" else (view,)
    if len(shown) == 1:
        views = rd("views_one.md").replace("{view}", rd(f"view_{shown[0]}.md"))
    else:
        views = rd("views_stack.md").replace("{count}", {2: "two", 3: "three"}[len(shown)])
        views = views.replace("{views}", ", then ".join(rd(f"view_{v}.md") for v in shown))
        views += " Rows side by side show the same view." if layout == "pair" else ""
    system = rd("system.md").replace("{layout}", rd(f"layout_{layout}.md").replace("{views}", views))
    system = system.replace("{panels}", rd(f"panels_{panels}.md"))
    question = rd("question_reason.md" if reason else "question.md").replace("{first}", first).replace("{second}", second)
    question = question.replace("{first_label}", LABELS[layout][0]).replace("{second_label}", LABELS[layout][1])
    return system, question


# ------------------------------------------------------------------------------------------------- images
def compose(paths: dict[str, Path], scale: int = 2, gap: int = 6, view: str = "all", view_set=PANEL_VIEWS) -> Image.Image:
    """One prediction: the projections of view_set stacked (top view xy above the side views xz, yz), or (view) only that
    one, scaled up by an integer factor (nearest: no smoothing of thin vessels); the vision encoder sees small panels as
    few tokens."""
    ims = [Image.open(paths[v]).convert("RGB") for v in (check_view_set(view_set) if view == "all" else (view,))]
    if scale != 1:
        ims = [im.resize((im.width * scale, im.height * scale), Image.NEAREST) for im in ims]
    w = max(im.width for im in ims); h = sum(im.height for im in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (w, h), (255, 255, 255)); y = 0
    for im in ims:
        out.paste(im, (0, y)); y += im.height + gap
    return out


def side_by_side(left: Image.Image, right: Image.Image, labels=("A", "B"), gap: int = 24) -> Image.Image:
    """Two predictions in one image, labelled at the top, a white bar between them."""
    size = max(18, left.width // 12)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:                                              # Pillow < 10.1: fixed-size font
        font = ImageFont.load_default()
    head = size + 12
    out = Image.new("RGB", (left.width + gap + right.width, head + max(left.height, right.height)), (255, 255, 255))
    out.paste(left, (0, head)); out.paste(right, (left.width + gap, head))
    d = ImageDraw.Draw(out)
    for x0, w, lab in ((0, left.width, labels[0]), (left.width + gap, right.width, labels[1])):
        d.text((x0 + w // 2, head // 2), lab, fill=(0, 0, 0), font=font, anchor="mm")
    return out


def parts_of(layout: str, im1: Image.Image, im2: Image.Image, question: str) -> list:
    if layout == "pair":
        return [side_by_side(im1, im2), question]
    return ["Prediction 1:", im1, "Prediction 2:", im2, question]


# ------------------------------------------------------------------------------------------------- plan
def plan_pairs(items: list[str], n: int, have: list[list[str]], rng: random.Random) -> list[list[str]]:
    """have + new pairs up to n (capped at all pairs): each new pair joins the two items with the fewest pairs so far."""
    pairs = [list(p) for p in have]                                # [a, b] or [a, b, view]
    used = {frozenset(p[:2]) for p in pairs}
    cnt = {i: 0 for i in items}
    for p in pairs:
        cnt[p[0]] += 1; cnt[p[1]] += 1
    free = [p for p in itertools.combinations(items, 2) if frozenset(p) not in used]
    rng.shuffle(free)
    while len(pairs) < n and free:
        k = min(range(len(free)), key=lambda j: cnt[free[j][0]] + cnt[free[j][1]])
        a, b = free.pop(k)
        pairs.append([a, b]); cnt[a] += 1; cnt[b] += 1
    return pairs


def assign_views(pairs: list[list[str]], rng: random.Random, view_set=PANEL_VIEWS) -> list[list[str]]:
    """--views one: every pair without a view gets the view of view_set used least so far in the group (ties at random)."""
    cnt = {v: sum(len(p) == 3 and p[2] == v for p in pairs) for v in check_view_set(view_set)}
    out = []
    for p in pairs:
        if len(p) == 2:
            low = min(cnt.values())
            v = rng.choice([x for x in cnt if cnt[x] == low]); cnt[v] += 1
            p = [p[0], p[1], v]
        out.append(p)
    return out


def view_of(pair: list[str], views: str) -> str:
    """The projection a planned pair is judged on: its own (--views one), the fixed one, or all."""
    if views == "one":
        if len(pair) != 3:
            raise ValueError(f"pair {pair} has no view in a --views one run")
        return pair[2]
    return views


def logodds(p: dict) -> float:
    """ln P(better) - ln P(worse) of a call (older records without it: from the renormalised probabilities)."""
    if "logodds" in p:
        return float(p["logodds"])
    return math.log(max(p["better"], 1e-6)) - math.log(max(p["worse"], 1e-6))


def word_of(j: dict, score: str) -> str:
    """The verdict of one call: the word, or (probs) the most probable word."""
    if score == "probs":
        p = j.get("probs")
        return max(("better", "worse", "equal"), key=lambda v: p[v]) if p else "invalid"
    return j["verdict"]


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
            if settings.get("views", "all") == "one":
                plan[gid] = assign_views(plan[gid], random.Random(f"{seed}:{gid}:views:{len(plan[gid])}"), view_set_of(settings))
        json.dump(plan, open(self.dir / "plan.json", "w", encoding="utf-8"), indent=1)
        return plan

    def tasks(self, plan: dict) -> list[tuple[str, str, str, str]]:
        """[(group, first, second, view)] still to judge: both orders of every pair, round-robin over the groups (early
        results cover every group)."""
        views = (self.settings() or {}).get("views", "all")
        done = {(j["group"], j["first"], j["second"]) for j in self.load_judgements()}
        per = [[(gid, x, y, view_of(p, views)) for p in pairs for x, y in ((p[0], p[1]), (p[1], p[0]))]
               for gid, pairs in sorted(plan.items())]
        order = [t for rnd in itertools.zip_longest(*per) for t in rnd if t is not None]
        return [t for t in order if t[:3] not in done]

    def append(self, rec: dict):
        with self.lock:
            with open(self.dir / "judgements.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    # -- results
    def votes(self, judgements: list[dict] | None = None, rater: str = "vlm") -> pd.DataFrame:
        """Pairs with both orders judged (valid) -> votes (a-b as planned) + the per-pair diagnostics: agree (the two
        orders' verdicts are consistent), decisive (they agree on a winner), pref / bias (probs)."""
        s = self.settings() or {}
        score = s.get("score", "words")
        margin = float(s["margin"]) if score == "probs" else None
        js = self.load_judgements() if judgements is None else judgements
        by = {(j["group"], j["first"], j["second"]): j for j in js}
        views = s.get("views", "all")
        ver = lambda gid: self.export.groups[gid].data_version
        if score == "probs":                     # the position bias per data version x view: the mean L of all calls
            ls = pd.DataFrame([dict(v=ver(j["group"]), w=j.get("view", "all"), L=logodds(j["probs"])) for j in js if j.get("probs")])
            bias_of = ls.groupby(["v", "w"])["L"].mean().to_dict() if len(ls) else {}
        rows = []
        for gid, pairs in sorted(self.load_plan().items()):
            for p in pairs:
                a, b, view = p[0], p[1], view_of(p, views)
                j1, j2 = by.get((gid, a, b)), by.get((gid, b, a))
                if not j1 or not j2:
                    continue
                v1, v2 = word_of(j1, score), word_of(j2, score)
                if "invalid" in (v1, v2) or (score == "probs" and not (j1.get("probs") and j2.get("probs"))):
                    continue
                w1, w2 = WINNER[v1], FLIP[WINNER[v2]]                  # b first: better = b wins
                row = dict(a=a, b=b, rater=rater, group=gid, view=view, time=max(j1["time"], j2["time"]), agree=w1 == w2,
                           decisive=w1 == w2 and w1 != "tie", pref=None, bias=None)
                if score == "probs":
                    l1, l2 = logodds(j1["probs"]), logodds(j2["probs"])
                    pref, bias = (l1 - l2) / 2, (l1 + l2) / 2
                    b0 = bias_of[(ver(gid), j1.get("view", "all"))]
                    agree = (l1 - b0) * (l2 - b0) < 0                    # both orders point the same way once the bias is removed
                    row.update(winner="A" if pref > margin else "B" if pref < -margin else "tie", pref=pref, bias=bias,
                               agree=agree, decisive=agree and abs(pref) > margin,
                               comment=f"pref {pref:+.3f} (log-odds, a better > 0), position bias {bias:+.3f}; words: {v1} / {v2}")
                else:
                    row.update(winner=w1 if w1 == w2 else "tie",
                               comment=f"1={a}: {v1}; 1={b}: {v2}" + ("" if w1 == w2 else " (orders disagree)"))
                rows.append(row)
        return pd.DataFrame(rows, columns=["a", "b", "winner", "rater", "group", "view", "time", "comment", "agree", "decisive", "pref", "bias"])

    def write_votes(self, rater: str) -> Path:
        p = self.dir / "votes.csv"
        self.votes(rater=rater)[VOTE_COLS].to_csv(p, index=False)
        return p


def settings_of(server: Server, props: dict, scale: int, layout: str, score: str, reason: bool, margin: float,
                panels: str, views: str = "all", view_set=PANEL_VIEWS) -> dict:
    """The settings of a run (run.json). view_set: the projections --views all stacks / --views one spreads over (not
    with a fixed view)."""
    if layout not in LAYOUTS or score not in SCORES or views not in VIEWS:
        raise ValueError(f"layout {layout!r} / score {score!r} / views {views!r}: one of {LAYOUTS} / {SCORES} / {VIEWS}")
    vs = check_view_set(view_set)
    if views in PANEL_VIEWS and vs != PANEL_VIEWS:
        raise ValueError(f"views {views!r} is one fixed projection: a view set only goes with views all or one")
    texts = [prompts(layout, reason, panels, v, vs) for v in ((views,) if views != "one" else vs)]
    system, question = "\n---\n".join(t[0] for t in texts), texts[0][1]
    model = props.get("model_path") or (props.get("default_generation_settings") or {}).get("model") or "?"
    return dict(server=server.url, model=Path(str(model)).name, scale=scale, grammar=server.grammar, layout=layout,
                score=score, reason=reason, margin=margin if score == "probs" else None,
                **(dict(probs_reader=PROBS_READER) if score == "probs" else {}),
                prompt=hashlib.sha1((system + "\n---\n" + question).encode()).hexdigest()[:12],
                **({} if views == "all" else dict(views=views)),       # (runs from before the option: all)
                **({} if vs == PANEL_VIEWS else dict(view_set=list(vs))))   # (all three: as before the option)


def run_all(run: Run, server: Server, tasks, stop: threading.Event | None = None, concurrency: int = 1, on_result=None) -> int:
    """Judge the tasks with the run's settings (resumable); -> number judged. stop: set it to end after the calls in flight."""
    s = run.settings()
    if s is None:
        raise ValueError(f"{run.dir}: no run.json -- Run.prepare first")
    ex = run.export
    vs = view_set_of(s)
    texts = {v: prompts(s["layout"], s["reason"], ex.panels, v, vs) for v in ("all",) + PANEL_VIEWS}

    def one(t):
        if stop is not None and stop.is_set():
            return None
        gid, first, second, view = t
        g = ex.groups[gid]
        system, question = texts[view]
        im1, im2 = (compose(g.images[x], s["scale"], view=view, view_set=vs) for x in (first, second))
        r = server.ask(system, parts_of(s["layout"], im1, im2, question),
                       reason=s["reason"], probs=s["score"] == "probs", labels=LABELS[s["layout"]])
        rec = dict(group=gid, first=first, second=second, view=view, **r, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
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
    p.add_argument("--run", default="default", help="results subfolder; other settings -> another name")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--layout", choices=LAYOUTS, default="separate")
    p.add_argument("--score", choices=SCORES, default="words")
    p.add_argument("--views", choices=VIEWS, default="all", help="all three projections stacked, one per pair (evenly "
                                                                 "spread), or always xy / xz / yz")
    p.add_argument("--view-set", default="xy,xz,yz", help="the projections --views all stacks / --views one spreads "
                                                          "over, e.g. xy,yz")
    p.add_argument("--reason", action="store_true", help="a short comparison before the verdict")
    p.add_argument("--margin", type=float, default=0.25, help="--score probs: |pref| (log-odds) up to this -> equal")
    p.add_argument("--scale", type=int, default=2, help="integer upscaling of the panels before they go to the model")
    p.add_argument("--concurrency", type=int, default=1, help="parallel requests (llama-server -np slots)")
    p.add_argument("--no-grammar", action="store_true", help="do not constrain the reply")
    p.add_argument("--rater", default="qwen3-vl-8b", help="the rater name in votes.csv (the user of the votes in the viewer)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ex = load(a.export)
    server = Server(a.server, grammar=not a.no_grammar)
    props = server.check()
    run = Run(ex, a.run)
    plan = run.prepare(a.pairs_per_group, settings_of(server, props, a.scale, a.layout, a.score, a.reason, a.margin, ex.panels, a.views, a.view_set.split(",")), a.seed)
    todo = run.tasks(plan)
    n_pairs = sum(len(v) for v in plan.values())
    print(f"{ex.name}: {len(ex.groups)} groups, {n_pairs} pairs, {2 * n_pairs - len(todo)} of {2 * n_pairs} calls done, "
          f"{len(todo)} to go -> {run.dir}", flush=True)
    t0 = time.time()

    def show(rec):
        pr = rec.get("probs")
        print(f"  {rec['group']} {rec['view']:<3} {rec['first']} vs {rec['second']}: {rec['verdict']:<7}"
              + (f" p(b/w/e) {pr['better']:.2f}/{pr['worse']:.2f}/{pr['equal']:.2f}" if pr else "")
              + f" ({rec['seconds']:.1f} s)" + ("" if rec["verdict"] != "invalid" else f"  raw: {rec['raw']!r}"), flush=True)
    try:
        n = run_all(run, server, todo, concurrency=a.concurrency, on_result=show)
    finally:
        vp = run.write_votes(a.rater)
        print(f"votes: {vp} ({len(pd.read_csv(vp))} pairs) | {time.time() - t0:.0f} s")
    print(f"judged {n}")


if __name__ == "__main__":
    main()
