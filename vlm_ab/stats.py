"""Summaries of a run: position bias of the single calls, order agreement, standings of the combined votes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .judge import word_of


def call_stats(judgements: list[dict], score: str = "words") -> dict:
    """Over the single calls: how often the first prediction was called better / worse / equal (the most probable word
    with --score probs; no position bias: better as often as worse), invalid replies, mean seconds."""
    if not judgements:
        return {}
    w = pd.Series([word_of(j, score) for j in judgements])
    share = w.value_counts(normalize=True)
    return dict(calls=len(w), **{v: float(share.get(v, 0.0)) for v in ("better", "worse", "equal", "invalid")},
                seconds=float(pd.Series([j["seconds"] for j in judgements]).mean()))


def pair_stats(votes: pd.DataFrame) -> dict:
    """Over the pairs judged in both orders: agree (consistent verdicts, equal / equal included), decisive (both orders
    pick the same winner), ties (the combined vote is a tie: words -- the orders disagree or both say equal; probs --
    |pref| <= margin), and with --score probs the mean |pref| and the mean position bias."""
    if not len(votes):
        return {}
    out = dict(pairs=len(votes), agree=float(votes["agree"].mean()), decisive=float(votes["decisive"].mean()),
               ties=float((votes["winner"] == "tie").mean()))
    if votes["pref"].notna().any():
        out.update(pref_abs=float(votes["pref"].abs().mean()), bias=float(votes["bias"].mean()))
    return out


def by_version(judgements: list[dict], votes: pd.DataFrame, version_of, score: str = "words") -> pd.DataFrame:
    """Per data version (version_of: group -> version), see by_key."""
    return by_key(judgements, votes, lambda r: version_of(r["group"]), score, "data version")


def by_key(judgements: list[dict], votes: pd.DataFrame, key_of, score: str = "words", name: str = "data version") -> pd.DataFrame:
    """Per data version: calls, the share of '1st better' among them, pairs judged in both orders, how often the orders
    agree / agree on a winner (with a 95 % interval), the agreement a judge without information would reach with the same
    answer shares (chance), and with --score probs the mean |pref| and the mean position bias. key_of: a judgement or a
    vote row (both have group and view) -> the row of the table (data version, view, ...)."""
    if not judgements:
        return pd.DataFrame()
    j = pd.DataFrame(dict(version=[key_of({"view": "all", **x}) for x in judgements], word=[word_of(x, score) for x in judgements]))
    rows = []
    for ver, d in j.groupby("version", sort=False):
        valid = d[d["word"] != "invalid"]["word"].value_counts(normalize=True)
        pb, pw, pe = (float(valid.get(w, 0.0)) for w in ("better", "worse", "equal"))
        v = votes[votes.apply(key_of, axis=1) == ver] if len(votes) else votes
        n = len(v)
        agree = float(v["agree"].mean()) if n else None
        dec = float(v["decisive"].mean()) if n else None
        row = {name: ver, "calls": len(d), "1st better": float((d["word"] == "better").mean()),
               "equal": float((d["word"] == "equal").mean()), "pairs": n, "orders agree": agree,
               # the orders agree when they give opposite words (a first: better, b first: worse, or the other way round)
               # or both say equal: a judge answering at random with these shares reaches 2 P(better) P(worse) + P(equal)^2
               # probs: agreement is measured after removing the bias -> a judge without information agrees half the time
               "chance": 0.5 if score == "probs" else (2 * pb * pw + pe * pe if (pb + pw + pe) else None),
               "± (95 %)": 1.96 * (agree * (1 - agree) / n) ** 0.5 if n else None,
               "agree on a winner": dec, "tie votes": float((v["winner"] == "tie").mean()) if n else None}
        if n and v["pref"].notna().any():
            row.update({"mean |pref|": float(v["pref"].abs().mean()), "position bias": float(v["bias"].mean())})
        rows.append(row)
    out = pd.DataFrame(rows)
    return out


def elo(votes: pd.DataFrame, name=lambda i: i, k: float = 24.0, start: float = 1500.0) -> pd.DataFrame:
    """Elo + wins / losses / ties per name(item) in time order (name: the model label when the key is there)."""
    r, st = {}, {}
    for v in votes.sort_values("time").itertuples():
        a, b = name(v.a), name(v.b)
        for m in (a, b):
            r.setdefault(m, start); st.setdefault(m, dict(games=0, wins=0, losses=0, ties=0))
        sa = {"A": 1.0, "B": 0.0, "tie": 0.5}[v.winner]
        ea = 1 / (1 + 10 ** ((r[b] - r[a]) / 400))
        r[a] += k * (sa - ea); r[b] -= k * (sa - ea)
        for m, s in ((a, sa), (b, 1 - sa)):
            st[m]["games"] += 1; st[m]["wins" if s == 1 else "losses" if s == 0 else "ties"] += 1
    out = pd.DataFrame([dict(model=m, elo=round(r[m], 1), **st[m]) for m in r], columns=["model", "elo", "games", "wins", "losses", "ties"])
    if len(out):
        out["score"] = (out["wins"] + 0.5 * out["ties"]) / out["games"]
    return out.sort_values("elo", ascending=False).reset_index(drop=True)


def bradley_terry(votes: pd.DataFrame, name=lambda i: i, iters: int = 300, prior: float = 1.0) -> pd.Series:
    """Bradley-Terry strengths (log scale, mean 0) per name(item) from the votes (a tie: half a win each). Unlike Elo it
    does not depend on the order of the votes. prior: virtual ties of every model against an average one, so a model
    that only won (or only lost) keeps a finite strength and few votes are pulled towards the middle."""
    if not len(votes):
        return pd.Series(dtype=float)
    a = votes["a"].map(name).to_numpy(); b = votes["b"].map(name).to_numpy()
    models = sorted(set(a) | set(b)); ix = {m: k for k, m in enumerate(models)}
    i = np.array([ix[m] for m in a]); j = np.array([ix[m] for m in b])
    sa = votes["winner"].map({"A": 1.0, "B": 0.0, "tie": 0.5}).to_numpy()
    n = len(models)
    wins = np.bincount(i, sa, n) + np.bincount(j, 1 - sa, n) + prior / 2
    p = np.ones(n)
    for _ in range(iters):                                         # Hunter's MM update, the prior as games against p = 1
        d = 1.0 / (p[i] + p[j])
        den = np.bincount(i, d, n) + np.bincount(j, d, n) + prior / (p + 1.0)
        p = wins / den
        p /= np.exp(np.log(p).mean())
    s = np.log(p)
    return pd.Series(s - s.mean(), index=models)


def spearman(x: pd.Series, y: pd.Series) -> float:
    """Rank correlation of two scores over their common index (nan with fewer than 3)."""
    k = x.index.intersection(y.index)
    if len(k) < 3:
        return float("nan")
    rx, ry = x[k].rank(), y[k].rank()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def split_half(votes: pd.DataFrame, name=lambda i: i, splits: int = 50, seed: int = 0, target: float = 0.9) -> dict:
    """How reproducible the ranking of the models is: the votes are split at random into two halves (within every group,
    so both halves cover all samples), each half gives its own Bradley-Terry ranking, and the two are rank-correlated
    (Spearman), over `splits` random splits. reliability: the Spearman-Brown estimate for the ranking from all votes
    (2 r / (1 + r)); pairs_for_target: about how many pairs (judged in both orders) the ranking would need for a
    reliability of `target`, by the same formula -- an extrapolation, rough when r is small."""
    if len(votes) < 6:
        return {}
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in votes.groupby("group")]
    rs = []
    for _ in range(splits):
        half = np.zeros(len(votes), bool)
        for g in groups:
            pos = votes.index.get_indexer(rng.permutation(g))
            half[pos[: len(pos) // 2 + rng.integers(0, 2) * (len(pos) % 2)]] = True
        r = spearman(bradley_terry(votes[half], name), bradley_terry(votes[~half], name))
        if not np.isnan(r):
            rs.append(r)
    if not rs:
        return {}
    r = float(np.mean(rs))
    rel = 2 * r / (1 + r) if r > -1 else float("nan")
    need = None
    if 0 < rel < 1:
        need = int(round(len(votes) * target * (1 - rel) / (rel * (1 - target))))
    return dict(r_half=r, r_half_sd=float(np.std(rs)), reliability=rel, models=int(len(bradley_terry(votes, name))),
                pairs=len(votes), target=target, pairs_for_target=need)
