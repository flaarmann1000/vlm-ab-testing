"""Summaries of a run: position bias of the single calls, order agreement, standings of the combined votes."""
from __future__ import annotations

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
    pick the same winner), and with --score probs the mean |pref| and the mean position bias."""
    if not len(votes):
        return {}
    out = dict(pairs=len(votes), agree=float(votes["agree"].mean()), decisive=float(votes["decisive"].mean()))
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
               "agree on a winner": dec}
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
