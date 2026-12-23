"""Summaries of a run: position bias of the single calls, order agreement, standings / Elo of the combined votes."""
from __future__ import annotations

import pandas as pd


def call_stats(judgements: list[dict]) -> dict:
    """Over the single calls: how often Prediction 1 was called better / worse / equal (a judge without position bias
    says better as often as worse), invalid replies, mean seconds."""
    if not judgements:
        return {}
    j = pd.DataFrame(judgements)
    share = j["verdict"].value_counts(normalize=True)
    return dict(calls=len(j), **{f"{v}": float(share.get(v, 0.0)) for v in ("better", "worse", "equal", "invalid")},
                seconds=float(j["seconds"].mean()))


def agreement(votes: pd.DataFrame) -> float | None:
    """The share of pairs whose two orders agree (a consistent judge: high)."""
    if not len(votes):
        return None
    return float((~votes["comment"].str.endswith("(orders disagree)")).mean())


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
