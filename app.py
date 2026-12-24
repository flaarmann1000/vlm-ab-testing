"""Live debug UI of the VLM A/B judge: start / stop a run, watch the current pair, the verdicts and the standings.

    streamlit run app.py

The judging runs in a background thread of this server (one per export + run); the page only reads the run's files, so it
also shows a run started from the command line (python -m vlm_ab.judge ...).
"""
from __future__ import annotations

import threading
import traceback

import pandas as pd
import streamlit as st

from vlm_ab import stats
from vlm_ab.client import Server
from vlm_ab.exports import TESTS, find_exports, load
from vlm_ab.judge import (VOTE_COLS, LAYOUTS, NAMES, PANEL_VIEWS, PROBS_READER, SCORES, VIEWS, Run, compose, prompts, run_all,
                          settings_of, side_by_side, view_set_of)

st.set_page_config(page_title="VLM A/B judge", layout="wide")


@st.cache_resource
def jobs() -> dict:
    return {}                                                        # (export, run) -> job dict (thread, stop, error, ...)


def start(ex, run_name, url, n, scale, conc, grammar, rater, layout, score, reason, margin, views, view_set):
    key = (ex.name, run_name)
    job = jobs().get(key)
    if job and job["thread"].is_alive():
        st.warning("already running"); return
    server = Server(url, grammar=grammar)
    props = server.check()                                           # raises: shown below
    run = Run(ex, run_name)
    plan = run.prepare(n, settings_of(server, props, scale, layout, score, reason, margin, ex.panels, views, view_set))
    todo = run.tasks(plan)
    job = dict(stop=threading.Event(), error=None, done=0, todo=len(todo), rater=rater)

    def work():
        try:
            run_all(run, server, todo, stop=job["stop"], concurrency=conc, on_result=lambda r: job.__setitem__("done", job["done"] + 1))
        except Exception:                                            # shown in the page, not swallowed
            job["error"] = traceback.format_exc()
        finally:
            run.write_votes(rater)
    job["thread"] = threading.Thread(target=work, daemon=True, name=f"judge-{ex.name}-{run_name}")
    jobs()[key] = job
    job["thread"].start()


# ------------------------------------------------------------------------------------------------- sidebar
exports = find_exports()
with st.sidebar:
    st.header("VLM A/B judge")
    if not exports:
        st.error(f"no export in {TESTS} (copy the viewer's ab_<time> folder there)"); st.stop()
    folder = st.selectbox("export", exports, format_func=lambda p: p.name, index=len(exports) - 1)
    try:
        ex = load(folder)
    except (OSError, ValueError) as e:
        st.error(str(e)); st.stop()
    st.caption(f"{len(ex.groups)} groups · {sum(len(g.items) for g in ex.groups.values())} predictions · "
               + ("key found: model names shown" if ex.key else "no key: item ids only"))
    run_name = st.text_input("run", "default", help="results: data/ab_results/<export>/<run>/; other prompt / scale / model -> other name")
    url = st.text_input("llama-server", "http://127.0.0.1:8080")
    c = st.columns(2)
    n = c[0].number_input("pairs per group", 1, 100000, 30, help="each judged in both orders")
    scale = c[1].number_input("upscale", 1, 6, 2, help="integer upscaling of the panels (nearest)")
    c = st.columns(2)
    conc = c[0].number_input("parallel requests", 1, 16, 1, help="llama-server -np slots")
    rater = c[1].text_input("rater", "qwen3-vl-8b")
    c = st.columns(2)
    layout = c[0].selectbox("layout", LAYOUTS, help="separate: two images (Prediction 1, 2); pair: one image A (left) | B (right)")
    score = c[1].selectbox("score", SCORES, help="words: the answer per order; probs: the probabilities of the answers (the first "
                                                 "one, the second one, equal) per order, pref = difference between the orders "
                                                 "(position bias cancels)")
    c = st.columns(2)
    reason = c[0].toggle("reason first", False, help="one or two sentences on the differences, then 'Verdict: <word>'")
    margin = c[1].number_input("margin (probs)", 0.0, 5.0, 0.25, 0.05, disabled=score != "probs", help="|pref| (log-odds) up to this -> equal")
    c = st.columns(2)
    views = c[0].selectbox("views", VIEWS, format_func=lambda v: {"all": "stacked", "one": "one per pair"}.get(v, f"always {v}"),
                           help="what each comparison shows: the projections of the view set stacked, or a single one -- "
                                "one per pair: the same view in both orders, the views of the set spread evenly over the pairs")
    view_set = c[1].multiselect("view set", PANEL_VIEWS, default=list(PANEL_VIEWS), disabled=views in PANEL_VIEWS,
                                help="the projections used with 'stacked' / 'one per pair' (xz, the scan-x side view, carried "
                                     "the least information so far)")
    view_set = list(PANEL_VIEWS) if views in PANEL_VIEWS or not view_set else view_set
    grammar = st.toggle("constrain the reply (grammar)", True, help="only the name of the better prediction or equal (after "
                                                                    "the reasoning) can be generated")
    st.caption("a run keeps its settings: other layout / score / reason / views / scale / prompt -> another run name")
    job = jobs().get((ex.name, run_name))
    running = bool(job and job["thread"].is_alive())
    st.session_state["was_running"] = running                     # (the live view reruns the page when it ends)
    c = st.columns(2)
    if c[0].button("start", type="primary", disabled=running, width="stretch"):
        try:
            start(ex, run_name, url, int(n), int(scale), int(conc), grammar, rater, layout, score, reason, float(margin), views,
                  view_set); st.rerun()
        except Exception as e:                                       # connection, settings mismatch: say so
            st.error(f"{type(e).__name__}: {e}")
    if c[1].button("stop", disabled=not running, width="stretch", help="ends after the requests in flight"):
        job["stop"].set()
    if st.button("check the server", width="stretch"):
        try:
            p = Server(url).check()
            st.success("ok" + (f": {p.get('model_path')}" if p.get("model_path") else ""))
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
    with st.expander("prompt"):
        pv = view_set[0] if views == "one" else views
        if views == "one":
            st.caption(f"one per pair: the view sentence changes with the pair's view (shown: {pv})")
        s_, q_ = prompts(layout, reason, ex.panels, pv, view_set)
        st.text(s_ + "\n\n" + q_)


@st.cache_data(max_entries=32, show_spinner=False)
def ranking_check(export: str, run: str, n_votes: int, _votes: pd.DataFrame) -> dict:
    """stats.split_half, recomputed only when the number of votes changes (the live view reruns every 2 s)."""
    return stats.split_half(_votes, ex.label)


# ------------------------------------------------------------------------------------------------- live view
@st.fragment(run_every=2)
def live():
    run = Run(ex, run_name)
    job = jobs().get((ex.name, run_name))
    if job and job["error"]:
        st.error("the run stopped with an error:"); st.code(job["error"])
    js = run.load_judgements()
    plan = run.load_plan()
    total = 2 * sum(len(v) for v in plan.values())
    state = "running" if job and job["thread"].is_alive() else "idle"
    if state == "idle" and st.session_state.get("was_running"):
        st.session_state["was_running"] = False; st.rerun(scope="app")   # the sidebar's start / stop buttons
    st.markdown(f"**{ex.name} / {run_name}** · {state} · {len(js)} of {total} calls")
    if total:
        st.progress(min(len(js) / total, 1.0))
    if not js:
        st.info("no judgements yet: start a run"); return
    rs = run.settings() or {}
    lay, sc, vw = rs.get("layout", "separate"), rs.get("score", "words"), rs.get("views", "all")
    first_name = NAMES[lay][0]
    st.caption(f"settings: layout {lay} · score {sc} · views {vw}" + (f" ({', '.join(view_set_of(rs))})" if vw in ("all", "one") else "")
               + f" · reason {'on' if rs.get('reason') else 'off'} · upscale {rs.get('scale')}"
               + (f" · margin {rs.get('margin')}" if sc == "probs" else "") + f" · model {rs.get('model')}")
    if sc == "probs" and rs.get("probs_reader") != PROBS_READER:
        st.warning("this probs run was made before the fix of how the probabilities are read ('worse' = 'w' + 'orse' was "
                   "dropped, so P(worse) is mostly missing): its probabilities, pref, position bias and order agreement are not "
                   "valid -- rerun it under another run name")
    last = js[-1]; g = ex.groups[last["group"]]
    pr = last.get("probs")
    lv = last.get("view", "all")
    st.markdown(f"**last call** · {g.data_version} · {g.sample} · {lv} · `{last['verdict']}` for {first_name}"
                + (f" · p(better / worse / equal) {pr['better']:.2f} / {pr['worse']:.2f} / {pr['equal']:.2f} (mass {pr['mass']:.2f})" if pr else "")
                + f" · {last['seconds']:.1f} s")
    st.caption(f"1st = {ex.label(last['first'])} · 2nd = {ex.label(last['second'])} · raw: {last['raw']}")
    vset = view_set_of(rs)
    i1, i2 = (compose(g.images[last[k]], 1, view=lv, view_set=vset) for k in ("first", "second"))
    if lay == "pair":                                                # what the model sees
        st.image(side_by_side(i1, i2), width="stretch")
    else:
        c = st.columns(2)
        c[0].image(i1, caption="Prediction 1", width="stretch"); c[1].image(i2, caption="Prediction 2", width="stretch")
    votes = run.votes(js, rater=rater)
    cs = stats.call_stats(js, sc); ps = stats.pair_stats(votes)
    m = st.columns(9)
    m[0].metric(f"{'A' if lay == 'pair' else '1st'} better", f"{cs['better']:.0%}",
                help="of all single calls, uncorrected (probs: the most probable word -- the votes use the order-corrected pref "
                     "instead); no position bias: ~ as often as worse")
    m[1].metric("worse", f"{cs['worse']:.0%}")
    m[2].metric("equal", f"{cs['equal']:.0%}", help="of all single calls: 'equal' was the answer (probs: the most probable one). "
                                                     "The model rarely says it; the ties of the votes are in 'tie votes'")
    m[3].metric("invalid", f"{cs['invalid']:.0%}")
    m[4].metric("orders agree", f"{ps['agree']:.0%}" if ps else "--", help="words: consistent verdicts in both orders (equal / equal included); probs: both orders point the same way once the position bias (the mean log-odds of the data version) is removed")
    m[5].metric("agree on a winner", f"{ps['decisive']:.0%}" if ps else "--",
                help="both orders pick the same prediction: the pairs that say something about quality")
    m[6].metric("tie votes", f"{ps['ties']:.0%}" if ps else "--",
                help="of the pairs: the combined vote is a tie -- words: the orders disagree or both say equal; probs: |pref| "
                     "up to the margin")
    if ps.get("pref_abs") is not None:
        m[7].metric("mean |pref|", f"{ps['pref_abs']:.2f}", help="probs: how strongly the order-corrected preference points one way")
        m[8].metric("position bias", f"{ps['bias']:+.2f}", help="probs: mean log-odds ln P(better) - ln P(worse) of the first one "
                                                              "over both orders; cancelled in pref")
    else:
        m[7].metric("s / call", f"{cs['seconds']:.1f}")
    pct = ("1st better", "equal", "orders agree", "chance", "± (95 %)", "agree on a winner", "tie votes")
    bv = stats.by_version(js, votes, lambda gid: ex.groups[gid].data_version, sc)
    if len(bv):
        st.markdown("**per data version** · orders agree well above *chance* (a judge answering at random with the same "
                    "answer shares) = the judge sees differences there; ± = the 95 % interval of the agreement")
        st.dataframe(bv.style.format({**{c_: "{:.0%}" for c_ in pct if c_ in bv}, **{c_: "{:+.2f}" if c_ == "position bias" else "{:.2f}"
                                                                         for c_ in ("mean |pref|", "position bias") if c_ in bv}},
                                     na_rep="--"), hide_index=True, width="stretch")
    if vw == "one":
        bw = stats.by_key(js, votes, lambda r: r["view"], sc, "view")
        if len(bw):
            st.markdown("**per view** · which projection lets the judge tell the predictions apart (all data versions)")
            st.dataframe(bw.style.format({**{c_: "{:.0%}" for c_ in pct if c_ in bw}, **{c_: "{:+.2f}" if c_ == "position bias" else "{:.2f}"
                                                                                       for c_ in ("mean |pref|", "position bias") if c_ in bw}},
                                         na_rep="--"), hide_index=True, width="stretch")
    sh = ranking_check(ex.name, run_name, len(votes), votes)
    st.markdown("**ranking check** · split the pairs at random into two halves (within every group), rank the models in each "
                "half (Bradley-Terry) and compare the two rankings (Spearman); repeated over 50 random splits")
    if sh:
        m = st.columns(4)
        m[0].metric("halves agree (Spearman)", f"{sh['r_half']:.2f} ± {sh['r_half_sd']:.2f}",
                    help="rank correlation of the two half rankings: 0 = no reproducible ranking, 1 = the same ranking")
        m[1].metric("reliability, all votes", f"{sh['reliability']:.2f}",
                    help="Spearman-Brown: the expected correlation of this ranking with the ranking of another run of the "
                         "same size (2 r / (1 + r))")
        m[2].metric("models ranked", f"{sh['models']}", help="by model name with the key, else by item id")
        m[3].metric(f"pairs for {sh['target']:.1f}", f"~{sh['pairs_for_target']}" if sh["pairs_for_target"] else "--",
                    help="about how many pairs this ranking would need for that reliability (Spearman-Brown "
                         "extrapolation; rough when the reliability is low, and the plan is capped at all pairs of a group)")
    else:
        st.caption("too few pairs judged in both orders")
    c = st.columns([2, 3])
    with c[0]:
        st.markdown("**standings** (combined votes" + (", by model)" if ex.key else ", by item id: add the key for model names)"))
        el = stats.elo(votes, ex.label)
        st.dataframe(el.style.format({"elo": "{:.1f}", "score": "{:.2f}"}), hide_index=True, width="stretch", height=420)
    with c[1]:
        st.markdown("**latest calls**")
        t = pd.DataFrame(js[-200:][::-1])
        t["data version"] = t["group"].map(lambda x: ex.groups[x].data_version)
        if "view" in t:
            t["view"] = t["view"].fillna("all")
        t["1"] = t["first"].map(ex.label); t["2"] = t["second"].map(ex.label)
        if "probs" in t:
            t["p better / worse / equal"] = t["probs"].map(lambda p: f"{p['better']:.2f} / {p['worse']:.2f} / {p['equal']:.2f}" if isinstance(p, dict) else "")
        st.dataframe(t[[c_ for c_ in ("time", "data version", "view", "1", "2", "verdict", "p better / worse / equal", "raw", "seconds") if c_ in t]],
                     hide_index=True, width="stretch", height=420)
    st.download_button("votes.csv (for the viewer's import)", votes[VOTE_COLS].to_csv(index=False),
                       f"{ex.name}_{run_name}_votes.csv", "text/csv", disabled=not len(votes))


live()
