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
from vlm_ab.judge import LAYOUTS, NAMES, PANEL_VIEWS, SCORES, VIEWS, Run, compose, prompts, run_all, settings_of, side_by_side

st.set_page_config(page_title="VLM A/B judge", layout="wide")


@st.cache_resource
def jobs() -> dict:
    return {}                                                        # (export, run) -> job dict (thread, stop, error, ...)


def start(ex, run_name, url, n, scale, conc, grammar, rater, layout, score, reason, margin, views):
    key = (ex.name, run_name)
    job = jobs().get(key)
    if job and job["thread"].is_alive():
        st.warning("already running"); return
    server = Server(url, grammar=grammar)
    props = server.check()                                           # raises: shown below
    run = Run(ex, run_name)
    plan = run.prepare(n, settings_of(server, props, scale, layout, score, reason, margin, ex.panels, views))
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
    score = c[1].selectbox("score", SCORES, help="words: the verdict word per order; probs: the probabilities of better / worse / "
                                                 "equal per order, pref = difference between the orders (position bias cancels)")
    c = st.columns(2)
    reason = c[0].toggle("reason first", False, help="one or two sentences on the differences, then 'Verdict: <word>'")
    margin = c[1].number_input("margin (probs)", 0.0, 5.0, 0.25, 0.05, disabled=score != "probs", help="|pref| (log-odds) up to this -> equal")
    views = st.selectbox("views", VIEWS, format_func=lambda v: {"all": "all three, stacked", "one": "one per pair (xy / xz / yz evenly)"}.get(v, f"always {v}"),
                         help="what each comparison shows: the three projections of a prediction stacked, or a single one -- "
                              "one per pair: the same view in both orders, the views spread evenly over the pairs")
    grammar = st.toggle("constrain the reply (grammar)", True, help="only better / worse / equal (after the reasoning) can be generated")
    st.caption("a run keeps its settings: other layout / score / reason / views / scale / prompt -> another run name")
    job = jobs().get((ex.name, run_name))
    running = bool(job and job["thread"].is_alive())
    st.session_state["was_running"] = running                     # (the live view reruns the page when it ends)
    c = st.columns(2)
    if c[0].button("start", type="primary", disabled=running, width="stretch"):
        try:
            start(ex, run_name, url, int(n), int(scale), int(conc), grammar, rater, layout, score, reason, float(margin), views); st.rerun()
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
        pv = "xy" if views == "one" else views
        if views == "one":
            st.caption("one per pair: the view sentence changes with the pair's view (shown: xy)")
        s_, q_ = prompts(layout, reason, ex.panels, pv)
        st.text(s_ + "\n\n" + q_)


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
    st.caption(f"settings: layout {lay} · score {sc} · views {vw} · reason {'on' if rs.get('reason') else 'off'} · upscale {rs.get('scale')}"
               + (f" · margin {rs.get('margin')}" if sc == "probs" else "") + f" · model {rs.get('model')}")
    last = js[-1]; g = ex.groups[last["group"]]
    pr = last.get("probs")
    lv = last.get("view", "all")
    st.markdown(f"**last call** · {g.data_version} · {g.sample} · {lv} · `{last['verdict']}` for {first_name}"
                + (f" · p(better / worse / equal) {pr['better']:.2f} / {pr['worse']:.2f} / {pr['equal']:.2f} (mass {pr['mass']:.2f})" if pr else "")
                + f" · {last['seconds']:.1f} s")
    st.caption(f"1st = {ex.label(last['first'])} · 2nd = {ex.label(last['second'])} · raw: {last['raw']}")
    i1, i2 = compose(g.images[last["first"]], 1, view=lv), compose(g.images[last["second"]], 1, view=lv)
    if lay == "pair":                                                # what the model sees
        st.image(side_by_side(i1, i2), width="stretch")
    else:
        c = st.columns(2)
        c[0].image(i1, caption="Prediction 1", width="stretch"); c[1].image(i2, caption="Prediction 2", width="stretch")
    votes = run.votes(js, rater=rater)
    cs = stats.call_stats(js, sc); ps = stats.pair_stats(votes)
    m = st.columns(8)
    m[0].metric(f"{'A' if lay == 'pair' else '1st'} better", f"{cs['better']:.0%}",
                help="of all single calls, uncorrected (probs: the most probable word -- the votes use the order-corrected pref "
                     "instead); no position bias: ~ as often as worse")
    m[1].metric("worse", f"{cs['worse']:.0%}")
    m[2].metric("equal", f"{cs['equal']:.0%}")
    m[3].metric("invalid", f"{cs['invalid']:.0%}")
    m[4].metric("orders agree", f"{ps['agree']:.0%}" if ps else "--", help="words: consistent verdicts in both orders (equal / equal included); probs: both orders point the same way once the position bias (the mean log-odds of the data version) is removed")
    m[5].metric("agree on a winner", f"{ps['decisive']:.0%}" if ps else "--",
                help="both orders pick the same prediction: the pairs that say something about quality")
    if ps.get("pref_abs") is not None:
        m[6].metric("mean |pref|", f"{ps['pref_abs']:.2f}", help="probs: how strongly the order-corrected preference points one way")
        m[7].metric("position bias", f"{ps['bias']:+.2f}", help="probs: mean log-odds ln P(better) - ln P(worse) of the first one "
                                                              "over both orders; cancelled in pref")
    else:
        m[6].metric("s / call", f"{cs['seconds']:.1f}")
    pct = ("1st better", "equal", "orders agree", "chance", "± (95 %)", "agree on a winner")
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
    st.download_button("votes.csv (for the viewer's import)", votes[["a", "b", "winner", "rater", "time", "comment"]].to_csv(index=False),
                       f"{ex.name}_{run_name}_votes.csv", "text/csv", disabled=not len(votes))


live()
