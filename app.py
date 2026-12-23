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
from vlm_ab.judge import Run, compose, prompts, run_all, settings_of

st.set_page_config(page_title="VLM A/B judge", layout="wide")


@st.cache_resource
def jobs() -> dict:
    return {}                                                        # (export, run) -> job dict (thread, stop, error, ...)


def start(ex, run_name, url, n, scale, conc, grammar, rater):
    key = (ex.name, run_name)
    job = jobs().get(key)
    if job and job["thread"].is_alive():
        st.warning("already running"); return
    server = Server(url, grammar=grammar)
    props = server.check()                                           # raises: shown below
    system, question = prompts()
    run = Run(ex, run_name)
    plan = run.prepare(n, settings_of(server, props, scale, system, question))
    todo = run.tasks(plan)
    job = dict(stop=threading.Event(), error=None, done=0, todo=len(todo), rater=rater)

    def work():
        try:
            run_all(run, server, todo, scale, conc, stop=job["stop"], on_result=lambda r: job.__setitem__("done", job["done"] + 1))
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
    grammar = st.toggle("constrain the reply (grammar)", True, help="only better / worse / equal can be generated")
    job = jobs().get((ex.name, run_name))
    running = bool(job and job["thread"].is_alive())
    st.session_state["was_running"] = running                     # (the live view reruns the page when it ends)
    c = st.columns(2)
    if c[0].button("start", type="primary", disabled=running, width="stretch"):
        try:
            start(ex, run_name, url, int(n), int(scale), int(conc), grammar, rater); st.rerun()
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
        s_, q_ = prompts()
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
    last = js[-1]; g = ex.groups[last["group"]]
    st.markdown(f"**last call** · {g.data_version} · {g.sample} · `{last['verdict']}` for Prediction 1 "
                f"(raw: `{last['raw']}`, {last['seconds']:.1f} s)")
    c = st.columns(2)
    for col, it, tag in ((c[0], last["first"], "Prediction 1"), (c[1], last["second"], "Prediction 2")):
        col.image(compose(g.images[it], 1), caption=f"{tag}: {ex.label(it)}", width="stretch")
    votes = run.votes(js)
    cs = stats.call_stats(js); ag = stats.agreement(votes)
    m = st.columns(6)
    m[0].metric("Prediction 1 better", f"{cs['better']:.0%}", help="of all single calls; no position bias: ~ as often as worse")
    m[1].metric("worse", f"{cs['worse']:.0%}")
    m[2].metric("equal", f"{cs['equal']:.0%}")
    m[3].metric("invalid", f"{cs['invalid']:.0%}")
    m[4].metric("orders agree", "--" if ag is None else f"{ag:.0%}", help="of the pairs judged in both orders")
    m[5].metric("s / call", f"{cs['seconds']:.1f}")
    c = st.columns([2, 3])
    with c[0]:
        st.markdown("**standings** (combined votes" + (", by model)" if ex.key else ", by item id: add the key for model names)"))
        el = stats.elo(votes, ex.label)
        st.dataframe(el.style.format({"elo": "{:.1f}", "score": "{:.2f}"}), hide_index=True, width="stretch", height=420)
    with c[1]:
        st.markdown("**latest calls**")
        t = pd.DataFrame(js[-200:][::-1])
        t["data version"] = t["group"].map(lambda x: ex.groups[x].data_version)
        t["1"] = t["first"].map(ex.label); t["2"] = t["second"].map(ex.label)
        st.dataframe(t[["time", "data version", "1", "2", "verdict", "raw", "seconds"]], hide_index=True, width="stretch", height=420)
    st.download_button("votes.csv (for the viewer's import)", votes.drop(columns="group").to_csv(index=False),
                       f"{ex.name}_{run_name}_votes.csv", "text/csv", disabled=not len(votes))


live()
