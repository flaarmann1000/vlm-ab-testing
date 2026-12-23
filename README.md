# vlm-ab-testing

Automated A/B tests of the neural-saft vessel predictions with a vision LLM (Qwen3-VL-8B-Instruct, GGUF Q8_0) on a
local `llama-server`. The predictions come from the saftview viewer (A/B page, tab "external test"); the votes go back
into the viewer (same tab, "import votes"), where the key turns the anonymous ids into checkpoints and the Elo ranking
of the results tab includes them.

## Setup

```
pip install -r requirements.txt
llama-server -hf Qwen/Qwen3-VL-8B-Instruct-GGUF:Q8_0 --host 127.0.0.1 --port 8080     # vision: the model's mmproj must be loaded
```

Copy the viewer's export into `data/ab_tests/` (gitignored):

```
data/ab_tests/ab_<time>/              the folder the viewer wrote (manifest.json + images/)
data/ab_tests/ab_<time>_key.json      optional: only so the debug UI shows model names; the votes never need it
```

## Run

Headless:

```
python -m vlm_ab.judge data/ab_tests/ab_<time> --pairs-per-group 30
```

Debug UI (start / stop, the current pair and the reply, position bias, order agreement, standings, latest calls):

```
streamlit run app.py
```

The UI runs the judge in the background and only reads the result files, so it also follows a headless run.

## What it does

- Per group (one data version x sample; only items of one group are comparable) `--pairs-per-group` pairs, balanced so
  every prediction appears about equally often. More pairs later: rerun with a larger number; judged pairs are kept.
- Each prediction is one image: the top view (xy) above the two side views (xz, yz), upscaled by `--scale` (nearest).
- Every pair is judged in both orders (first = a, then first = b); the model says `better` / `worse` / `equal` for the
  first one (constrained by a grammar, `--no-grammar` to switch that off; a reply without one of the words is recorded
  as `invalid`, never guessed).
- The prompt: `prompts/system.md` (what "better" means), `prompts/layout_*.md` (what the image shows),
  `prompts/question.md` / `question_reason.md`.

### Options (each combination is its own `--run`)

| option | values | what it does |
|---|---|---|
| `--layout` | `separate` (default) | two images, "Prediction 1" and "Prediction 2" |
| | `pair` | one image, A (left) and B (right): no multi-image order effect; left / right is still swapped by the second order |
| `--score` | `words` (default) | the verdict word per order; both orders agree -> that verdict, else equal |
| | `probs` | the probabilities of better / worse / equal per order (logprobs at the verdict token) as log-odds L = ln P(better) - ln P(worse) of the first one (log-odds keep differences when P(better) saturates near 1 in both orders); pref = (L1 - L2) / 2 > 0: a is better; a constant position bias cancels; \|pref\| <= `--margin` (0.25) -> equal. "1st better" in the UI stays the raw, uncorrected answer; "orders agree" is measured after removing the data version's mean L (chance: 50 %) |
| `--views` | `all` (default) | each prediction as its three projections stacked (xy above xz above yz) |
| | `one` | a single projection per pair, the same in both orders; the pairs of a group are spread evenly over xy / xz / yz (stored in plan.json). The UI adds a per-view table: which projection lets the judge tell the predictions apart |
| | `xy` / `xz` / `yz` | always this projection |
| `--reason` | off / on | one or two sentences on the differences, then `Verdict: ` and the name of the better one (`A` / `B`, or `1` / `2`) or `equal`; stored as better / worse / equal about the first one. (A bare `better` after a comparison came out for whichever one the reasoning favoured.) |

The system prompt describes what is shown: the layout, the views and the panel type of the export (alpha composite: colour = depth; MIP: grey maximum intensity projection, read from the export's manifest).

What the UI shows to judge a setup: "1st better" vs "worse" over the single calls (equal shares: no position bias),
"orders agree" (consistent verdicts, equal / equal included), "agree on a winner" (both orders pick the same prediction:
the pairs that carry information), and with `probs` the mean |pref| and the mean position bias.

## Results

```
data/ab_results/<export>/<run>/run.json            server, model, scale, grammar, prompt hash
data/ab_results/<export>/<run>/plan.json           the pairs per group
data/ab_results/<export>/<run>/judgements.jsonl    one line per call: group, first, second, verdict, raw reply, seconds, time
data/ab_results/<export>/<run>/votes.csv           a, b, winner (A | B | tie), rater, time, comment, view -> the viewer's import
```

A rerun resumes (skips every call in `judgements.jsonl`). A run is tied to its settings: another prompt, scale, model or
grammar setting needs another `--run` name, so verdicts of different setups never mix. Importing `votes.csv` again in
the viewer adds only the new votes.

## Without a model

`python tools/mock_server.py --port 8090` answers like llama-server (random verdicts with a position bias) to test the
pipeline: `--server http://127.0.0.1:8090`. `VLM_AB_DATA` points at another data folder.
