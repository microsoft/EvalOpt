# EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback

*Optimize an evaluator for open-ended tasks from pairwise human preferences without changing model weights.*

[![Project Page](https://img.shields.io/badge/Project-Page-2F80ED)](https://microsoft.github.io/EvalOpt/) [![Overview](https://img.shields.io/badge/Overview-docs-FF6B35)](docs/overview.md) [![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

EvalOpt is a Python tool that revises a domain-specific seed evaluator using human preferences over pairs of outputs. It returns a reusable JSON evaluator spec that scores each output independently: the evaluator extracts requirements from the task, records observations about the output, and applies scoring rules to those observations. Both the evaluator and the evolving agent see the candidate’s text, images, or both.

EvalOpt selects pairs where evaluation signals disagree. An agent uses the labeled pairs to revise observation definitions and scoring rules. For each proposed correction, it checks execution records to verify that the evaluator recorded the intended distinction and used it in scoring. A separate check measures whether the resulting rankings better match human preferences. This lets the agent repair an incomplete correction without mistaking it for an ineffective one.

<p align="center">
  <img src="docs/overview-assets/02_overview.png" alt="EvalOpt: preference mining, evaluator evolution and applications" width="860"/>
</p>
<p align="center"><em>Preference mining selects the comparisons worth labeling; evaluator evolution revises the evaluator with the base model fixed; the evolved evaluator selects, critiques and rewards outputs.</em></p>

With this repo, you can:

- **Collect preferences:** select pairs of candidate outputs where evaluation signals disagree, reuse existing human labels, and generate blinded questions for unlabeled pairs.
- **Evolve an evaluator:** start from a seed spec for your domain and labeled pairs, inspect the record of revisions and checks, and reuse the best validated spec from `final.json`.
- **Evaluate on held-out tasks:** compare the seed and revised evaluators using vote-weighted agreement and accuracy, with bootstrap intervals.

The [paper overview](docs/overview.md) reports results for 19 domains: structured visuals (slides, webpages, and slide decks), images and 3D, text generation (summarization, answering, translation, and dialogue), and automated research (research ideas, ablation plans, and review judgments). With a separate evaluator optimized for each domain, average agreement with human preferences on held-out comparisons rose from **61.5% for the seed evaluators to 69.6% with EvalOpt**, 5.5 points above the strongest baseline (GEPA).

<p align="center">
  <img src="docs/overview-assets/03_main_results.png" alt="Results across 19 domains" width="860"/>
</p>
<p align="center"><em>(a) The 19 domains. (b) Test accuracy as search budget increases, against SkillOpt, GEPA and Meta-Harness. (c) Accuracy per domain.</em></p>

## Video

<p align="center">
  <a href="https://microsoft.github.io/EvalOpt/video.html">
    <img src="docs/media/evalopt-video-poster.jpg" alt="EvalOpt video (73 s): click to play" width="860"/>
  </a>
</p>
<p align="center"><em>Video (73 s, English narration, English and Chinese subtitles): click the image to watch it on the project page.</em></p>

---

## Quick Start

### Setup

From the repository root, use Python 3.10 or newer:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

### Environment variables

```bash
export EVALOPT_BASE_URL="https://api.openai.com/v1"
export EVALOPT_API_KEY="your-api-key"
export EVALOPT_MODEL="gpt-4o"
```

Use an OpenAI-compatible endpoint that supports JSON-schema output. If candidates include images, the endpoint must also support image input. Requests send the task text and the candidate’s text, images, or both to the configured provider.

- If `EVALOPT_API_KEY` is not set, EvalOpt uses `OPENAI_API_KEY`.
- `EVALOPT_MODEL` sets the default for both the evaluator and the evolving agent. Override it with `"model"` in the evaluator spec or `--model` for the agent. For reasoning models, use `"effort"` in the spec and `--effort` for the agent.
- `EVALOPT_MAX_CONCURRENCY` caps requests in flight (default `32`).

### Collect preferences

If you already have preference pairs, skip to the next step. Otherwise, start with `configs/mining.example.json`: point `pool` to your data and replace the placeholder `my_project.signals` functions with your own signals, or remove them.

```bash
python scripts/mine.py select --config configs/mining.example.json --out runs/mining
# answer runs/mining/annotation/questions.jsonl with your annotation tool:
#   {"question_id": "...", "rater": "r1", "answer": "A" | "B" | "tie", "adjudicator": false}
python scripts/mine.py ingest --out runs/mining --answers answers.jsonl
```

`select` scores candidate outputs for each task. It selects pairs where signals disagree about the same quality dimension, plus a random group of anchor pairs. Signals guide **which pairs to ask about**, not which candidate wins: `select` uses compatible existing preferences where available and writes blinded questions for the rest. `ingest` adjudicates the answers and writes `runs/mining/pairs.jsonl`.

<p align="center">
  <img src="docs/overview-assets/05_annotation_yield_en.png" alt="Annotation yield of disagreement-based selection" width="760"/>
</p>
<p align="center"><em>In the paper's slide study, disagreement-based selection yields 37% more decisive labels than random selection at the same annotation budget (324 vs. 236 of 400 questions).</em></p>

### Evolve an evaluator

The repository ships one example seed evaluator, `configs/t2i_seed.json`, for text-to-image tasks. The command below uses that example. For another domain, supply a seed spec in the same format and use `--domain` to name the kind of outputs you are evaluating.

```bash
python scripts/evolve.py --seed configs/t2i_seed.json --pairs runs/mining/pairs.jsonl --out runs/t2i
```

EvalOpt splits pairs by task so that fitting scoring utilities (FIT), checking corrections (CHECK), and selecting the best version (CONFIRM) use separate tasks. `--fit`, `--check` and `--confirm` default to 1500 / 1000 / 1500 pairs. For smaller datasets, reduce these sizes while keeping enough comparisons in each split for its tests. `--steps` sets the total attempt budget; `--max-steps` limits attempts per direction.

### Screen and accumulate new questions

Corrections one at a time stop paying off once each remaining property moves only a few decisions: a single change of under a point cannot be told apart from judge noise. Screening finds many such properties and weighs them together:

```bash
# continue from the evolved evaluator; N = number of entries in "validations" of runs/t2i/state.json
python scripts/evolve.py --seed runs/t2i/final.json --pairs runs/mining/pairs.jsonl --out runs/t2i_screen \
  --screen 2 --no-profile --prior-validations N
python scripts/trim.py --evaluator runs/t2i_screen/final.json --out runs/t2i_screen/trimmed.json
```

Use the same pairs and split sizes as the earlier run, so that CONFIRM stays the same split and `--prior-validations` counts the selections already made on it.

1. **Explain many errors.** The agent explains `--screen-explain` (default 300) FIT pairs the evaluator gets wrong, one pair at a time: what about the preferred output people chose, as something a judge could see in that output alone.
2. **Write candidate questions.** The agent groups the explanations into kinds and writes `--screen-size` (default 24) questions, at least half about the most frequent kinds. A question is a three-level quality (`low / medium / high`) or a yes/no check about one output.
3. **Keep the ones that fix decisions.** The judge answers all candidates on FIT and CHECK in one call per output. Each question is added to the current program on its own; which answer people favour and how strongly are chosen on FIT, not taken from the proposal. It joins the pool if the decisions it fixes outnumber those it breaks on FIT (sign test, `--screen-p`) and again on CHECK.
4. **Weigh the pool together.** Once `--pool-min` new questions are pooled, they are added with one common strength fitted on FIT, so many weak questions add up without a separate weight to overfit each. The aggregate is checked on CHECK and validated on CONFIRM like any other change.

The agent sees every question screened so far, how often the judge gave each answer, and the decisions it fixed, so later screens rewrite saturated or vague questions. `--resume-from` carries the pool and the screening record from an earlier run (for a further screening run, start from its `final.json` and pass its `state.json`). `--explain-from uncertain` explains the pairs the evaluator is least sure about instead of its errors, `--explain-sets k` explains sets of k pairs at once, and `--explain-aware` shows the explainer the fields already in use.

`scripts/trim.py` keeps the seed's questions and only the added questions the program scores, asked in one call per output; check it with `scripts/evaluate.py` before you use it. Each screen costs about `--screen-explain` explanation calls, one screening call and one judge call per FIT and CHECK output.

In our experiments, screening and aggregation improved held-out accuracy by about 3 points on a text-to-image preference set (two accumulated steps) and by about 2 points on web-page generation; these gains were confirmed on held-out test pairs.

### Evaluate on held-out pairs

```bash
python scripts/evaluate.py --evaluator configs/t2i_seed.json --evaluator runs/t2i/final.json \
  --pairs heldout.jsonl --cache runs/eval
```

The first evaluator is the baseline. Each subsequent evaluator is compared with it using vote-weighted agreement and accuracy, with bootstrap intervals clustered by input. Evaluators that share a task sheet and observation groups reuse the same cached calls.

### Input format

Supply preference pairs as one JSON object per line. This example compares text-to-image outputs:

```json
{"pair_id": "p1", "input_id": "task-17", "task": "A red fox in fresh snow at dawn",
 "winner": {"images": ["imgs/a.png"]}, "loser": {"images": ["imgs/b.png"]}, "human_share": 0.78}
```

`human_share` is the share of raters who preferred the winner. It is optional; without it, the metric is accuracy. Evolution itself learns from the label only (which output was preferred); `human_share` is used only when evaluating with `scripts/evaluate.py`.

Use `images` for a generated image or screenshots of a rendered page or slides. For a text output such as a summary, an answer, or source code, use `{"content": "..."}`. A candidate can include both `images` and `content`. A mining pool groups candidates by task: `{"input_id": ..., "task": ..., "candidates": [{"images": [...]}, ...]}`.

### Output

Use a fresh output directory for each new run. Evolution writes the following under `--out`:

| Output | Contents |
| --- | --- |
| `final.json` | The best evaluator selected through validation, not necessarily the last revision |
| `state.json` | Each direction and attempt, both checks, lessons, W / R / B versions, and validation results |
| `cache/` | Task sheets, observations, and agent calls that later runs can reuse |

## How it works

<p align="center">
  <img src="docs/overview-assets/01_teaser.png" alt="Depth-first evaluator evolution" width="860"/>
</p>
<p align="center"><em>A human prefers the slide with the clearer main message; the initial evaluator rewards the richer one. Switching to a new direction after every unconfirmed revision leaves the correction unfinished; depth-first evolution keeps the direction until the correction is implemented and then tests whether it helps.</em></p>

1. **Find a recurring error.** On the preference pairs, look for an observation the evaluator underuses or a task condition where it often picks the wrong output or calls a tie.
2. **Choose a correction.** The agent cites examples, states what it thinks matters to raters, and specifies what the judge should record. This is a *direction*: it might need a new observation, a clearer definition of an existing one, or a different scoring rule.
3. **Check the implementation.** On each cited example, did the judge record the intended distinction? Did the scoring rule use it as specified? A correct final ranking alone doesn’t answer either question. If the trace shows the correction is incomplete, the agent can repair it within the same direction.
4. **Check the effect.** On CHECK comparisons, a one-sided sign test compares rankings that improved with rankings that got worse. The check also looks for harm outside the targeted errors. Inconclusive evidence leaves room for refinement; evidence against the correction ends the direction.
5. **Select the best evaluator.** Validation compares the working version with the best retained version without exposing case-level validation results to the agent. The next direction starts from the best version and carries forward lessons from earlier attempts, including rollbacks.

<p align="center">
  <img src="docs/overview-assets/06_direction_flow_updated.png" alt="EvalOpt direction flow" width="780"/>
</p>

### What changes in the evaluator

EvalOpt revises the evaluator using comparisons, but the evaluator needs only the task and a single output at scoring time. The table illustrates the spec using the [text-to-image seed evaluator](configs/t2i_seed.json).

| Part | Role |
| --- | --- |
| **Task sheet** | Records the category, intended style, required elements, and other requirements from the task alone. Every candidate for that task uses the same sheet. |
| **Observations** | Describe one output using defined levels, such as `missing_major_elements: 0 / 1 / 2 / 3+`. A field can be assessed at full resolution or at a glance. |
| **Preference program** | Assigns a utility to each observed value. Rules can apply generally (`sharpness_detail: 0 -2 ... 4 +2`) or under a task condition (`saturation when category in [landscape_nature]: 0 -1 ... 4 +1`). |

The field definitions supply the observation prompts. The agreement metric uses the *ordering* of scores: a decision earns the share of raters who agree with it, or 0.5 for a tie. Widening a score gap without changing the decision earns nothing extra.

### What happens to a revision

Within a direction, EvalOpt keeps a working version (**W**) and a reference for comparison and rollback (**R**). Validation separately selects the best version (**B**). For each candidate **C**:

| Decision | When | Update |
| --- | --- | --- |
| **Confirm** | Implementation and effectiveness checks pass | `W = R = C` |
| **Stage** | Implementation has not yet passed or effectiveness is inconclusive, within the stage limit | `W = C` |
| **Roll back** | Otherwise | `W = R` |

The agent retains the evidence even when it discards the edit. Each attempt records the change, both checks, and whether the proposed distinction predicts rater choices beyond the evaluator’s existing score margin (a Cochran-Mantel-Haenszel test stratified by margin). Lessons keep the supporting example, where the finding applies, its exceptions, and judgments to preserve. The agent sees this history before proposing another change, and a scoring rule that the evidence went against is refused if proposed again unchanged.

### What is new in this version

The search is the same depth-first loop; these parts were added or tightened:

- **Choosing directions.** The first direction re-weighs all observation fields together (a *profile*), and it is taken up again whenever the selected evaluator gains a field. Later directions come from a residual analysis of the current errors on FIT: accuracy by margin band and by task condition, how ties arise, how often each field sides with raters, and stratified error examples with each field's contribution and the judge's own evidence. The agent diagnoses each example (observation error, missing property, or weighting) before proposing a correction.
- **Implementation check.** A blind second reader, who sees both outputs but not which one was preferred, re-reads the cited examples; the judge must agree with it. When the judge, seeing one output at a time, puts two outputs at the same level that the blind reader separates, the check reports that the scale saturates at that level, so the agent can split the level instead of dropping the idea.
- **Validation.** Each further selection on the same CONFIRM split must clear a stricter threshold, so that comparing many candidates against one validation set does not select a lucky one (`--no-spend` keeps one fixed threshold).
- **Labels only.** Evolution uses which output was preferred, not the vote shares.
- **Screening and accumulation.** Explanations of many errors lead candidate questions; questions that fix decisions on their own are pooled and weighed together with one strength (see above).
- **Images and text.** When a candidate has both images and text (for example a web page's screenshots and its source), the judge sees both.

## Project Structure

```text
evalopt/
  evaluator.py           # Task sheet -> observations -> preference program; batched, cached collection
  program.py             # Preference program and its utility shapes
  mining.py              # Disagreement-based selection, blinded annotation and adjudication
  directions.py          # Error classes, residual report, field quality, association test, rule fitting
  evolve.py              # Depth-first evolution: directions, checks, W / R / B, lessons, screening, validation
  data.py                # Pairs, task-disjoint splits, metric, bootstrap and sign test
  llm.py                 # OpenAI-compatible JSON-schema client with an on-disk cache
scripts/                 # mine.py, evolve.py, evaluate.py, trim.py
configs/                 # Seed evaluator for text-to-image and an example mining config
docs/                    # Paper overview and figures
tests/                   # Offline tests with a simulated model
```

To use your own dataset, configure the pool `loader`, `python` signals (`"callable": "package.module:function"`), a `preference_loader` for existing preferences, and annotation `questions` in the mining config.

For development, install `pytest` and run `python -m pytest`. The tests use a simulated model and need no API access.

## License

EvalOpt is licensed under the [MIT License](LICENSE). See [SECURITY.md](SECURITY.md) to report a security issue and [SUPPORT.md](SUPPORT.md) for support. This project follows the [Microsoft Open Source Code of Conduct](CODE_OF_CONDUCT.md).