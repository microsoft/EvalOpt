# EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback

*Optimize an evaluator for open-ended tasks from pairwise human preferences without changing model weights.*

[![arXiv](https://img.shields.io/badge/arXiv-2612.02431-b31b1b.svg)](https://arxiv.org/abs/2612.02431) [![Project Page](https://img.shields.io/badge/Project-Page-2F80ED)](https://microsoft.github.io/EvalOpt/) [![Overview](https://img.shields.io/badge/Overview-docs-FF6B35)](docs/overview.md) [![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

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

The [paper](https://arxiv.org/abs/2612.02431) ([overview](docs/overview.md)) reports results for 19 domains: structured visuals (slides, webpages, and slide decks), images and 3D, text generation (summarization, answering, translation, and dialogue), and automated research (research ideas, ablation plans, and review judgments). With a separate evaluator optimized for each domain, average agreement with human preferences on held-out comparisons rose from **61.5% for the seed evaluators to 69.6% with EvalOpt**, 5.5 points above the strongest baseline (GEPA).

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
python scripts/evolve.py --seed configs/t2i_seed.json --pairs runs/mining/pairs.jsonl --out runs/t2i --discover 3
python scripts/trim.py --evaluator runs/t2i/final.json --out runs/t2i/trimmed.json
```

EvalOpt splits pairs by task so that fitting (FIT), checking each change (CHECK) and selecting the best version (CONFIRM) use separate tasks. `--fit`, `--check` and `--confirm` default to 1500 / 1000 / 1500 pairs; reduce them for smaller datasets. `--steps` sets the total budget of steps, and `--discover K` lets each discover direction take K screens (recommended: 3). A screen costs about 300 explanation calls plus one judge call per pilot, FIT and CHECK output. `scripts/trim.py` keeps the seed's questions and the added questions the program scores, asked in one call per output; check it with `scripts/evaluate.py` before use.

Results of single runs from a seed evaluator, on held-out test pairs (accuracy; gains in points with 95% input-clustered bootstrap intervals):

| Domain | Seed → evolved | Gain |
| --- | --- | --- |
| Text-to-image | .567 → .678 | +10.5 [+8.9, +12.0] |
| Web-page generation (screenshots + code) | .597 → .748 | +14.1 [+11.0, +17.2] |
| Image captioning (the image is part of the task) | .684 → .742 | +6.6 [+4.2, +9.1] |
| Web page from a screenshot (471 training pairs) | .709 → .709 | 0 |

Each gain holds on a second held-out set, and rerunning web pages and captions on another task split (`--split-seed`) reproduces it within 3 points. With only a few hundred pairs, expect validation to keep the seed. An evolved evaluator learns what *these* raters prefer: the text-to-image evaluator scored 7–8 points below its seed on a benchmark whose raters care mostly about following the prompt, so evolve on preferences from the population you will evaluate for.

### Critique-guided revision

```bash
python scripts/refine.py --evaluator runs/caption/final.json --inputs outputs.jsonl --out revised.jsonl \
  --cache runs/refine --domain "image caption"
```

The evaluator critiques each output (the observed levels that cost it the most score, with the task facts they refer to) and a generator revises it; `--same-length` asks the revision to keep the original length. Judged pairwise in both orders, revisions guided by evolved critiques beat those guided by seed critiques for image captions (67–85% across generators and length settings) and web pages (70–77%). Compare revisions pairwise: pointwise scores of revised outputs tend to bunch near the top.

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

Use `images` for a generated image or screenshots of a rendered page or slides. For a text output such as a summary, an answer, or source code, use `{"content": "..."}`. A candidate can include both `images` and `content`. When the task itself comes with images (the image to caption, the screenshot to reproduce), list them in the pair as `"task_images": [...]`; the task sheet, the judge and the evolving agent all see them. A mining pool groups candidates by task: `{"input_id": ..., "task": ..., "candidates": [{"images": [...]}, ...]}`.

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

An evaluator asks a judge questions about **one** output and adds up what the answers are worth. EvalOpt is a **depth-first search over hypotheses about where the evaluator is wrong**. Each direction takes up one hypothesis and deepens it step by step; every step is held to the same two checks:

- **M: is it implemented?** Does the evaluator now do what the hypothesis says, case by case? A correct final ranking alone does not answer this.
- **G: does it help?** On CHECK comparisons, are the decisions the change alters better significantly more often than worse (one-sided sign test), without harm elsewhere?

A step that passes both is confirmed; one not yet implemented, or with inconclusive G, is staged and refined; anything else is rolled back. When the direction ends, **validation** compares it with the best evaluator so far on CONFIRM, which no training decision sees (each further selection on the same CONFIRM must clear a stricter threshold, so trying many candidates does not select luck).

**Three kinds of hypothesis**, of different grain:

| Kind | Hypothesis | One step | M | G |
| --- | --- | --- | --- | --- |
| **Reweight** | The evaluator sees the right things but weighs them wrongly. | The agent states, for every observed field, whether and which way it counts; all strengths are fitted together on FIT. | Each rule scores the stated levels as stated. | CHECK, for the whole program. |
| **Discover** | People reward properties the evaluator does not observe, each too weak to show on its own. | A *screen*: explain 300 FIT disagreements, write 24 questions about one output from the recurring kinds, and keep those that pass M and G. After K screens, everything kept is weighed with **one common strength**, so weak signals add up without a weight to overfit for each. | Per question: the judge's answers separate outputs (questions one answer dominates on a 100-output pilot are rewritten). | Per question: it fixes more decisions than it breaks on FIT and again on CHECK. For the weighed pool: CHECK. |
| **Correct** (used when `--discover` is 0) | One property is missing or misread. | The agent proposes one rule, a new field or a revised field for the error class a residual analysis points to, citing example errors. | A blind second reader agrees with the judge on the cited examples, and the rule scores them as stated. | CHECK, inside and outside the error class. |

**Choosing the next direction.** After a direction whose change was selected, the search goes deeper in the same kind, from the new best evaluator. Otherwise it moves to the next kind (reweight, then discover or correct). Reweight and discover try again only if the evaluator has changed since they last started. Correct moves on to the next error class. The search stops when no kind has anything left to try.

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

Each attempt is recorded with its change, both checks, and whether the proposed distinction predicts rater choices beyond the existing score margin. The agent reads this history before proposing again, and a rule the evidence went against is refused if proposed again unchanged.

## Project Structure

```text
evalopt/
  evaluator.py           # Task sheet -> observations -> preference program; batched, cached collection
  program.py             # Preference program and its utility shapes
  mining.py              # Disagreement-based selection, blinded annotation and adjudication
  directions.py          # Error classes, residual report, field quality, association test, rule fitting
  evolve.py              # The depth-first search: directions, steps, W / R / B, choosing the next direction
  propose.py             # Reweight and correct: changes the agent proposes, and their implementation check (M)
  discover.py            # Discover: explanations, screened questions (M, G per question), weighing the pool
  verify.py              # G on CHECK and validation on CONFIRM
  records.py             # What attempts showed, the history the agent reads, refused changes
  data.py                # Pairs, task-disjoint splits, metric, bootstrap and sign test
  llm.py                 # OpenAI-compatible JSON-schema client with an on-disk cache
scripts/                 # mine.py, evolve.py, evaluate.py, trim.py, refine.py
configs/                 # Seed evaluator for text-to-image and an example mining config
docs/                    # Paper overview and figures
tests/                   # Offline tests with a simulated model
```

To use your own dataset, configure the pool `loader`, `python` signals (`"callable": "package.module:function"`), a `preference_loader` for existing preferences, and annotation `questions` in the mining config.

For development, install `pytest` and run `python -m pytest`. The tests use a simulated model and need no API access.

## Citation

```bibtex
@misc{tian2026evalopt,
  title         = {EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback},
  author        = {Tian, Muzhao and Cheng, Anzhe and Zeng, Zezi and Yang, Yifan and Li, Yan and Gao, Xin and Huang, Zisu and Xu, Jingwen and Cheng, Mingxi and Liu, Bei and Qiu, Kai and Dai, Qi and Chen, Dong and Dong, Yue and Zheng, Xiaoqing and Luo, Chong},
  year          = {2026},
  eprint        = {2612.02431},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.02431}
}
```

## License

EvalOpt is licensed under the [MIT License](LICENSE). See [SECURITY.md](SECURITY.md) to report a security issue and [SUPPORT.md](SUPPORT.md) for support. This project follows the [Microsoft Open Source Code of Conduct](CODE_OF_CONDUCT.md).