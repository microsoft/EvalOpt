# EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback

## Overview

People can often tell which of two outputs is better without being able to specify a procedure that makes the same judgment. EvalOpt learns such procedures from human preferences by revising an evaluator's prompts, tools, and scoring rules while keeping its base-model weights fixed.

The framework combines disagreement-based preference mining with depth-first evaluator evolution. The first identifies comparisons worth asking humans to judge; the second develops a chosen correction across the revisions needed to implement it. The key distinction is between a correction that has not been implemented correctly and one that is correctly implemented but does not help. Execution records guide that decision, while validation separately selects the best evaluator to retain. This lets the agent learn from an unsuccessful revision without keeping it as the final evaluator.

## 1. Motivation

Open-ended evaluation depends on how an output will be used. A summary may need to balance completeness against brevity, while a slide for live discussion may need to prioritize a clear message over additional detail. Neither more information nor a higher score on an individual quality dimension necessarily makes an output better. An evaluator must recognize the relevant evidence and weigh it in the context of the task, which is why proxy metrics and model-based judgments can disagree with human preferences.

Human feedback offers a way to improve those judgments, but it leaves two problems to solve. With a limited annotation budget, the system must choose comparisons that reveal useful errors rather than repeatedly ask about easy or redundant cases. Once a preference is available, it must work out how to change the evaluation procedure: the preferred output alone does not specify which evidence was missed, which criterion was misapplied, or how scoring should change. EvalOpt addresses these problems together, selecting informative comparisons and using execution records to turn their feedback into concrete corrections.

### Example: Slides for Live Discussion

![Paper Figure 1: A slide-evaluation disagreement and two approaches to developing a correction](overview-assets/01_teaser.png)

*Figure 1. A human preference identifies an evaluation error, but correcting it can require several revisions before accuracy improves.*

Consider a quarterly-review slide about growth and margin pressure. Artifact A makes the main conclusion easy to find, whereas Artifact B contains more analysis and charts but divides the reader's attention. The human prefers A for live discussion; the initial evaluator instead rewards B's additional detail. A possible correction is to penalize extra content when it obscures the main message.

Writing that rule into a prompt does not ensure that it takes effect. The evaluator might identify the distracting content but fail to use that observation in scoring, or apply a different penalty from the one specified. In either case, an unchanged ranking shows that the attempt has not succeeded, but does not yet show that the proposed rule is unhelpful. Switching immediately to a different issue, such as color, would leave the correction unfinished.

EvalOpt therefore keeps the same direction while repairing its implementation and preserves what each attempt reveals, even after rollback. Once the rule is correctly implemented, the metric determines whether it helps. Changing the rule to seek a different effect then starts a new direction. This is the purpose of depth-first evolution: give a correction the revisions needed to implement it, while keeping implementation progress separate from evidence of effectiveness.

## 2. Method

EvalOpt turns selected human preferences into revisions of an executable evaluator. The loop connects comparison selection, diagnosis, implementation, and version selection so that feedback from one attempt can guide the next.

![Paper Figure 2: Preference mining, evaluator evolution, and downstream applications](overview-assets/02_overview.png)

*Figure 2. Collect human feedback, revise the evaluator, and use it for output selection, revision, or training.*

### 2.1 Selecting Useful Comparisons

Disagreement helps identify where human feedback may be most useful. EvalOpt prioritizes candidate pairs for which evaluation signals disagree about the same quality dimension: conflicting judgments about clarity are compared with each other, not with judgments about completeness. Signals that share a model or underlying metric contribute at most one vote per group and dimension, so correlated signals do not dominate selection.

The selected comparisons also include a random anchor group, which can reveal errors that the existing signals share. Disagreement determines which comparisons to query, not which output is better; the target ordering comes from compatible existing human preferences or new blinded annotation.

### 2.2 Finding the Cause of an Error

EvalOpt represents the evaluator as an editable program containing prompts, rubrics, tools, and scoring rules. When its ranking disagrees with a training preference, the agent inspects the execution trace to locate the problem: did the evaluator obtain the relevant evidence, interpret it correctly, and use it in scoring? A human explanation can suggest a correction, but the trace helps identify what the program must actually do differently.

The agent then revises the relevant parts of the program and tests the correction on training comparisons. This separates diagnosing an error from merely rewriting a prompt in response to a lower score. At deployment, the resulting evaluator scores each output independently using the task, the output, and permitted evidence; it does not need the human preference for that comparison.

### 2.3 Revising the Evaluator and Reusing Lessons

A **direction** consists of a problem to fix and a proposed correction. Revisions complete or repair that correction. Changing the problem or the correction starts a new direction, including changing an already correctly implemented correction to seek further gains.

Each attempt records what the evaluator did, which rankings changed, and where the correction failed. These observations guide the next revision and remain available after rollback. When a new direction begins, the agent starts from the best evaluator selected through validation and uses the earlier results to choose and implement the next correction.

![Choose a correction, revise and test, check the revision, and record results. Continue the same correction or start a new direction from the best validated evaluator and prior lessons.](overview-assets/06_direction_flow_updated.png)

*The green loop repairs the same correction. The orange loop starts a new direction from the best validated evaluator, using lessons from previous attempts. Section 2.4 specifies when a direction ends; version-management rules are given below.*

The loop maintains three evaluator versions:

- **W:** the working version being revised.
- **R:** the reference version used for comparisons and rollback within the current direction.
- **B:** the best version retained through validation.

The agent proceeds as follows:

1. **Start a direction.** Choose the problem and correction, set `W = R = B`, and fix the training comparisons. Define the implementation and effectiveness checks described in Section 2.4.
2. **Make and test a revision.** Identify what still needs to be implemented or repaired in `W`. Run the candidate `C` and compare it with its parent and `R` under matched training conditions.
3. **Decide which version to keep working on.** The controller handles the candidate as follows:

   | Decision            | What it does                                                                                                                                                         | State update               |
   | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
   | **Confirm**   | Adopt the candidate when it meets the required metric improvements against its parent and `R`, behaves as required, and preserves the specified correct judgments. | `W = R = C`              |
   | **Stage**     | Temporarily continue from a runnable, unconfirmed candidate that passes the rejection checks, within the exploration limits. Keep the existing rollback reference.   | `W = C`; `R` unchanged |
   | **Roll back** | Restore the reference when the candidate is rejected or temporary retention expires.                                                                                 | `W = R`                  |

   Rollback keeps the attempt's observations and does not by itself end the direction. If the direction continues, the next revision starts from the restored `R`.
4. **Turn observations into reusable lessons.** Keep a record of observed behavior, ranking changes, counterexamples, and open questions across revisions. The agent turns these records into lessons with a supporting example, an applicable context, exceptions, and judgments to preserve. It merges duplicates, resolves conflicts, and replaces outdated lessons.
5. **Continue or start a new direction.** Use the recorded evidence and the two checks in Section 2.4 to decide. When the direction ends, record why and archive its diagnostics. If budget remains, restart with `W = R = B`, using the latest validation-selected `B`, not the last working candidate.

Validation selects the final evaluator separately from these training decisions. At scheduled checkpoints, compare runnable `W` with `B`, including staged revisions, and update `B` when the selection criterion is met. The evolving agent receives the selection outcome and retained best score, not case-level validation records. **Search returns B.** Algorithm 1 and the paper's appendix give the exact checks and limits.

### 2.4 Deciding Whether to Continue a Direction

The agent first checks whether the chosen correction is fully and correctly implemented, then whether it improves the metric. Define both checks at the start of the direction:

- **Implementation check:** What must the evaluator do to show that the correction is complete and correct? Verify its behavior during execution, not just whether prompts or code were edited.
- **Effectiveness check:** What metric improvement should the correctly implemented correction produce? Specify the expected ranking improvements and the correct judgments to preserve.

Suppose the proposed rule lowers a slide's score when extra content makes its main message harder to find.

- **Implementation check:** Does the evaluator correctly identify these cases and apply the specified score penalty?
- **Effectiveness check:** Do the resulting rankings agree more often with human preferences?

Once the planned checks are complete, **Passed** means the stated requirement is met; **Not passed** means it is not.

| Implementation check | Effectiveness check | What to do next                                                                                   |
| -------------------- | ------------------- | ------------------------------------------------------------------------------------------------- |
| Not passed           | —                  | Continue implementing or repairing the chosen correction.                                         |
| Passed               | Passed              | The direction is useful; apply the candidate-retention rules in Section 2.3.                      |
| Passed               | Not passed          | The correctly implemented correction did not deliver the required improvement. End the direction. |

In the first row, scores are still recorded, but they do not determine whether the intended correction is useful until implementation passes. In the last row, changing the correction to seek a gain starts a new direction; it is not another implementation step in the old one.

A direction also ends when it is sufficiently developed, no useful implementation step remains, or the controller's rejection or resource limit is reached.

### 2.5 Discover Directions: Accumulating Weak Signals

The checks above apply to any hypothesis about where the evaluator is wrong. In this release, the depth-first search works on three kinds of hypothesis, of different grain:

- **Reweight:** the evaluator observes the right things but weighs them wrongly.
- **Correct:** one property is missing or misread (Sections 2.2 to 2.4).
- **Discover:** people reward properties the evaluator does not observe, each too weak to show as a single correction.

A discover direction deepens through *screens*. Each screen:

1. Explains a few hundred training disagreements one by one, naming what a judge could see in the preferred output alone.
2. Writes candidate questions about one output from the explanations that recur.
3. Holds each question to the same two checks:
   - **Implementation:** the judge's answers separate outputs. A question that one answer dominates on a small pilot is rewritten.
   - **Effectiveness:** added alone to the current evaluator, the question fixes more decisions than it breaks on the fitting split and again on the checking split, so its direction replicates. Each signal is weak on its own; whether they are strong enough is judged once they are weighed together. The answer people favour is learned from the data, not taken from the proposal.

When the direction ends, everything it kept is weighed with one common strength, so many weak signals add up without a separate weight to overfit each. The weighed pool then faces the same effectiveness check and validation as any other change.

The next direction follows one rule:

- After a selected change, the search continues with the same kind of hypothesis from the new best evaluator.
- Otherwise it moves to the next kind.
- A kind is tried again only once the evaluator has changed.
- The search stops when no kind has anything left to try.

## 3. Evaluation Agreement

### 3.1 Metric and Task Scope

C1 measures how often an evaluator's scores place two outputs in the reference order. References come from direct preferences or orderings derived from ratings and rankings. **Seed** is the initial evaluator, before optimization.

A separate evaluator is optimized for each of 19 domains:

- **Structured visuals:** slides, webpages, and slide decks; 5 domains.
- **Images and 3D:** captioning, generation, editing, and 3D tasks; 6 domains.
- **Text generation:** summarization, answering, translation, and dialogue; 5 domains.
- **Automated research:** research ideas, ablation plans, and review judgments; 3 domains.

All optimizers start from the same domain-specific Seed with matched feedback and search budgets.

### 3.2 Main Comparison

![Figure 3: task scope, search-budget curves, and per-domain accuracy for five methods](overview-assets/03_main_results.png)

*Figure 3. (a) The 19-domain task scope. (b) Accuracy as search budget increases. (c) Per-domain accuracy for Seed, SkillOpt, GEPA, Meta-Harness, and EvalOpt. The bar-chart axis starts at 50%, marked by a break.*

| Method                | Structured visual | Images and 3D | Text generation | Automated research |    Overall |
| --------------------- | ----------------: | ------------: | --------------: | -----------------: | ---------: |
| Seed                  |              61.7 |          58.6 |            67.6 |               57.0 |       61.5 |
| Learned signal fusion |              63.7 |          60.2 |            69.0 |               57.5 |       63.0 |
| SkillOpt              |              64.8 |          60.7 |            70.3 |               58.3 |       63.9 |
| GEPA                  |              64.7 |          61.6 |            69.4 |               59.3 |       64.1 |
| Meta-Harness          |              64.2 |          60.9 |            69.9 |               57.8 |       63.7 |
| **EvalOpt**           |          **70.6** |      **67.2** |        **74.6** |           **64.2** |   **69.6** |

*Source: paper Table 1. Learned signal fusion is included in the table only.*

EvalOpt reaches **69.6%** overall accuracy, improving over Seed by **8.0 percentage points** and over the strongest baseline, GEPA, by **5.5 points**. Gains span all four task families and range from **3.6 to 11.3 points** across individual domains.

Scores are percentages; “pp” means percentage points. Family means weight their domains equally, and the overall mean weights all 19 domains equally. Headline gains are calculated before rounding, so they may differ by 0.1 pp from subtracting rounded cells (69.6 − 61.5 = 8.1 versus 8.0); the per-domain gains below subtract the rounded table values.

<details>
<summary>Per-domain scores</summary>

| Domain | Seed | EvalOpt | Gain vs. Seed |
| ------ | ---: | ------: | ------------: |
| SV1    | 57.0 |    64.7 |         +7.7 pp |
| SV2    | 68.0 |    74.8 |         +6.8 pp |
| SV3    | 64.5 |    74.7 |        +10.2 pp |
| SV4    | 54.9 |    66.2 |        +11.3 pp |
| SV5    | 63.9 |    72.5 |         +8.6 pp |
| IG1    | 65.0 |    72.5 |         +7.5 pp |
| IG2    | 64.0 |    74.5 |        +10.5 pp |
| IG3    | 59.1 |    70.0 |        +10.9 pp |
| IG4    | 54.0 |    58.0 |         +4.0 pp |
| IG5    | 55.2 |    64.0 |         +8.8 pp |
| IG6    | 54.4 |    64.4 |        +10.0 pp |
| TG1    | 69.0 |    74.0 |         +5.0 pp |
| TG2    | 60.0 |    69.8 |         +9.8 pp |
| TG3    | 70.0 |    77.2 |         +7.2 pp |
| TG4    | 68.0 |    77.3 |         +9.3 pp |
| TG5    | 71.0 |    74.6 |         +3.6 pp |
| AR1    | 63.5 |    67.2 |         +3.7 pp |
| AR2    | 53.3 |    60.0 |         +6.7 pp |
| AR3    | 54.1 |    65.3 |        +11.2 pp |

*Source: paper Table A6.*

</details>

## 4. Search Analysis

Search analyses use **SV3, IG1, TG1, and AR1** (webpages, image captioning, summarization, and research ideas) with equal weight. On these four domains, full EvalOpt reaches **72.1%**.

![Figure 4: search ablations and downstream human preferences on four domains](overview-assets/04_search_and_downstream.png)

*Figure 4. (a) Accuracy change when one search component is changed, relative to full EvalOpt. (b) Tie-aware human preference for EvalOpt-guided outputs against Seed-guided outputs (Section 6).*

| Search strategy                                                  | Four-domain accuracy | Revisions per direction |
| ---------------------------------------------------------------- | -------------------: | ----------------------: |
| History retained; direction switching allowed after each revision |                67.4% |                     1.6 |
| Fixed patience per direction                                     |                68.2% |                     3.6 |
| **EvalOpt: diagnostic continuation**                             |            **72.1%** |                 **3.8** |

*Source: paper Table A8. All conditions use the same search limit of 100 units.*

EvalOpt exceeds fixed patience by **3.9 points** at a comparable depth (3.8 versus 3.6 revisions per direction), which supports using diagnostics to decide how to continue a direction; the comparison does not by itself isolate the cause of the gain. Changing one component at a time lowers accuracy by **5.0 points** when switching after the first unconfirmed revision, **4.5** without retained history, **4.1** without case-level feedback, and **4.0** without staged candidates.

## 5. Human Annotation Yield

The paper's SV1 slide study compares random selection with disagreement-based selection. Each condition selects **100 slide pairs**, requests **400 judgments**—100 overall and 300 dimension-specific—and allocates **900 individual ratings**, including adjudication.

Two independent raters answer each question; a third blinded rater resolves disagreements. A decisive label is an agreed preference for A or B, rather than a tie or unresolved judgment.

![Paper Table A11: Human annotation yield at matched budgets](overview-assets/05_annotation_yield_en.png)

*Figure 5. Annotation yield from Table A11. Outcome percentages use 400 requested questions as the denominator; yield per 100 ratings uses the allocated rating budget.*

Disagreement-based selection produces:

- **More decisive labels:** 324 versus 236, a **37.3% increase**; the decisive-label rate rises from **59% to 81%**.
- **Fewer ties:** 52 versus 144, reducing the tie rate from **36% to 13%**.
- **Higher yield per annotation budget:** **36.0 versus 26.2 decisive labels per 100 ratings**.

The improvement covers both overall preferences (**78 versus 54**) and dimension-specific preferences (**246 versus 182**).

## 6. Downstream Applications

The paper tests whether better evaluators also improve generated outputs, using blinded human preferences and independent external metrics.

![Figure 6: Human preference rates for critique-guided revision and reward-guided training](overview-assets/07_downstream_results.png)

*Figure 6. Downstream results. Bars show preference above 50% parity against Seed-guided outputs; endpoint labels give preference rates. SV3, IG1, TG1, and AR1 denote webpages, image captioning, summarization, and research ideas.*

### 6.1 C2: Critique-Guided Revision

A generator revises the same starting output using either Seed or EvalOpt critiques under a matched revision budget. C2 uses a GPT-family generator.

EvalOpt-guided revisions receive a **60.8%** human preference rate against Seed-guided revisions and **58.9%** against revisions without a critic, counting ties as half a win.

### 6.2 C3: Reward-Guided Training

Seed or EvalOpt is held fixed as the reward evaluator while a Qwen3.5-9B generation policy is trained under matched domain-specific settings.

Outputs from EvalOpt-reward training receive a **59.1%** human preference rate against Seed-reward training, also counting ties as half a win.

Both C2 and C3 headline rates average equally over webpages, image captioning, summarization, and research ideas. The rate is `(N_win + N_tie / 2) / (N_win + N_tie + N_loss)`.

### 6.3 Independent External Checks

The following metrics are reserved for final assessment, not used in feedback selection, evaluator tools, critiques, rewards, or checkpoint selection:

- **Webpages:** browser tests check rendering and required functionality. Requirement pass rate averages the fraction of passed checks equally over tasks.
- **Image captions:** VQAScore measures image–caption compatibility using a frozen vision–language model.
- **Summaries:** AlignScore measures whether claims are supported by the source document.

These checks use the original task, image, or document without requiring a human-written reference output.

| External metric              | C2: Seed → EvalOpt |              C2: paired gain | C3: Seed → EvalOpt |              C3: paired gain |
| ---------------------------- | ------------------: | ---------------------------: | ------------------: | ---------------------------: |
| Webpage render success (%)   |        98.2 → 98.2 |                0.0 ± 0.5 pp |        96.5 → 97.3 |               +0.8 ± 0.8 pp |
| Webpage requirement pass (%) |        79.1 → 84.5 |     **+5.4 ± 1.7 pp** |        68.4 → 74.3 |     **+5.9 ± 2.5 pp** |
| Caption VQAScore (0–100)    |        76.4 → 79.5 | **+3.1 ± 0.3 points** |        70.5 → 75.5 | **+5.0 ± 1.1 points** |
| Summary AlignScore (0–100)  |        82.5 → 85.1 | **+2.6 ± 1.6 points** |        75.5 → 79.1 | **+3.6 ± 1.7 points** |

*Source: Tables A14–A15. Scores are means across three paired blocks of 200 inputs. Gains are the mean ± sample standard deviation of EvalOpt-minus-Seed differences within those blocks. Higher is better for all metrics.*

Both revision and reward training improve requirement satisfaction, caption compatibility, and summary faithfulness. Webpage rendering success is unchanged in C2 and increases in C3.

## 7. Summary

EvalOpt connects human judgments to an executable evaluation procedure through two complementary steps: selecting comparisons that reveal evaluation errors, and developing corrections until their implementation and effectiveness can be checked separately. An unsuccessful revision can inform the next attempt without replacing the best evaluator retained through validation.

Lessons make that accumulated experience easier to reuse by recording the examples behind a lesson, when it applies, and how it should guide later changes. Together, these parts make evaluator development a process of learning from specific failures while preserving useful work, rather than treating each revision as an isolated prompt edit.
