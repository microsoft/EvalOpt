# EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback

A technical overview of the method and results presented in the EvalOpt paper.

## Overview

Open-ended evaluation requires task-specific judgments about quality and tradeoffs. People can often identify the better artifact while finding it difficult to express their preferences as executable evaluation rules. EvalOpt uses human feedback to evolve an evaluator's prompts, tools, component connections, and scoring rules while keeping its foundation model fixed.

The framework combines two mechanisms: disagreement-based preference mining selects informative comparisons, and depth-first evaluator evolution develops a correction through successive revisions. By tracking intermediate mechanism changes separately from ranking gains, the evolution agent identifies implementation gaps and decides when to refine or replace a correction.

Across 19 domains, EvalOpt achieves **69.6% held-out strict-pair accuracy**, improving over the Seed evaluator by **8.0 percentage points** and GEPA by **5.5 points**. The human annotation study collects **37.3% more decisive preference labels** under the same allocation. In four-domain downstream experiments, artifacts produced through EvalOpt-guided revision and reward training receive tie-aware human preference rates of **60.8%** and **59.1%**, respectively, against their Seed-guided counterparts. Independent external measures also show improvements in webpage functionality, image–caption compatibility, and summary faithfulness.

## 1. Motivation

### 1.1 Task-Dependent Evaluation

The appropriate balance between completeness and concision depends on an artifact's purpose. A slide for live discussion should foreground the central conclusion, while a reference document may benefit from greater detail. Evaluation therefore requires both identifying relevant properties and determining their importance for the task.

Pairwise preferences provide a practical feedback interface: a person selects the better output, and the system develops the evaluation principles and executable behavior needed to reproduce that judgment.

Prior approaches use feedback to train evaluators, learn rubrics, select evaluation functions, or optimize prompts and skills. EvalOpt directly optimizes an explicit evaluation program.

### 1.2 Motivating Example: Slides for Live Discussion

![Paper Figure 1: A slide-evaluation disagreement and two approaches to developing a correction](overview-assets/01_teaser.png)

*Figure 1. The paper's motivating illustration contrasts early direction switching with successive revisions within one correction.*

The task is to create a quarterly-review slide explaining growth and margin pressure.

- **Artifact A** emphasizes the main conclusion: growth is increasing while margins are under pressure.
- **Artifact B** contains richer analysis and charts, with more dispersed visual attention.
- The human prefers A; the initial evaluator favors B's additional detail.

The correction develops through three steps:

1. Detect competing visual focal points.
2. Connect that evidence to scoring.
3. Calibrate the tradeoff between clarity and detail for live discussion.

Switching to color or chart-label issues after the first unsuccessful attempt can interrupt this correction before it is fully implemented. The example motivates separate checks for intermediate behavior and final ranking gains.

### 1.3 Two Research Questions

**Feedback selection.** Which comparisons provide useful feedback under a limited annotation budget?

**Program improvement.** How should an evaluator develop a promising correction across multiple attempts?

EvalOpt addresses these questions through disagreement-based preference mining and depth-first evaluator evolution.

## 2. Method

![Paper Figure 2: Preference mining, evaluator evolution, and downstream applications](overview-assets/02_overview.png)

*Figure 2. Feedback acquisition, evaluation-program evolution, and applications to selection, revision, and generator training.*

### 2.1 Disagreement-Based Preference Mining

Evaluation signals rank candidate artifacts in the training pool. EvalOpt prioritizes comparisons where signals disagree on the same quality dimension, then obtains the corresponding human feedback.

The selection procedure uses three design choices:

- **Dimension-aligned disagreement.** Conflicting judgments are compared within a shared quality dimension.
- **Source grouping.** Signals sharing a model or underlying metric are grouped, with each group contributing at most one vote per dimension.
- **Random anchors.** A randomly sampled group complements disagreement-based selection by covering cases where existing signals agree on an incorrect judgment.

Preferences come from compatible existing labels or new blinded annotation. Disagreement determines which comparisons to query; human feedback supplies the target ordering.

### 2.2 Evaluation Programs and Diagnostics

An evaluator is an editable program containing prompts, task analysis, rubrics, tools, routing, and scoring rules. At deployment, it scores each artifact independently using the task, the artifact, and permitted evidence. During evolution, the agent uses Train preferences and execution traces to diagnose errors.

Diagnostics follow the chain from evidence acquisition to interpretation, task relevance, and final scoring. Tool calls, intermediate outputs, scoring inputs, and case-level ranking changes help locate the next intervention. Human preferences define the target ordering; explanations of those preferences become hypotheses for the agent to test.

### 2.3 Depth-First Evolution

A direction is defined as `d = (F_d, Q_d)`, where `F_d` is a target failure pattern and `Q_d` is a proposed correction. Revisions to components or implementation can remain within one direction. Adopting a different target problem or core correction starts a new direction.

Depth-first evolution develops the same correction across successive revisions. It maintains a working evaluator `W`, a within-direction reference `R`, and a globally retained, Val-selected evaluator `B`.

![Simplified depth-first evolution loop: Establish a direction, propose a revision, diagnose execution, and decide whether to continue](overview-assets/06_direction_flow_en.png)

*Algorithm overview, adapted from Algorithm 1. The green loop continues the current direction; the orange loop starts a new direction from B when budget remains.*

1. **Establish a direction.** Initialize `W = R = B` and fix the direction's Train panel.
2. **Propose a revision.** Edit `W`, declaring expected intermediate changes, target ordering changes, and judgments to preserve.
3. **Execute and diagnose.** Compare the candidate with its parent and reference under matched Train conditions. The controller confirms, stages, or rolls back the candidate.
4. **Continue or exit.** The agent uses accumulated diagnostics to decide whether to continue the correction. On exit, archive the direction and, if budget remains, start a new one from the latest `B`. Search returns `B`.

### 2.4 Mechanism Expectations and Direction Decisions

Each revision declares two kinds of expectations:

- **Mechanism expectation `M`:** the intermediate behavior that should change, such as acquiring evidence, routing it to a consumer, or using it in scoring.
- **Gain expectation `G`:** the target ordering improvements and correct judgments that should be preserved.

`M` checks whether the declared behavior occurred; `G` checks its evaluation benefit. A revision may establish an intermediate mechanism before producing a ranking gain.

| Diagnostic finding | Direction decision |
|---|---|
| **Mechanism incomplete:** `M` is unmet or unresolved, with a concrete implementation gap or diagnostic check available. | Continue the direction; repair or inspect the implementation. |
| **Mechanism realized, refinement available:** `M` is met and `G` is unmet, with a specific remaining gap under the same correction. | Continue the direction; refine the remaining connection or applicability condition. |
| **Mechanism realized, correction needs replacement:** `M` is met, but gains remain absent or counterexamples accumulate, and diagnostics point to a limitation of the correction itself. | End the direction and adopt a new correction. |

The central question is whether the remaining gain gap comes from incomplete implementation or from the correction principle itself. The agent makes this judgment from accumulated diagnostics and records its reason.

A direction also ends when the correction is sufficiently developed, no informative next step remains, or the controller's rejection or resource limit is reached.

### 2.5 Candidate Decisions and Global Retention

Candidate acceptance and direction continuation are separate decisions. For candidate `C`, the controller updates evaluator states using Train gains, mechanism checks, and exploration limits:

| Decision | Condition summary | State update |
|---|---|---|
| **Confirm** | Supported gain over the reference, with local-gain, contrast-preservation, and mechanism-check conditions satisfied. | `W = R = C` |
| **Stage** | Execution-valid and unconfirmed, passing rejection checks within the exploration allowance. | `W = C`; `R` unchanged |
| **Roll back** | A rejection condition is triggered, such as supported harm or a failed active mechanism check, or the staging window expires. | `W = R`; diagnostics retained |

After rollback, observations, interpretations, and unresolved questions remain available. If the direction continues, the agent revises the restored working evaluator.

At scheduled checkpoints, Val compares execution-valid `W` with `B` and updates `B` when the promotion criterion is met. Staged candidates are eligible. The agent receives the promotion outcome and retained best score, while case-level Val records remain sealed.

**Within-direction rollback restores R. New directions start from B. Search returns B.** Algorithm 1 and the paper's appendix specify the controller rules.

## 3. Evaluation Agreement

![Paper Figure 3: Domain coverage, search-budget curves, and per-domain accuracy](overview-assets/03_main_results.png)

*Figure 3. Evaluation across 19 domains. Search-budget curves evaluate retained checkpoints on Test after search is frozen.*

The C1 experiment evolves a separate evaluator for each domain across four task families:

- **Structured visual artifacts:** slides, webpages, and slide decks; 5 domains.
- **Images and 3D:** captioning, generation, editing, and 3D tasks; 6 domains.
- **Text generation:** summarization, answering, translation, and dialogue; 5 domains.
- **Automated research:** research ideas, ablation plans, and review judgments; 3 domains.

Comparisons include Seed, learned signal fusion, SkillOpt, GEPA, and Meta-Harness. Optimizers start from the same domain-specific Seed with matched feedback and search budgets.

### 3.1 Main Results

| Method | Structured visual | Images and 3D | Text generation | Automated research | Overall |
|---|---:|---:|---:|---:|---:|
| Seed | 61.7 | 58.6 | 67.6 | 57.0 | 61.5 |
| Learned signal fusion | 63.7 | 60.2 | 69.0 | 57.5 | 63.0 |
| SkillOpt | 64.8 | 60.7 | 70.3 | 58.3 | 63.9 |
| GEPA | 64.7 | 61.6 | 69.4 | 59.3 | 64.1 |
| Meta-Harness | 64.2 | 60.9 | 69.9 | 57.8 | 63.7 |
| **EvalOpt** | **70.6** | **67.2** | **74.6** | **64.2** | **69.6** |

*Source: Table 1. Accuracy in percent; overall results give equal weight to each of the 19 domains.*

EvalOpt reaches **69.6%** overall accuracy, improving over Seed by **8.0 percentage points** and the strongest baseline, GEPA, by **5.5 points**.

### 3.2 Evaluation Metric

C1 measures whether independently assigned artifact scores reproduce the reference ordering. References include direct preferences and orderings derived from ratings or rankings under each data source's protocol.

## 4. Search Analysis

![Paper Figure 4: Search ablations and downstream human preferences](overview-assets/04_search_and_downstream.png)

*Figure 4. Search ablations (left) and downstream tie-aware human preferences against Seed-guided outputs (right), evaluated on webpages, image captioning, summarization, and research ideas.*

### 4.1 Diagnostic Continuation versus Fixed Patience

| Search strategy | Four-domain accuracy | Mean revisions per direction |
|---|---:|---:|
| History retained; direction switching allowed after each revision | 67.4% | 1.6 |
| Fixed patience per direction | 68.2% | 3.6 |
| **EvalOpt: diagnostic continuation** | **72.1%** | **3.8** |

*Source: Table A8. All conditions use a search limit of 100 units.*

EvalOpt exceeds fixed patience by **3.9 percentage points** at comparable average depth: 3.8 versus 3.6 revisions per direction. These results support using diagnostics to guide subsequent revisions within a direction.

Additional ablations in Figure 4 show accuracy drops of:

- **5.0 points** when switching after the first unconfirmed revision.
- **4.5 points** when removing historical diagnostics.
- **4.1 points** when removing case-level trajectories.
- **4.0 points** when disallowing staged candidates.

### 4.2 Diagnostic Memory

In Figure 1, the first two revisions retain the ordering B > A but identify different remaining gaps: evidence has been detected but is unused; then evidence is used, but detail still outweighs clarity.

These observations guide evidence integration and task-dependent calibration, respectively. Candidate programs and diagnostic knowledge have separate lifetimes: a program can be rolled back while its observations continue to inform search.

## 5. Human Annotation Yield

Preference mining increases the amount of decisive human feedback collected under a fixed annotation budget. The SV1 slide study compares random selection with disagreement-based pair and dimension selection. Each arm selects **100 slide pairs**, requests **400 judgments**—100 overall and 300 dimension-specific—and allocates **900 individual ratings**, including adjudication.

Two independent raters answer each question, with a third blinded rater resolving disagreements within the allocated budget. A decisive label is an agreed **A or B preference**, providing a strict ordering for learning; the other outcomes are a tie or an unresolved judgment.

![Paper Table A11: Human annotation yield for random and disagreement-based selection at matched budgets](overview-assets/05_annotation_yield_en.png)

*Figure 5. SV1 annotation yield from Table A11. Outcome percentages use the 400 requested questions as the denominator; yield per 100 ratings uses the allocated annotation budget.*

Disagreement-based selection produces:

- **More decisive labels:** 324 versus 236, a **37.3% increase**. The decisive, non-tie preference rate rises from **59% to 81%**.
- **Fewer ties:** 52 versus 144, reducing the tie rate from **36% to 13%**.
- **Higher yield per annotation budget:** **36.0 versus 26.2 decisive labels per 100 allocated ratings**.

The gain covers both feedback types: decisive overall preferences increase from **54 to 78**, and decisive dimensional preferences from **182 to 246**. By selecting comparisons that humans can meaningfully distinguish, mining turns the same annotation allocation into more strict preference labels for evaluator evolution.

## 6. Downstream Applications

The paper evaluates the evolved evaluator in artifact revision (C2) and reward training (C3) through two complementary assessments: **blinded human preferences** across webpages, image captioning, summarization, and research ideas, and **independent external metrics** for webpage functionality, image–caption compatibility, and summary faithfulness.

### 6.1 C2: Critique-Guided Revision

Starting from the same newly generated artifact, a generator revises it using either Seed or EvalOpt critiques under a matched revision budget.

EvalOpt-guided revisions achieve a **60.8%** tie-aware human preference rate against Seed-guided revisions and **58.9%** against revisions without a critic. C2 uses a GPT-5.6 Sol generator.

### 6.2 C3: Reward-Guided Training

Seed or EvalOpt is frozen as a reward evaluator while a Qwen3.5-9B generation policy is trained under matched domain-specific settings.

EvalOpt-reward training achieves a **59.1%** tie-aware human preference rate against Seed-reward training.

Both headline preference rates are equal-weight four-domain averages. Tie-aware preference is computed as `(N_win + N_tie / 2) / (N_win + N_tie + N_loss)`.

### 6.3 Independent External Validation

External assessment measures the quality of final outputs independently of the signals used to optimize them. Final browser assertions, VQAScore, and AlignScore are reserved for assessment and excluded from preference mining, evaluator tools, critique generation, rewards, and checkpoint selection.

- **Webpages:** browser assertions measure rendering success and required functionality. Requirement pass rate is the fraction of task assertions passed, averaged equally over tasks.
- **Image captions:** VQAScore measures compatibility between the source image and the generated caption using a frozen vision–language model.
- **Summaries:** AlignScore measures whether the generated summary is supported by its source document.

These checks use the original task, image, or document as evidence, without requiring a human-written reference output.

| External metric | C2: Seed → EvalOpt | C2: paired gain | C3: Seed → EvalOpt | C3: paired gain |
|---|---:|---:|---:|---:|
| Webpage render success (%) | 98.2 → 98.2 | 0.0 ± 0.5 pp | 96.5 → 97.3 | +0.8 ± 0.8 pp |
| Webpage requirement pass (%) | 79.1 → 84.5 | **+5.4 ± 1.7 pp** | 68.4 → 74.3 | **+5.9 ± 2.5 pp** |
| Caption VQAScore (0–100) | 76.4 → 79.5 | **+3.1 ± 0.3 points** | 70.5 → 75.5 | **+5.0 ± 1.1 points** |
| Summary AlignScore (0–100) | 82.5 → 85.1 | **+2.6 ± 1.6 points** | 75.5 → 79.1 | **+3.6 ± 1.7 points** |

*Source: Tables A14–A15. Arm scores are means across three paired blocks of 200 inputs. Paired gains are the mean ± sample standard deviation of within-block EvalOpt-minus-Seed differences. All measures are higher-is-better; pp denotes percentage points.*

Both critique-guided revision and reward-guided training improve requirement satisfaction, image–caption compatibility, and source-supported summarization. Rendering success is maintained in C2 and increases in C3. Together with blinded human preferences, these results connect improved evaluator agreement to independently measured improvements in generated artifacts.

### 6.4 Integration into Generation Workflows

An evolved evaluator supports three roles:

- **Selection:** score candidate artifacts and select an output.
- **Revision:** provide critiques that guide artifact improvement.
- **Training:** supply rewards for generation-policy updates.

## 7. Summary

EvalOpt combines informative feedback selection with diagnostic-driven program evolution. Preference mining identifies useful comparisons; depth-first evolution develops corrections through successive implementation and measurement.

Direction control centers on the relationship between mechanism realization and ranking gains. Implementation gaps motivate further development within the current direction; diagnostics pointing to a different correction motivate a switch. Separate candidate, direction, and retention decisions preserve useful knowledge while controlling exploration.

The experiments demonstrate higher decisive-label yield under a fixed annotation allocation, improved evaluation agreement across 19 domains, and downstream benefits from critique-guided revision and reward training. Blinded human preferences and independent external metrics jointly support the improvements in generated artifacts.
