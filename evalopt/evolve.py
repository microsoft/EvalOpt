"""Evaluator evolution (EvalOpt): depth-first search over directions, written as one recursive iteration.

    evolve(B):
      open a direction - first a PROFILE (global re-weighting: the agent states for every observation field whether
        and which way it counts, and the strengths of all rules are fitted together on FIT; opened again whenever the
        validated program gained a field), later the error class the RESIDUAL analysis points to (a report over all
        FIT pairs + stratified error examples with each field's contribution and the judge's evidence; the agent
        diagnoses every example as observation error / missing property / weighting);
      within the direction repeat:
        propose a correction (a rule, a new field, a revised field, or the profile) citing example errors
        -> M: implementation check      -> G: effectiveness check on CHECK
        -> confirm / stage / rollback   (until the direction ends)
      close the direction -> validate W against B on CONFIRM -> B'
      evolve(B') until the step budget is used or no direction is left.

Each attempt cites example errors of the direction and states what the evaluator should record on them.
  M  implementation  does the evaluator's intermediate process show the hypothesized phenomenon, item by item? A blind
                     second reader (who sees both outputs but not which was chosen) re-reads the cited examples; the
                     judge must record those levels (at least `min_match` of at least `min_examples` examples; for a
                     mismatch the judge's evidence and a second look are recorded, and a scale that SATURATES - the
                     judge puts both outputs at one level that the blind reader separates - is reported as such). The
                     change - a rule of the stated direction whose strength is fitted on FIT - must score the item as
                     stated there (it applies, and favours the side the stated levels and direction make better) and
                     move at least `min_moved` of the direction's CHECK pairs. Whether the final decisions are right
                     is G's question, not M's.
  G  effectiveness   do rankings agree more often with the raters? On CHECK, among the changed decisions: better vs
                     worse (one-sided exact sign test) with a positive gain, and no significant harm outside the
                     direction's class. passed / against (no improvement, or harm) / inconclusive (better > worse, not
                     significant).
Each attempt also records whether raters follow the field beyond what the program decides (Cochran-Mantel-Haenszel,
stratified by the program's margin) - evidence for the lessons, not a gate.

Versions: W (working), R (reference for comparison and rollback), B (best, selected through validation).
  confirm   implemented and effective                                                    -> W = R = C
  stage     not yet implemented, or inconclusive, within `stage_limit` consecutive stages -> W = C
  rollback  otherwise -> W = R, or back to the staged inconclusive candidate it was refined from (validation decides
            on that candidate when the direction ends)
A direction ends when its correction is implemented and found against, after `max_repairs` attempts without an
implementation pass, after `max_steps` attempts, or when the agent closes it. Then W is compared with B on the CONFIRM
part, which no training decision uses (one-sided input-clustered bootstrap; the k-th selection on the same CONFIRM must
clear a stricter z, so that trying many candidates does not select luck); B is updated if W is better. The next
direction starts from W = R = B. A problem can be taken up again (up to `max_reopen` times) with another correction.
The agent sees every earlier attempt with what it showed and keeps LESSONS (findings with evidence); an exact rule
change found against is refused. The evaluator learns from labels only (which output people chose), never from vote
shares. Search returns B.

SCREEN and AGGREGATE directions (with `screen` > 0) collect properties too weak to show as single corrections:
  screen     explain `screen_explain` FIT pairs one by one (errors by default) -> the agent writes `screen_size`
             questions about ONE output, at least half on the most frequent kinds of explanation -> the judge answers
             them on FIT and CHECK -> a question is POOLED if, added to W alone (favoured side and strength chosen on
             FIT), the decisions it fixes outnumber those it breaks on FIT (sign test < `screen_p`) and on CHECK.
             Nothing is installed; every screened question, with how it did, is kept for later screens.
  aggregate  once `pool_min` new questions are pooled: all pooled questions added with ONE common strength fitted on
             FIT -> G on CHECK -> validation on CONFIRM, like any direction.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .data import bootstrap, sign_test, split
from .directions import (Table, association, contributions, diagnose, fit_rule, in_class, joint_fit, people_sign,
                         quality, residual_report)
from .evaluator import CONTENT_CHARS, Evaluator
from .llm import DEFAULT_MODEL, AuthError, call_json, image, text
from .program import Program

GLANCE_PX = 384

PROPOSE = """You evolve a pointwise evaluator of {domain} outputs so that it agrees with how people choose. The evaluator
is: a TASK SHEET written once per task, OBSERVATIONS of one candidate (fields with operational definitions and levels,
recorded by a judge who sees the task, the sheet and ONE candidate) and a PREFERENCE PROGRAM (utilities per observed
value, optionally only for tasks matching a sheet condition; utilities are fitted from data).

Work proceeds in DIRECTIONS: a problem of the evaluator (an error class, with numbered example errors - A is the
candidate people preferred, B the other - and the fields whose observations differ) and ONE correction.
- "start" (first attempt of a direction): the hypothesis about the raters and the change that implements it.
- "repair": the last attempt was not implemented (the evaluator did not show the phenomenon) or was inconclusive (an
  improvement too small to be significant): change the implementation or the scope of the SAME correction - definition,
  levels, view, condition - using what the record shows.
- "close": the direction is done; say why.
A PROFILE direction (problem kind "profile") is about the program as a whole: people's choices often follow many small
differences at once, each too small to change many decisions alone, so a program that counts only a few fields leaves
near-ties to chance. Its change is "profile": for EVERY observation field, state whether and which way it should count
(expected_direction, or "remove" for a field that should not count), judged from the field-quality table, the
association beyond the program, the joint fit and the example errors; the strengths of all rules are fitted together.
"joint_fit" shows what the FIT data says when all fields count together (each field's best shape given the others,
and how much FIT value is lost without it) - a field's role in the whole can differ from its agreement alone. Cite examples
for the fields you add or reverse, giving the field of each cited example.
A RESIDUAL direction (problem kind "residual") is a residual analysis of what the evaluator still gets wrong. The
context gives "residual_report", computed on ALL FIT pairs: accuracy by margin band and by request fact; how ties
arise (all fields identical = the fields cannot tell the two outputs apart); and for
EVERY field how often, among all pairs where it decides, it sides with people. The examples are stratified errors
(confident errors, ties, small-margin errors); each shows the fields' contributions to the margin and the judge's own
evidence for the field that pushed hardest toward B. First DIAGNOSE every example (in "diagnosis"):
- observation_error: a field's recorded level misses what the outputs show or what matters for this request (the judge's
  evidence shows what it measured - e.g. it counted layout or length where people react to substance, or it did not
  check the request clause by clause);
- missing_property: people evidently chose A for something no field records;
- weighting: fields recorded correctly but weighed against people here.
Every example is an error of the evaluator to explain: do not set examples aside as "taste" or "noise" - people's
aggregate preference is a single, learnable preference, and what looks like taste is usually a property the fields
miss. Rater noise is handled by the checks, not by you: a correction that only fits noise fails them.
Then act on the most frequent cause, checked against the report - NOT on single examples: errors are selected
for being wrong, so a rule that looks wrong in them is usually right on all pairs. Weights are already fitted on all FIT
pairs: do not answer a "weighting" diagnosis by changing a weight unless the report shows the field sides with people
50% or less overall. For observation errors "revise" the field (set "replaces") so that its levels record what people
react to; for a missing property add a "field". Prefer what also shows in the report (low-accuracy request groups, ties
with identical fields, fields near 50%).
Every new or revised FIELD must be decidable: for each level in "values" give in "criteria" (same order) the observable
condition a judge checks to put ONE output at that level (what is visible, where the boundary to the next level is) -
not a vague quality word.
Changes: "rule" on an existing field (expected_direction: higher_better / lower_better (monotone), middle_best with
the best level as expected_value (moderate is best, both extremes worse), value_good / value_bad with expected_value,
or remove; its strength is fitted), "field" (a new observation field), "revise" (a replacement for an
existing field; set "replaces"), "profile" (only in a profile direction), "none" (with close). A field must define a DISTINCTION THAT RATERS CARE ABOUT AND THAT
A JUDGE SEEING ONE CANDIDATE CAN DECIDE: what to look at and where one level ends and the next begins; no abstract
quality words; no exemption that lets the cases you want to separate pass as equal. View "glance" shows a small image
(what anyone notices at first sight), "full" the full resolution.

In "cited_examples" list at least five of the numbered example errors that the correction explains, with the field and
its level for A and for B (not needed to remove a rule). The IMPLEMENTATION CHECK inspects the evaluator's intermediate
process on exactly those examples, item by item: does the judge record the item as you state, and does the scoring then
use that item as stated (the rule applies there and favours the side the stated levels make better)? It is about the
specific item, not whether the final decision is right; when the judge disagrees, the record shows what it saw and its
second look. Read it before repairing: if the judge is stable and its evidence fits the images, your stated levels were
wrong - the item does not explain these errors - so change the hypothesis (a new correction, or close) instead of
rewording the definition; only when the judge is unstable or misreads the images is the definition to be repaired.
The cited levels are checked against a BLIND second reader (who sees both outputs but not which was chosen). When the
record says the scale SATURATES at a level (the blind reader separates the outputs but the judge, reading one output
at a time, puts both at that level), the distinction is real: repair by splitting that level into levels whose
criteria one output alone shows.
The EFFECTIVENESS CHECK compares the changed decisions on held-out pairs (better vs worse) and requires no harm
elsewhere.

Under "tried" you see every attempt of earlier directions and what it showed (e.g. "moved many margins but changed few
decisions: overlaps existing fields", "the judge does not record this phenomenon", "small positive effect, not
significant"). Build on it: a correction found against is refused if repeated exactly; if a field overlaps existing
ones, look for what the errors have that existing fields do not record. The field-quality table shows how often each
field separates candidates and how often people agree with its better level; an attempt's association test shows
whether raters follow a field beyond what the program already decides (odds ratio > 1, z).
Update the LESSONS every time: findings about the raters or the judge (not advice about procedure), each with its
evidence (attempt ids), a supporting example, the context where it applies, its exceptions and the judgments it must
preserve. Keep earlier lessons unless new evidence changes them; merge duplicates."""

SCREEN = """You improve a pointwise evaluator of {domain} outputs (a judge records fields of ONE output at a time; a program
adds them up). Write {k} candidate DISTINCTIONS: questions about ONE output, each with the answer people favour.
When explanations_of_errors are given, they explain many pairs one by one: kinds that recur across them are the best
leads. Group the explanations into their main kinds and write at least half of the distinctions about the most frequent
kinds (in proportion to how often they recur), even where the distinctions found so far are of another kind; the rest
may follow the distinctions that fixed decisions before.
What counts is the decisions a distinction FIXES when added to the current program: it can only change a decision where
it points the other way than the program, so it must carry information the current fields do not. A distinction that
mostly agrees with what the program already captures adds nothing, however often people agree with it; neither does one
that almost never differs. For every distinction screened before you see how the judge answered it
(judge_answers_pct), whether people favour the answer you named or its opposite, and - what decides -
net_decisions_fixed: decisions fixed minus decisions broken when it is added to the program.
When one answer takes 80% or more, the question cannot separate outputs: a promising idea asked that way should be asked
again, rewritten. Questions separate outputs when each level is defined by concrete, visible markers (what a low output
shows, what a high output shows), not by abstract praise. You may rewrite earlier distinctions that fixed decisions but
were saturated or vague.
A distinction may be a holistic quality (overall look, composition, realism, appeal, how capable the process that made
the output looks) or a local check - what matters is that a judge can decide it from ONE output. Use scale three_level
(low / medium / high) for graded qualities and yes_no for present/absent checks. A distinction may apply only to some
requests (say when; the judge answers not_applicable otherwise). Do not restate a current field.
First state what the distinctions that fixed decisions share and how they differ from those that did not, then write
the new distinctions."""

EXPLAIN = """People compared two {domain} outputs for the same request and chose A; the current evaluator found the pair hard
(it preferred B, tied, or preferred A only narrowly). In one short phrase, name the property of A (or the lack of it in
B) that most plausibly made people prefer A - something a judge could see by looking at ONE output alone - and the
general kind it belongs to. The property may be local (a detail), holistic (overall look, composition, mood) or a
production signature (signs of how capable the process that made the output was). Do not restate request facts unless
the outputs differ in them; prefer what is visibly different."""

EXPLAIN_SETS = """People compared pairs of {domain} outputs and chose the outputs in SET A over their counterparts in SET B. Looking
across the whole sets (not pair by pair), name up to three recurring signatures that distinguish the chosen outputs -
properties a judge could see by looking at ONE output alone (local details, holistic look or mood, or a production
signature). Prefer signatures that recur across many of the chosen outputs."""

LEVELS3 = ['low', 'medium', 'high']


def _q_order(spec):
    """A screened distinction's answers from worst to best."""
    if spec.get('scale') == 'three_level':
        return list(LEVELS3) if spec.get('favored', 'high') == 'high' else list(reversed(LEVELS3))
    return ['no', 'yes'] if spec['favored'] == 'yes' else ['yes', 'no']


def _flipped(spec):
    """The same distinction with the other answer favoured (people may prefer the opposite of what was proposed)."""
    if spec.get('scale') == 'three_level':
        return {**spec, 'favored': 'low' if spec.get('favored', 'high') == 'high' else 'high'}
    return {**spec, 'favored': 'no' if spec['favored'] == 'yes' else 'yes'}


def _q_util(spec, u):
    """Linear utilities of strength u over a screened distinction's answers (worst -u ... best +u)."""
    order = _q_order(spec)
    return {v: round(u * (2 * i / (len(order) - 1) - 1), 3) for i, v in enumerate(order)}


_S = {'type': 'string'}
_LESSON = {'type': 'object', 'additionalProperties': False,
           'required': ['rule', 'evidence', 'example', 'context', 'exceptions', 'preserve'],
           'properties': {k: _S for k in ('rule', 'evidence', 'example', 'context', 'exceptions', 'preserve')}}
_PROPOSAL = {'type': 'object', 'additionalProperties': False,
             'required': ['step', 'diagnosis', 'hypothesis', 'change', 'cited_examples', 'reason', 'lessons'],
             'properties': {
                 'step': {'type': 'string', 'enum': ['start', 'repair', 'close']}, 'hypothesis': _S, 'reason': _S,
                 'diagnosis': {'type': 'array', 'items': {  # residual analysis of the examples (empty if not used)
                     'type': 'object', 'additionalProperties': False, 'required': ['example', 'cause', 'field', 'note'],
                     'properties': {'example': {'type': 'integer'}, 'field': _S, 'note': _S, 'cause': {
                         'type': 'string', 'enum': ['observation_error', 'missing_property', 'weighting']}}}},
                 'lessons': {'type': 'array', 'items': _LESSON},
                 'change': {'type': 'object', 'additionalProperties': False,
                            'required': ['kind', 'rule', 'field', 'profile'],
                            'properties': {
                                'kind': {'type': 'string', 'enum': ['rule', 'field', 'revise', 'profile', 'none']},
                                'profile': {'type': 'array', 'items': {
                                    'type': 'object', 'additionalProperties': False,
                                    'required': ['field', 'expected_direction', 'expected_value'],
                                    'properties': {'field': _S, 'expected_value': _S, 'expected_direction': {
                                        'type': 'string', 'enum': ['higher_better', 'lower_better', 'middle_best',
                                                                   'value_good', 'value_bad', 'remove']}}}},
                                'rule': {'type': 'object', 'additionalProperties': False,
                                         'required': ['field', 'when_field', 'when_values', 'decisive',
                                                      'expected_direction', 'expected_value'],
                                         'properties': {'field': _S, 'when_field': _S,
                                                        'when_values': {'type': 'array', 'items': _S},
                                                        'decisive': {'type': 'boolean'},
                                                        'expected_direction': {'type': 'string', 'enum': [
                                                            'higher_better', 'lower_better', 'middle_best',
                                                            'value_good', 'value_bad', 'remove']},
                                                        'expected_value': _S}},
                                'field': {'type': 'object', 'additionalProperties': False,
                                          'required': ['name', 'replaces', 'definition', 'values', 'criteria',
                                                       'ordered', 'view'],
                                          'properties': {'name': _S, 'replaces': _S, 'definition': _S,
                                                         'values': {'type': 'array', 'items': _S},
                                                         'criteria': {'type': 'array', 'items': _S},
                                                         'ordered': {'type': 'boolean'},
                                                         'view': {'type': 'string', 'enum': ['full', 'glance']}}}}},
                 'cited_examples': {'type': 'array', 'items': {
                     'type': 'object', 'additionalProperties': False,
                     'required': ['example', 'field', 'A_level', 'B_level'],
                     'properties': {'example': {'type': 'integer'}, 'field': _S, 'A_level': _S, 'B_level': _S}}}}}


def _levels(spec):
    return [v for v in spec['values'] if v not in spec.get('na', [])]


def rule_direction(rule, spec):
    """What a rule rewards: higher_better / lower_better / middle_best + the best level (ordered), value_good /
    value_bad + value, or remove (None)."""
    if rule is None:
        return {'direction': 'remove', 'value': ''}
    u = rule['utilities']
    if spec.get('ordered'):
        vals = _levels(spec)
        k = max(range(len(vals)), key=lambda i: u.get(vals[i], 0.0))
        if 0 < k < len(vals) - 1 and u.get(vals[k], 0.0) > max(u.get(vals[0], 0.0), u.get(vals[-1], 0.0)) + 1e-9:
            return {'direction': 'middle_best', 'value': vals[k]}  # a peak at an inner level
        step = u.get(vals[-1], 0.0) - u.get(vals[0], 0.0)
        if step:
            return {'direction': 'higher_better' if step > 0 else 'lower_better', 'value': ''}
    v = max(u, key=lambda k: abs(u[k]))
    return {'direction': 'value_good' if u[v] > 0 else 'value_bad', 'value': v}


def stated_direction(spec, cited):
    """The direction cited examples state for a new field: A at the higher or lower level (ordered), A's value
    (nominal)."""
    if spec.get('ordered'):
        vals = _levels(spec)
        s = sum((vals.index(c['A']) > vals.index(c['B'])) - (vals.index(c['A']) < vals.index(c['B']))
                for c in cited if c['A'] in vals and c['B'] in vals)
        return {'direction': 'higher_better' if s >= 0 else 'lower_better', 'value': ''}
    v = Counter(c['A'] for c in cited).most_common(1)
    return {'direction': 'value_good', 'value': v[0][0] if v else ''}


def item_sign(spec, want, a, b):
    """+1 if the stated direction makes candidate A's level of the item the better one, -1 if B's, 0 if neither."""
    if want['direction'] == 'middle_best':  # the level closer to the stated best one is better
        vals = _levels(spec)
        if a not in vals or b not in vals or want['value'] not in vals:
            return 0
        k = vals.index(want['value'])
        da, db = abs(vals.index(a) - k), abs(vals.index(b) - k)
        return (da < db) - (da > db)
    if want['direction'] in ('higher_better', 'lower_better'):
        vals = _levels(spec)
        if a not in vals or b not in vals:
            return 0
        s = (vals.index(a) > vals.index(b)) - (vals.index(a) < vals.index(b))
        return s if want['direction'] == 'higher_better' else -s
    s = (a == want['value']) - (b == want['value'])
    return s if want['direction'] == 'value_good' else -s


def change_key(ch):
    """Identity of a rule change (field, condition, stated direction); None for other changes."""
    if ch.get('kind') != 'rule':
        return None
    r = ch['rule']
    return json.dumps([r['field'], r.get('when_field', ''), sorted(r.get('when_values') or []),
                       r.get('expected_direction'), r.get('expected_value', '')])


def reading(a):
    """What an attempt showed, in one sentence."""
    impl, eff = a.get('implementation') or {}, a.get('effectiveness') or {}
    if a.get('kind') == 'close':
        return 'closed: ' + str(a.get('reason', ''))[:200]
    if a.get('kind') == 'screen':
        return (f"screened {len(a.get('screened', []))} questions; {len(a.get('pooled', []))} fixed decisions on their "
                'own and were pooled (an aggregate weighs the pool)')
    if not impl.get('passed'):
        return 'not implemented: ' + str(impl.get('reason', ''))[:300]
    b, w = eff.get('better', 0), eff.get('worse', 0)
    if eff.get('verdict') == 'passed':
        return f'implemented and effective ({b} better / {w} worse on CHECK)'
    moved = (impl.get('moved_share') or 0) * (impl.get('direction_pairs_on_check') or 0)
    if eff.get('collateral_harm'):
        return f'implemented; harms decisions outside the direction ({eff.get("outside")})'
    if moved > 4 * (b + w):
        return (f'implemented; moved the margins of ~{moved:.0f} CHECK pairs but changed only {b + w} decisions '
                f'({b} better / {w} worse): it mostly reinforces decisions the evaluator already makes (overlaps '
                'existing fields)')
    if eff.get('verdict') == 'inconclusive':
        return f'implemented; small positive effect, not significant ({b} better / {w} worse, p={eff.get("p")})'
    return f'implemented; does not agree with raters ({b} better / {w} worse)'


def history(state, current):
    """Every attempt of the earlier directions: the correction, the change, the checks and what it showed."""
    out = []
    for d in state['directions']:
        if d is current:
            continue
        for a in d['attempts']:
            ch = a['change']
            what = (ch['rule'] if ch['kind'] == 'rule' else ch.get('profile') if ch['kind'] == 'profile' else
                    {k: ch['field'].get(k) for k in ('name', 'replaces', 'definition', 'values', 'view')}
                    if ch['kind'] in ('field', 'revise') else None)
            out.append({'attempt': f"{d['id']}.{a['step']}",
                        'problem': d['class'].get('field') or d['class'].get('when'),
                        'hypothesis': a['hypothesis'][:300], 'kind': ch['kind'], 'change': what,
                        'fitted_rule': a.get('rule') or a.get('rules'), 'examples': {k: (a.get('examples') or {}).get(k)
                                                                   for k in ('cited', 'match')},
                        'association': a.get('association'), 'decision': a.get('decision'), 'reading': reading(a)})
        out.append({'attempt': f"{d['id']}.end", 'reading': f"{d.get('end')}; validation: {d.get('validation')}"})
    return out


def refused(state, current):
    """Rule changes of earlier directions found against: key -> {attempt, reading}."""
    return {change_key(a['change']): {'attempt': f"{d['id']}.{a['step']}", 'reading': reading(a)}
            for d in state['directions'] if d is not current for a in d['attempts']
            if change_key(a['change']) and (a.get('effectiveness') or {}).get('verdict') == 'against'}


def _plain(o):
    """numpy scalars in records -> Python values."""
    return o.item() if hasattr(o, 'item') else str(o)


def _dumps(x, **kw):
    return json.dumps(x, ensure_ascii=False, default=_plain, **kw)


class Evolver:
    def __init__(self, evaluator: Evaluator, pairs, out, *, fit=1500, check=1000, confirm=1500, tie=0.0, workers=64,
                 model=None, effort=None, steps=12, max_steps=4, max_repairs=3, stage_limit=2, max_reopen=2, alpha=.05,
                 confirm_z=1.64, min_gain=1e9, min_moved=.05, min_examples=5, min_match=.7, examples=12,
                 domain='text-to-image', exclude=(), profile=True, spend=True, prior_validations=0,
                 screen=0, screen_size=24, screen_explain=300, explain_from='errors', explain_sets=0,
                 explain_aware=False, screen_p=.05, pool_min=2, pool_tries=2, pool_init=(), screened_init=()):
        self.ev, self.out = evaluator, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        # the evaluator learns from the label only (which output was chosen), never from vote details
        pairs = [{**p, 'human_share': None} for p in pairs]
        self.parts = split(pairs, {'fit': fit, 'check': check, 'confirm': confirm}, exclude=exclude)
        self.pairs = {p['pair_id']: p for v in self.parts.values() for p in v}
        self.cfg = dict(tie=tie, workers=workers, model=model or DEFAULT_MODEL, effort=effort, steps=steps,
                        max_steps=max_steps, max_repairs=max_repairs, stage_limit=stage_limit, max_reopen=max_reopen,
                        alpha=alpha, confirm_z=confirm_z, min_gain=min_gain, min_moved=min_moved,
                        min_examples=min_examples, min_match=min_match, examples=examples, domain=domain,
                        profile=profile, spend=spend, prior_validations=prior_validations,
                        screen=screen, screen_size=screen_size, screen_explain=screen_explain,
                        explain_from=explain_from, explain_sets=explain_sets, explain_aware=explain_aware,
                        screen_p=screen_p, pool_min=pool_min, pool_tries=pool_tries)
        self.pool_init = list(pool_init)  # pooled distinctions carried over from an earlier run
        self.screened_init = list(screened_init)  # every distinction screened before, with how it did
        self.cache = self.out / 'cache'
        self.data = None

    # ------------------------------------------------------------------ data
    def collect(self, pairs, groups=None):
        d = self.ev.collect(pairs, self.cache, self.cfg['workers'], groups=groups)
        if self.data is None:
            self.data = d
        else:
            self.data['sheets'].update(d['sheets'])
            for k, v in d['obs'].items():
                self.data['obs'].setdefault(k, {}).update(v)
        return d

    def tables(self):
        return {k: Table(v, self.data) for k, v in self.parts.items()}

    def wrong_rows(self, table, prog, cls):
        """The class's rows the program gets wrong or ties."""
        m = table.margins(prog)
        return [r for r, x in zip(table.rows, m)
                if in_class(r, cls, self.ev.fields) and x * people_sign(r) <= self.cfg['tie']]

    def stratified_errors(self, table, prog, cls, seed):
        """The class's errors interleaved by kind: confident errors (most negative third of margins), ties, small-margin
        errors - so the examples show each way the evaluator fails, not mostly one."""
        m = table.margins(prog)
        rows = [(x * people_sign(r), r) for r, x in zip(table.rows, m) if in_class(r, cls, self.ev.fields)
                and x * people_sign(r) <= self.cfg['tie']]
        neg = sorted([t for t in rows if t[0] < -1e-9], key=lambda t: t[0])
        k = len(neg) // 3
        groups = [[r for _, r in neg[:k]], [r for x, r in rows if abs(x) <= 1e-9], [r for _, r in neg[k:]]]
        rng = random.Random(seed)
        for g in groups:
            rng.shuffle(g)
        out = []
        while any(groups):
            for g in groups:
                if g:
                    out.append(g.pop())
        return out

    def group_of(self, field):
        return next(g for g in self.ev.spec['groups'] if field in g['fields'])

    # ------------------------------------------------------------------ propose
    def propose(self, state, d, fit, prog):
        """The proposal and the pair ids of the numbered example errors it was shown - the same ones throughout a
        direction, so that a repair looks at the cases the previous attempt got wrong."""
        if d['class']['kind'] == 'residual':  # stratified: confident errors, ties, small-margin errors
            wrong = self.stratified_errors(fit, prog, d['class'], d['id'])
        else:
            wrong = self.wrong_rows(fit, prog, d['class'])
            random.Random(d['id']).shuffle(wrong)
        ctx = {'direction': {'problem': d['class'], 'attempts': d['attempts']}, 'tried': history(state, d),
               'lessons': state['lessons'], 'program': prog.report(),
               'observation_fields': {k: {'definition': v['definition'], 'values': v['values'],
                                          'view': 'glance' if self.group_of(k).get('view_px') else 'full'}
                                      for k, v in self.ev.fields.items()},
               'field_quality': quality(fit, self.ev.fields),
               'sheet_fields': {k: v.get('values', 'list') for k, v in self.ev.sheet_fields.items()}}
        if d['class']['kind'] == 'residual':
            ctx['residual_report'] = residual_report(fit, prog, self.ev.fields, self.ev.sheet_fields)
        if d['class']['kind'] == 'profile':  # does each field predict raters beyond the current program?
            ctx['association_beyond_program'] = {k: association(fit, prog, k, v) for k, v in self.ev.fields.items()
                                                 if v.get('ordered')}
            jp, lost = joint_fit(fit, prog, self.ev.fields, tie=self.cfg['tie'])
            rules = {r['field']: r for r in jp.rules if not r.get('when')}
            ctx['joint_fit'] = {k: {**rule_direction(rules[k], v), 'fit_value_lost_without_it_pp': lost.get(k)}
                                if k in rules else {'direction': 'none'} for k, v in self.ev.fields.items()}
        for n in (self.cfg['examples'], self.cfg['examples'] // 2, 0):  # a rejected request (image budget, content
            # policy) is retried with fewer examples, finally text only
            try:
                return (self._propose(ctx, wrong[:n], refused(state, d), d['class']['kind'], prog),
                        [r['pid'] for r in wrong[:n]])
            except RuntimeError as e:
                if 'HTTP 400' not in str(e) or n == 0:
                    raise

    def _cited_ok(self, prop, n):
        """The usable cited examples: a numbered example, a known field (the changed one unless named) and its
        values."""
        ch = prop['change']
        fields = ({p['field'] for p in ch['profile'] if p['expected_direction'] != 'remove'} if ch['kind'] == 'profile'
                  else None)
        own = (ch['field']['values'] if ch['kind'] in ('field', 'revise') else
               self.ev.fields.get(ch['rule']['field'], {}).get('values', []) if ch['kind'] == 'rule' else [])
        ok = []
        for c in prop['cited_examples']:
            values = (self.ev.fields.get(c.get('field'), {}).get('values', []) if fields is not None and
                      c.get('field') in fields else [] if fields is not None else own)
            if 0 <= c['example'] < n and c['A_level'] in values and c['B_level'] in values:
                ok.append(c)
        return ok

    def _propose(self, ctx, wrong, refuse, kind=None, prog=None):
        blocks = []
        for i, r in enumerate(wrong):
            p = self.pairs[r['pid']]
            diff = {k: [r['w'].get(k), r['l'].get(k)] for k in self.ev.fields if r['w'].get(k) != r['l'].get(k)}
            item = {'example': i, 'task': p['task'][:600], 'sheet': r['sheet'], 'people_preferred': 'A',
                    'differing_fields_A_B': diff}
            if kind == 'residual' and prog is not None:
                c = contributions(prog, r)
                item['margin_A_minus_B'] = round(sum(c.values()), 2)
                item['field_contributions'] = {k: round(v, 2) for k, v in c.items() if abs(v) > 1e-9}
                worst = min(c, key=c.get) if c and min(c.values()) < 0 else None
                if worst in self.ev.fields:  # what the judge measured for the field that pushed hardest toward B
                    try:
                        item['judge_evidence'] = {'field': worst, **{
                            lab: self.ev.explain(self.group_of(worst), worst, p['task'], r['sheet'], p[side],
                                                 self.cache) for lab, side in (('A', 'winner'), ('B', 'loser'))}}
                    except RuntimeError:
                        pass
            blocks.append(text(_dumps(item)))
            for lab, side in (('A', 'winner'), ('B', 'loser')):
                body = f"\n{p[side]['content'][:CONTENT_CHARS]}" if p[side].get('content') else ''
                blocks.append(text(f'Candidate {lab}:{body}'))
                blocks += [image(path, 512) for path in p[side].get('images', [])[:2]]
        content = [text(_dumps(ctx)), text('Example errors of this direction:'), *blocks]
        for _ in range(3):  # a proposal must cite the examples it explains and must not repeat a refuted rule
            prop = call_json(model=self.cfg['model'], name='step', reasoning_effort=self.cfg['effort'],
                             schema=_PROPOSAL, system=PROPOSE.replace('{domain}', self.cfg['domain']),
                             content=content, cache_dir=self.cache / 'propose')
            ch, problem = prop['change'], None
            allowed = ('profile',) if kind == 'profile' else ('rule', 'field', 'revise')
            if prop['step'] != 'close' and ch['kind'] not in allowed and ch['kind'] != 'none':
                problem = (f'this direction takes a {" or ".join(allowed)} change (or close). Return the complete '
                           'proposal again.')
            elif change_key(ch) in refuse:
                r = refuse[change_key(ch)]
                problem = (f'this exact change was found against in attempt {r["attempt"]}: {r["reading"]}. Propose a '
                           'different correction or close the direction.')
            elif prop['step'] != 'close' and ch['kind'] != 'none' and not (
                    ch['kind'] == 'rule' and ch['rule']['expected_direction'] == 'remove'):
                ok = self._cited_ok(prop, len(wrong))
                if len(ok) < self.cfg['min_examples']:
                    problem = (f'"cited_examples" holds {len(ok)} valid entries; list at least '
                               f'{self.cfg["min_examples"]} of the numbered example errors, each with the field and '
                               "A_level and B_level taken from the field's values. Return the complete proposal again.")
            if problem is None:
                return prop
            content = content + [text(_dumps({'your_proposal': prop, 'problem': problem}))]
        return prop

    # ------------------------------------------------------------------ implementation
    BLIND = ("Apply the field definition below to each of the two outputs of every numbered example, independently: "
             "give the level of each output. You are not told which output anyone preferred; judge only what the "
             "definition asks.")

    def blind_levels(self, name, cited, shown):
        """The cited examples' levels written again by the proposing model, blind: the two outputs in random order and
        without knowing which one people chose - so that the implementation check asks whether the DEFINITION is read
        the same by two readers, not whether the judge shares the proposer's view of the winner."""
        spec = self.ev.fields[name]
        rng = random.Random(f'blind-{name}')
        items, flips = [], {}
        for c in cited:
            if not 0 <= c['example'] < len(shown):
                continue
            p = self.pairs[shown[c['example']]]
            flip = rng.random() < .5
            flips[c['example']] = flip
            x, y = ('loser', 'winner') if flip else ('winner', 'loser')
            items.append(text(_dumps({'example': c['example'], 'task': p['task'][:600]})))
            for lab, side in (('X', x), ('Y', y)):
                body = f"\n{p[side]['content'][:CONTENT_CHARS]}" if p[side].get('content') else ''
                items.append(text(f'Output {lab}:{body}'))
                items += [image(path, 512) for path in p[side].get('images', [])[:2]]
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['levels'], 'properties': {'levels': {
            'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                                       'required': ['example', 'X', 'Y'],
                                       'properties': {'example': {'type': 'integer'},
                                                      'X': {'type': 'string', 'enum': list(spec['values'])},
                                                      'Y': {'type': 'string', 'enum': list(spec['values'])}}}}}}
        out = call_json(model=self.cfg['model'], name='blind', reasoning_effort=self.cfg['effort'], schema=schema,
                        system=(self.BLIND + f"\nField {name}: {spec['definition']} "
                                f"Values: {', '.join(spec['values'])}."),
                        content=items, cache_dir=self.cache / 'propose')['levels']
        got = {o['example']: o for o in out}
        res = []
        for c in cited:
            o = got.get(c['example'])
            if o is None or c['example'] not in flips:
                continue
            a, b = (o['Y'], o['X']) if flips[c['example']] else (o['X'], o['Y'])
            res.append({**c, 'A': a, 'B': b, 'stated': [c['A'], c['B']]})
        return res

    def example_check(self, name, cited, shown, record):
        """Does the judge record the cited examples' levels as a second, blind reader of the definition does? (The
        proposer's own levels, written knowing the chosen output, are kept as 'stated'.) On a mismatch the judge's
        evidence is recorded."""
        try:
            blind = self.blind_levels(name, cited, shown)
        except RuntimeError:
            blind = []
        if len(blind) >= self.cfg['min_examples']:
            record['blind_levels'] = [{'example': c['example'], 'stated': c['stated'], 'blind': [c['A'], c['B']]}
                                      for c in blind]
            cited = blind
        cases = self._cases(name, cited, shown)
        return self._judge_verdict(cases, len([c for c in cited if 0 <= c['example'] < len(shown)]), record)

    def _cases(self, name, cited, shown):
        """The judge's levels of field `name` on the cited examples vs the stated ones (second look on a mismatch)."""
        spec = self.ev.fields[name]
        vals = _levels(spec)
        cited = [c for c in cited if 0 <= c['example'] < len(shown) and c['A'] in spec['values']
                 and c['B'] in spec['values']]
        pairs = [self.pairs[shown[c['example']]] for c in cited]
        self.collect(pairs, groups=[self.group_of(name)['name']])
        rows = {r['pid']: r for r in Table(pairs, self.data).rows}
        cases = []
        for c, p in zip(cited, pairs):
            r = rows.get(p['pair_id'])
            if r is None:
                continue
            got, want = (r['w'].get(name), r['l'].get(name)), (c['A'], c['B'])
            if spec.get('ordered'):
                idx = [vals.index(v) if v in vals else None for v in (*got, *want)]
                ok = None not in idx and (idx[0] > idx[1]) - (idx[0] < idx[1]) == (idx[2] > idx[3]) - (idx[2] < idx[3])
            else:
                ok = got == want
            case = {'example': c['example'], 'field': name, 'pid': p['pair_id'], 'expected': want, 'observed': got,
                    'agrees': bool(ok)}
            if not ok:
                try:  # a second look with the evidence (its level also shows whether the judge is stable here)
                    look = {lab: self.ev.explain(self.group_of(name), name, p['task'], r['sheet'], p[side], self.cache)
                            for lab, side in (('A', 'winner'), ('B', 'loser'))}
                    case['judge_evidence'] = {lab: x['evidence'] for lab, x in look.items()}
                    case['second_look'] = (look['A']['level'], look['B']['level'])
                except RuntimeError:
                    pass
            cases.append(case)
        return cases

    def _judge_verdict(self, cases, cited, record):
        match = sum(c['agrees'] for c in cases) / len(cases) if cases else 0.0
        record['examples'] = {'cited': cited, 'observed': len(cases), 'match': round(match, 3), 'cases': cases}
        if len(cases) >= self.cfg['min_examples'] and match >= self.cfg['min_match']:
            return True
        miss = [c for c in cases if not c['agrees']]
        stable = sum(1 for c in miss if c.get('second_look') and tuple(c['second_look']) == tuple(c['observed']))
        blind = {b['example']: b for b in record.get('blind_levels') or []}
        sat = Counter(c['observed'][0] for c in miss if c['observed'][0] == c['observed'][1]
                      and c['example'] in blind and list(blind[c['example']]['blind']) != list(c['observed']))
        if blind and sat and sum(sat.values()) >= len(miss) / 2:
            lvl, k = sat.most_common(1)[0]
            record['implementation'] = {'passed': False, 'saturates_at': lvl, 'reason': (
                f'the judge records {match:.0%} of the {len(cases)} cited examples as a blind second reader does '
                f'(needs {self.cfg["min_match"]:.0%}). In {sum(sat.values())} of the {len(miss)} mismatches a reader '
                f'who sees both outputs separates them, but the judge - seeing ONE output at a time - puts both at the '
                f'same level (most often "{lvl}", {k}x): the scale saturates there. The distinction is real; split '
                'that level into levels whose criteria are visible in a single output (what the better output has '
                'that the other lacks), instead of changing the hypothesis')}
            return False
        record['implementation'] = {'passed': False, 'reason': (
            f'{cited} usable examples cited (at least {self.cfg["min_examples"]} needed)' if len(cases) <
            self.cfg['min_examples'] else f'the judge records {match:.0%} of the {len(cases)} cited examples as stated '
            f'(needs {self.cfg["min_match"]:.0%}); on {stable} of the {len(miss)} mismatches the judge gives the same '
            'levels on a second look - if its evidence fits the images, the stated levels (the hypothesis) are wrong, '
            'not the definition')}
        return False

    def candidate(self, prop, d, t, W, record):
        """Build the candidate C from W and run the implementation check. Returns C (also when the check fails but C
        runs) or None."""
        ch, when, tier, drop = prop['change'], None, None, ()
        cited = [{'example': c['example'], 'field': c.get('field', ''), 'A': c['A_level'], 'B': c['B_level']}
                 for c in prop['cited_examples']]
        if ch['kind'] == 'profile':
            return self.profile_candidate(ch['profile'], cited, d, t, W, record)
        if ch['kind'] == 'rule':
            r = ch['rule']
            field, tier = r['field'], ('decisive' if r['decisive'] else None)
            if field not in self.ev.fields:
                record['implementation'] = {'passed': False, 'reason': f'unknown field {field}'}
                return None
            if r['when_field'] in self.ev.sheet_fields and r['when_values']:
                when = {r['when_field']: r['when_values']}
            want = {'direction': r['expected_direction'], 'value': r['expected_value']}
            if want['direction'] != 'remove' and not self.example_check(field, cited, record['shown'], record):
                return None
        elif ch['kind'] in ('field', 'revise'):
            f = ch['field']
            field = ''.join(c if c.isalnum() else '_' for c in f['name'].strip().lower())[:40]
            if ch['kind'] == 'revise' and f['replaces'] in self.ev.fields:
                drop = (f['replaces'],)
            # a revise of a field that is not installed (the rolled-back candidate being repaired) is a new field
            if not field or field in self.ev.fields or field in self.ev.spec.get('retired', []) or \
                    len(set(f['values'])) < 2:
                record['implementation'] = {'passed': False, 'reason': 'invalid field (name taken or < 2 values)'}
                return None
            crit = f.get('criteria') or []
            if len(crit) != len(f['values']) or any(len(c.strip()) < 15 for c in crit):
                record['implementation'] = {'passed': False, 'reason': (
                    'the field is not decidable: every level needs an observable criterion (what a judge sees in ONE '
                    'output that puts it at that level), in the order of the values')}
                return None
            spec = {'definition': f['definition'].strip() + ' Levels: ' + '; '.join(
                        f'{v} = {c.strip()}' for v, c in zip(f['values'], crit)),
                    'values': f['values'], 'ordered': f['ordered']}
            want = stated_direction(spec, cited)
            if spec['ordered']:
                spec['direction'] = 'up' if want['direction'] == 'higher_better' else 'down'
            self.ev.spec['groups'].append({'name': f'g_{field}', 'fields': {field: spec},
                                           **({'view_px': GLANCE_PX} if f['view'] == 'glance' else {})})
            if not self.example_check(field, cited, record['shown'], record):
                return None
            self.collect(self.parts['fit'] + self.parts['check'], groups=[f'g_{field}'])
            t.update(self.tables())
        else:
            record['implementation'] = {'passed': False, 'reason': 'no change'}
            return None
        spec = self.ev.fields[field]
        record['association'] = association(t['fit'], W, field, spec, when)
        if want['direction'] == 'remove' and when and not any(r['field'] == field and r.get('when') == when
                                                              for r in W.rules):
            base = [r for r in W.rules if r['field'] == field and not r.get('when')]  # remove for some tasks only:
            C = W.copy()                                                              # cancel the rule there
            C.rules += [{'field': field, 'when': when, 'utilities': {k: -v for k, v in base[0]['utilities'].items()}}]
            fitted = (C, C.rules[-1]) if base else None
        else:  # the rule of the stated direction (strength fitted on FIT), implemented even if it does not help
            want = {**want, 'value': want['value'] if want['direction'] in ('value_good', 'value_bad', 'middle_best')
                    else ''}
            agreed = [c for c in (record.get('examples') or {}).get('cases', []) if c['agrees']]
            fitted = fit_rule(t['fit'], W, field, spec, when, tier, tie=self.cfg['tie'], drop=drop, require_gain=False,
                              keep=self._states(spec, want, agreed))
        if not fitted:
            record['implementation'] = {'passed': False, 'reason': (
                'the field has no rule to remove for these tasks' if want['direction'] == 'remove' else
                'no rule of the field has the stated direction and scores the cited levels as stated')}
            return None
        C, rule = fitted
        record['rule'] = rule or {'field': field, 'when': when, 'removed': True}
        if drop:
            record['retires'] = list(drop)
        # does the scoring use the item as stated? On the cited examples where the judge recorded the stated levels,
        # the rule must apply and score the item in the stated direction (whatever the final decision)
        agreed = [c for c in (record.get('examples') or {}).get('cases', []) if c['agrees']]
        fires = self._fires(rule, spec, want, agreed) if rule else []
        scored = 1.0 if want['direction'] == 'remove' else sum(fires) / len(fires) if fires else 0.0
        moved, n = self.moved(t['check'], W, C, d['class'])
        ok = scored >= self.cfg['min_match'] and moved >= self.cfg['min_moved']
        record['implementation'] = {'passed': ok, 'stated': want, 'item_scored_as_stated': round(scored, 3),
                                    'moved_share': round(moved, 3), 'direction_pairs_on_check': n}
        if not ok:
            record['implementation']['reason'] = (
                f'the rule scores the item as stated on {scored:.0%} of the examples where the judge recorded it, '
                f'and moves {moved:.0%} of the direction\'s CHECK pairs: the scoring does not use the item as stated '
                '(condition, levels or utilities)')
        return C

    def _fires(self, rule, spec, want, cases):
        """Per agreed cited case: does the rule score the item in the stated direction (whatever the decision)?"""
        rows = {r['pid']: r for r in Table([self.pairs[c['pid']] for c in cases], self.data).rows}
        item, out = Program([rule]), []
        for c in cases:
            r = rows.get(c['pid'])
            sg = item_sign(spec, want, *c['observed'])
            if r is not None and sg != 0:  # a case the judge records as a tie says nothing about the rule's shape
                got = item.score(r['sheet'], r['w']) - item.score(r['sheet'], r['l'])
                out.append(got * sg > 1e-9)
        return out

    def _states(self, spec, want, cases):
        """The rules that implement the stated correction: the stated direction, and - on the cited examples where the
        judge recorded the stated levels - scoring the item as stated (a worst-level-only or peaked shape that ignores
        the cited levels is a different correction). Strength is then fitted among these."""
        def keep(r):
            if r is None or rule_direction(r, spec) != want:
                return False
            f = self._fires(r, spec, want, cases) if cases else []
            return not f or sum(f) / len(f) >= self.cfg['min_match']
        return keep

    def profile_candidate(self, items, cited, d, t, W, record):
        """A profile revision: every stated field gets the rule of its stated direction (or loses its unconditional
        rule), the strengths fitted together on FIT (coordinate ascent over the shape families). Implementation: on the
        cited examples the judge records the stated levels, each fitted rule scores its item as stated there, and the
        revision moves at least `min_moved` of the CHECK pairs."""
        items = [i for i in items if i['field'] in self.ev.fields]
        wants = {i['field']: {'direction': i['expected_direction'], 'value': i['expected_value']
                              if i['expected_direction'] in ('value_good', 'value_bad', 'middle_best') else ''}
                 for i in items}
        if not wants:
            record['implementation'] = {'passed': False, 'reason': 'the profile names no known field'}
            return None
        cases = [c for f in sorted({c['field'] for c in cited if c['field'] in wants
                                    and wants[c['field']]['direction'] != 'remove'})
                 for c in self._cases(f, [x for x in cited if x['field'] == f], record['shown'])]
        if not self._judge_verdict(cases, len(cited), record):
            return None
        C, base = W.copy(), None
        for f, w in wants.items():  # removals first, then the stated rules fitted in turn until nothing changes
            if w['direction'] == 'remove':
                C.rules = [r for r in C.rules if not (r['field'] == f and not r.get('when'))]
        for _ in range(3):
            for f, w in wants.items():
                if w['direction'] == 'remove':
                    continue
                spec = self.ev.fields[f]
                got = fit_rule(t['fit'], C, f, spec, None, None, tie=self.cfg['tie'], require_gain=False,
                               scales=(0.5, 1.0, 2.0, 4.0),  # small strengths too: many weak dimensions weigh together
                               keep=self._states(spec, w, [c for c in cases if c['agrees'] and c['field'] == f]))
                if got:
                    C = got[0]
            v = t['fit'].mean_value(C, self.cfg['tie'])
            if base is not None and v <= base + 1e-9:
                break
            base = v
        rules = {r['field']: r for r in C.rules if not r.get('when')}
        record['rules'] = [rules.get(f) or {'field': f, 'removed': True} for f in wants]
        fires = [x for f in wants if f in rules for x in self._fires(
            rules[f], self.ev.fields[f], wants[f], [c for c in cases if c['agrees'] and c['field'] == f])]
        scored = sum(fires) / len(fires) if fires else 0.0
        moved, n = self.moved(t['check'], W, C, d['class'])
        missing = [f for f, w in wants.items() if w['direction'] != 'remove' and f not in rules]
        ok = scored >= self.cfg['min_match'] and moved >= self.cfg['min_moved'] and not missing
        record['implementation'] = {'passed': ok, 'stated': wants, 'item_scored_as_stated': round(scored, 3),
                                    'moved_share': round(moved, 3), 'direction_pairs_on_check': n}
        if not ok:
            record['implementation']['reason'] = (
                f'no rule of the stated direction that scores the cited levels as stated for {missing}' if missing else
                f'the rules score their items as stated on {scored:.0%} of the examples where the judge recorded them, '
                f'and the revision moves {moved:.0%} of the CHECK pairs')
        return C

    def moved(self, table, W, C, cls):
        """Share of the direction's pairs whose margin the candidate moves."""
        m0, m1 = table.margins(W), table.margins(C)
        idx = [i for i, r in enumerate(table.rows) if in_class(r, cls, self.ev.fields)]
        return sum(abs(m1[i] - m0[i]) > 1e-9 for i in idx) / max(len(idx), 1), len(idx)

    # ------------------------------------------------------------------ effectiveness
    def effectiveness(self, table, W, C, cls):
        """Changed decisions on CHECK: better vs worse overall (one-sided sign test) with a positive vote-weighted gain,
        and no significant harm outside the direction's class."""
        v0, v1 = table.values(table.margins(W), self.cfg['tie']), table.values(table.margins(C), self.cfg['tie'])
        dv = v1 - v0
        inside = [in_class(r, cls, self.ev.fields) for r in table.rows]
        better, worse = int((dv > 1e-9).sum()), int((dv < -1e-9).sum())
        ob = sum(1 for x, i in zip(dv, inside) if x > 1e-9 and not i)
        ow = sum(1 for x, i in zip(dv, inside) if x < -1e-9 and not i)
        p, gain = sign_test(better, worse), float(dv.mean()) if len(dv) else 0.0
        harm = sign_test(ow, ob) < self.cfg['alpha']
        verdict = ('passed' if p < self.cfg['alpha'] and gain > 0 and not harm else
                   'against' if better <= worse or gain <= 0 or harm else 'inconclusive')
        return {'verdict': verdict, 'better': better, 'worse': worse, 'p': round(p, 4), 'gain': round(gain, 4),
                'outside': {'better': ob, 'worse': ow}, 'collateral_harm': bool(harm)}

    # ------------------------------------------------------------------ run
    def run(self):
        path = self.out / 'state.json'
        state = json.loads(path.read_text()) if path.exists() else {
            'step': 0, 'directions': [], 'lessons': [], 'versions': None, 'validations': [],
            'pool': [{**x, 'tries': 0} for x in self.pool_init], 'screened': list(self.screened_init)}
        state.setdefault('pool', [])
        state.setdefault('screened', [])
        if 'spec' in state:
            self.ev = Evaluator(state['spec'])
        self.collect(list(self.pairs.values()))
        v = state['versions'] or {k: self.ev.program.to_json() for k in ('W', 'R', 'B')}
        W, R, B = (Program.from_json(v[k]) for k in ('W', 'R', 'B'))

        def save():
            state['versions'] = {'W': W.to_json(), 'R': R.to_json(), 'B': B.to_json()}
            state['spec'] = {**self.ev.spec, 'program': B.to_json()}
            path.write_text(_dumps(state, indent=1))

        def done(s, d):
            state['step'] = s
            save()
            print(_dumps({'step': s, 'direction': d['id'], 'problem': d['class'], 'attempt': d['attempts'][-1],
                          'status': d['status'], 'validation': d.get('validation')}), flush=True)
        for s in range(state['step'] + 1, self.cfg['steps'] + 1):
            t = self.tables()
            d = next((x for x in state['directions'] if x['status'] == 'open'), None)
            if d is None:
                W, R = B.copy(), B.copy()  # a new direction starts from the best validated evaluator
                d = self.open_direction(state, t, B, s)
                if d is None:
                    state['stopped'] = f'step {s}: no error class left'
                    break
            if d['class']['kind'] == 'screen':
                record = self.screen(state, d, t, W, s)
                d['attempts'].append(record)
                d['status'], d['end'] = 'closed', f"screened {len(record['screened'])}, pooled {len(record['pooled'])}"
                self.drop_unused(W, R, B)
                done(s, d)
                continue
            if d['class']['kind'] == 'aggregate':
                record, C = self.aggregate(state, d, t, W, s)
                record['effectiveness'] = self.effectiveness(t['check'], W, C, d['class'])
                verdict = record['effectiveness']['verdict']
                record['decision'] = 'confirm' if verdict == 'passed' else 'stage' if verdict == 'inconclusive' else 'rollback'
                if verdict != 'against':
                    W = C.copy()  # validation decides
                d['attempts'].append(record)
                W, R, B = self.end(state, d, f'aggregate: {reading(record)}', W, R, B, s)
                done(s, d)
                continue
            prop, shown = self.propose(state, d, t['fit'], W)
            state['lessons'] = prop['lessons']
            record = {'step': s, 'kind': prop['step'], 'hypothesis': prop['hypothesis'], 'change': prop['change'],
                      'cited_examples': prop['cited_examples'], 'shown': shown,
                      'diagnosis': prop.get('diagnosis') or []}
            if prop['step'] == 'close':
                d['attempts'].append({**record, 'reason': prop['reason']})
                W, R, B = self.end(state, d, 'closed by the agent: ' + prop['reason'], W, R, B, s)
            else:
                C = self.candidate(prop, d, t, W, record)
                impl = record['implementation']['passed']
                if impl:
                    record['effectiveness'] = self.effectiveness(t['check'], W, C, d['class'])
                verdict = (record.get('effectiveness') or {}).get('verdict')
                if verdict == 'passed':
                    record['decision'] = 'confirm'
                    W, R = C.copy(), C.copy()
                    d['stages'], d['inconclusive'] = 0, False
                elif C is not None and verdict != 'against' and d.get('stages', 0) < self.cfg['stage_limit']:
                    record['decision'] = 'stage'  # not yet implemented, or inconclusive: keep working from it
                    W = C.copy()
                    d['stages'] = d.get('stages', 0) + 1
                    d['inconclusive'] = verdict == 'inconclusive'
                elif d.get('inconclusive'):  # back to the inconclusive candidate it was refined from: validation
                    record['decision'] = 'rollback to the staged candidate'  # decides on it when the direction ends
                else:
                    record['decision'] = 'rollback'
                    W = R.copy()
                d['attempts'].append(record)
                self.drop_unused(W, R, B)
                if verdict == 'against':
                    W, R, B = self.end(state, d, 'implemented; effectiveness against: ' + reading(record), W, R, B, s)
                elif sum(not a.get('implementation', {}).get('passed')
                         for a in d['attempts']) >= self.cfg['max_repairs']:
                    W, R, B = self.end(state, d, f'{self.cfg["max_repairs"]} attempts without an implementation pass',
                                       W, R, B, s)
                elif len(d['attempts']) >= self.cfg['max_steps']:
                    W, R, B = self.end(state, d, f'{self.cfg["max_steps"]} attempts', W, R, B, s)
            done(s, d)
        d = next((x for x in state['directions'] if x['status'] == 'open'), None)
        if d is not None:
            W, R, B = self.end(state, d, 'step budget reached', W, R, B, state['step'])
        save()
        self.ev.program = B
        self.drop_unused(B)
        self.ev.save(self.out / 'final.json')
        return self.ev

    def open_direction(self, state, t, B, s):
        """The next problem: a field class worth min_gain, else a residual class; a problem already taken up can be
        taken up again (with another correction) up to max_reopen times, after the untried ones."""
        profiled = [x for x in state['directions'] if x['class']['kind'] == 'profile']
        fields_now = sorted({r['field'] for r in B.rules})  # re-profile whenever the validated program gained fields
        pooled = sorted(x['field'] for x in state.get('pool', []))
        new_in_pool = [x for x in state.get('pool', []) if not x.get('aggregated')]
        # enough new pooled distinctions: weigh them all together (after the first profile, if there is one)
        if (profiled or not self.cfg['profile']) and len(new_in_pool) >= self.cfg['pool_min']:
            cls = {'field': None, 'when': None, 'kind': 'aggregate', 'value': None, 'direction': None,
                   'n': len(t['fit']), 'pooled_fields': pooled}
            d = {'id': f'd{len(state["directions"]) + 1}', 'class': cls, 'status': 'open', 'attempts': [], 'opened': s}
            state['directions'].append(d)
            return d
        if self.cfg['profile'] and (not profiled or set(fields_now) - set(profiled[-1].get('fields_at_open', []))):
            m = t['fit'].margins(B)  # first: how the program as a whole uses the observed fields
            cls = {'field': None, 'when': None, 'kind': 'profile', 'value': None, 'direction': None, 'n': len(t['fit']),
                   'wrong_or_tied': int(sum(x * people_sign(r) <= self.cfg['tie'] for x, r in zip(m, t['fit'].rows))),
                   'fields_used': sorted({r['field'] for r in B.rules}),
                   'fields_unused': sorted(set(self.ev.fields) - {r['field'] for r in B.rules})}
            d = {'id': f'd{len(state["directions"]) + 1}', 'class': cls, 'status': 'open', 'attempts': [], 'opened': s,
                 'fields_at_open': fields_now}
            state['directions'].append(d)
            return d
        if self.cfg['screen'] and sum(x['class']['kind'] == 'screen' for x in state['directions']) < self.cfg['screen']:
            d = {'id': f'd{len(state["directions"]) + 1}', 'status': 'open', 'attempts': [], 'opened': s,
                 'class': {'field': None, 'when': None, 'kind': 'screen', 'value': None, 'direction': None,
                           'n': len(t['fit'])}}
            state['directions'].append(d)
            return d
        times = Counter(_dumps([x['class']['field'], x['class']['when'], x['class']['kind']])
                        for x in state['directions'])
        cands = [c for c in diagnose(t['fit'], B, self.ev.fields, self.ev.sheet_fields, self.cfg['tie'])
                 if times[_dumps([c['field'], c['when'], c['kind']])] < self.cfg['max_reopen']]
        cands.sort(key=lambda c: times[_dumps([c['field'], c['when'], c['kind']])])  # stable: untried first
        cls = (next((c for c in cands if c['kind'] != 'residual' and c['gain_max'] >= self.cfg['min_gain']), None)
               or next((c for c in cands if c['kind'] == 'residual'), None))
        if cls is None:
            return None
        d = {'id': f'd{len(state["directions"]) + 1}', 'class': cls, 'status': 'open', 'attempts': [], 'opened': s}
        state['directions'].append(d)
        return d

    def end(self, state, d, why, W, R, B, s):
        """End a direction: validation compares W with B on CONFIRM and updates B. Returns (W, R, B)."""
        d['status'], d['end'] = 'closed', why
        if _dumps(W.to_json()) != _dumps(B.to_json()):
            used = {r['field'] for r in W.rules}
            self.collect(self.parts['confirm'], groups=[g['name'] for g in self.ev.spec['groups']
                                                        if set(g['fields']) & used])  # cached where observed
            t = self.tables()
            val = self.validate(t['confirm'], B, W, k=self.cfg['prior_validations'] + len(state['validations']) + 1)
            if val['selected']:  # a field replaced by a revision in the selected version is retired
                for old in {o for a in d['attempts'] for o in a.get('retires', [])}:
                    if all(r['field'] != old for r in W.rules):
                        self.ev.retire(old)
                B = W.copy()
            d['validation'] = {'selected': val['selected'], 'best_score': round(t['confirm'].mean_value(B), 4)}
            state['validations'].append({'step': s, 'direction': d['id'], **val})
        if state.get('pool'):  # installed or repeatedly unused distinctions leave the pool
            used = {r['field'] for r in B.rules}
            state['pool'] = [x for x in state['pool'] if x['field'] not in used and x['tries'] < self.cfg['pool_tries']]
        self.drop_unused(B)  # the next direction starts from B; a rejected change survives only as a record
        return B.copy(), B.copy(), B

    def validate(self, table, B, W, k=1):
        """W vs B on CONFIRM. The k-th selection made on the same CONFIRM must clear z >= Phi^-1(1 - alpha_c / k)
        (alpha_c = 1 - Phi(confirm_z)): trying many candidates on one validation set would otherwise select luck."""
        from statistics import NormalDist
        nd = NormalDist()
        zk = nd.inv_cdf(1 - (1 - nd.cdf(self.cfg['confirm_z'])) / k) if self.cfg['spend'] else self.cfg['confirm_z']
        v0, v1 = table.values(table.margins(B), self.cfg['tie']), table.values(table.margins(W), self.cfg['tie'])
        by = defaultdict(list)
        for a, b, r in zip(v1, v0, table.rows):
            by[r['input']].append(a - b)
        bs = bootstrap(by)
        return {'diff': bs['diff'], 'ci': bs['ci'], 'z': round(bs['z'], 2), 'better': int((v1 - v0 > 1e-9).sum()),
                'worse': int((v1 - v0 < -1e-9).sum()), 'z_required': round(zk, 2), 'k': k,
                'selected': bool(bs['z'] >= zk)}

    # ------------------------------------------------------------------ screen and accumulate
    def screen(self, state, d, t, W, s):
        """Screen candidate distinctions by the decisions they fix: the agent writes screen_size questions about one
        output (led by explanations of many errors), the judge records them on FIT and CHECK, and each question that
        fixes decisions when added to the current program (sign test on FIT, net gain on CHECK) goes to the pool. The
        side people favour is learned from FIT, not taken from the proposal. Nothing is installed here: an aggregate
        later weighs the pool together and is validated like any other change."""
        fit = t['fit']
        show = lambda q: {'favored': q.get('favored'), 'net_decisions_fixed_fit': q.get('net_fit'),
                          'net_decisions_fixed_check': q.get('net_check'),
                          'people_favour': ('the answer you favoured' if q.get('direction', 1) == 1 else
                                            'the OPPOSITE of the answer you favoured'),
                          'judge_answers_pct': q.get('answers_pct')}
        rec = {q['question']: q for q in state.get('screened', [])}  # every distinction screened so far (all runs)
        known = [{'distinction': q['question'][:300], **show(q)} for q in rec.values() if q.get('pooled')]
        earlier = [{'question': q['question'][:300], **show(q)} for q in rec.values() if not q.get('pooled')]
        rep = residual_report(fit, W, self.ev.fields, self.ev.sheet_fields)
        wrong = self.stratified_errors(fit, W, d['class'], d['id'])[:8]
        blocks = [text(_dumps({'current_fields': {k: v['definition'][:300] for k, v in self.ev.fields.items()},
                               'residual_report': {k: v for k, v in rep.items() if k != 'fields'},
                               'found_fixing_decisions': known, 'screened_not_kept': earlier})),
                  text('Example errors (A = the output people chose):')]
        for i, r in enumerate(wrong):
            p = self.pairs[r['pid']]
            blocks.append(text(_dumps({'example': i, 'task': p['task'][:600], 'sheet': r['sheet']})))
            for lab, side in (('A', 'winner'), ('B', 'loser')):
                blocks.append(text(f'Output {lab}:' + (f"\n{p[side]['content'][:CONTENT_CHARS]}" if p[side].get('content') else '')))
                blocks += [image(path, 512) for path in p[side].get('images', [])[:2]]
        if self.cfg['screen_explain']:  # hypotheses from MANY pairs, each explained on its own, merged by the screener
            many = self.explain_rows(fit, W, d)
            ex = [f"{x['kind'].strip()}: {x['property'].strip()}" for x in self.explain_errors(many, W) if x.get('kind')]
            blocks.insert(1, text(_dumps({'explanations_of_errors': {
                'n_explained': len(ex), 'note': 'each pair explained on its own (kind: what about the chosen A people '
                                                'preferred); merge them and look for kinds that recur', 'explanations': ex}})))
        k = self.cfg['screen_size']
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['what_fixing_ones_share', 'questions'],
                  'properties': {'what_fixing_ones_share': _S, 'questions': {
                      'type': 'array', 'minItems': k, 'maxItems': k, 'items': {
                          'type': 'object', 'additionalProperties': False, 'required': ['question', 'favored', 'scale'],
                          'properties': {'question': _S, 'favored': {'type': 'string', 'enum': ['yes', 'no']},
                                         'scale': {'type': 'string', 'enum': ['yes_no', 'three_level']}}}}}}
        out = call_json(model=self.cfg['model'], name='screen', reasoning_effort=self.cfg['effort'], schema=schema,
                        system=SCREEN.replace('{domain}', self.cfg['domain']).replace('{k}', str(k)), content=blocks,
                        cache_dir=self.cache / 'propose')
        qs = out['questions']
        tag = hashlib.sha256(_dumps(qs).encode()).hexdigest()[:6]  # unique across runs (a resumed pool mixes runs)

        def field(q):
            if q.get('scale') == 'three_level':  # a graded quality: low / medium / high, high favoured
                return {'definition': q['question'] + " Answer low, medium or high; not_applicable only when the "
                                                      "question's condition does not hold for this task.",
                        'values': LEVELS3 + ['not_applicable'], 'na': ['not_applicable'], 'favored': 'high',
                        'scale': 'three_level'}
            return {'definition': q['question'] + " Answer not_applicable only when the question's condition does not "
                                                  "hold for this task.",
                    'values': ['no', 'yes', 'not_applicable'], 'na': ['not_applicable'], 'favored': q['favored']}
        group = {'name': f'g_screen_{tag}', 'fields': {f's{tag}_{i}': field(q) for i, q in enumerate(qs)}}
        self.ev.spec['groups'].append(group)
        self.collect(self.parts['fit'] + self.parts['check'], groups=[group['name']])
        t.update(self.tables())
        screened, pooled = [], []
        for (name, spec), q in zip(group['fields'].items(), qs):
            fx = self.fixes(t, W, name, spec)
            ok = fx['net_fit'] > 0 and fx['p_fit'] < self.cfg['screen_p'] and fx['net_check'] > 0
            # how the judge answered it, one output at a time: a question most outputs get the same answer to cannot
            # separate them - the screener sees this to rewrite such questions
            ans = Counter(r[side].get(name) for r in t['fit'].rows for side in ('w', 'l'))
            tot = sum(ans.values()) or 1
            screened.append({'field': name, 'question': q['question'], 'favored': q['favored'], 'scale': q['scale'],
                             'answers_pct': {a: round(100 * v / tot) for a, v in ans.most_common() if a is not None},
                             'pooled': ok, **fx})
            state.setdefault('screened', []).append(screened[-1])
            if ok and name not in {x['field'] for x in state['pool']}:
                extra = {'favored': _flipped(spec)['favored']} if fx['direction'] == -1 else {}
                state['pool'].append({'field': name, 'group': json.loads(_dumps(group)),  # exactly as observed (cached)
                                      **extra, 'from': d['id'], 'tries': 0})
                pooled.append(name)
        return {'step': s, 'kind': 'screen', 'hypothesis': f'{k} candidate distinctions screened by decisions fixed',
                'change': {'kind': 'screen', 'questions': qs}, 'shown': [r['pid'] for r in wrong],
                'screened': screened, 'pooled': pooled, 'pattern': out.get('what_fixing_ones_share')}

    def explain_rows(self, fit, W, d):
        """The FIT pairs to explain: the program's errors (default), the pairs it is least sure about (right and wrong),
        or a random sample."""
        n, src = self.cfg['screen_explain'], self.cfg['explain_from']
        if src == 'random':
            return random.Random(d['id'] + '_random').sample(fit.rows, min(n, len(fit.rows)))
        if src == 'uncertain':  # explaining only errors tends to describe the reverse of the program's own features
            m = fit.margins(W)
            order = sorted(range(len(fit.rows)), key=lambda i: (abs(float(m[i])), random.Random(d['id'] + str(i)).random()))
            return [fit.rows[i] for i in order[:n]]
        return self.stratified_errors(fit, W, d['class'], d['id'] + '_explain')[:n]

    def explain_errors(self, rows, prog=None):
        """One short explanation per pair (what about the chosen output A people preferred), in parallel; or, with
        explain_sets k > 1, a few recurring signatures per set of k chosen outputs against their counterparts. With
        explain_aware the explainer sees what the program already records and names what it does not capture."""
        from concurrent.futures import ThreadPoolExecutor
        known = ''
        if self.cfg['explain_aware'] and prog is not None:
            used = sorted({r['field'] for r in prog.rules} & set(self.ev.fields))
            known = ('\nThe evaluator ALREADY records these (and still found this hard); name what they do not '
                     'capture:\n' + '\n'.join(f"- {self.ev.fields[f]['definition'][:160]}" for f in used))
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['property', 'kind'],
                  'properties': {'property': _S, 'kind': _S}}

        def ask(name, system, schema, blocks, empty):
            try:
                return call_json(model=self.cfg['model'], name=name, reasoning_effort=self.cfg['effort'], schema=schema,
                                 system=system.replace('{domain}', self.cfg['domain']) + known, content=blocks,
                                 cache_dir=self.cache / 'explain')
            except AuthError:
                raise
            except Exception:  # one failed explanation does not stop the screen
                return empty

        def one(r):
            p = self.pairs[r['pid']]
            blocks = [text('Request:\n' + p['task'][:1500])]
            for lab, side in (('A (chosen)', 'winner'), ('B', 'loser')):
                blocks.append(text(f'Output {lab}:' + (f"\n{p[side]['content'][:4000]}" if p[side].get('content') else '')))
                blocks += [image(path, 768) for path in p[side].get('images', [])[:2]]
            return ask('explain', EXPLAIN, schema, blocks, {})
        k = self.cfg['explain_sets']
        if k > 1:  # set-level contrast: the chosen outputs of k pairs against their counterparts, as two sets
            sschema = {'type': 'object', 'additionalProperties': False, 'required': ['signatures'], 'properties': {
                'signatures': {'type': 'array', 'maxItems': 3, 'items': schema}}}

            def chunk(rs):
                blocks = []
                for lab, side in (('SET A (chosen)', 'winner'), ('SET B (not chosen)', 'loser')):
                    blocks.append(text(lab + ':'))
                    for i, r in enumerate(rs):
                        p = self.pairs[r['pid']]
                        blocks.append(text(f'{lab[:5]} #{i + 1} - request: {p["task"][:200]}' +
                                           (f"\n{p[side]['content'][:1500]}" if p[side].get('content') else '')))
                        blocks += [image(path, 384) for path in p[side].get('images', [])[:1]]
                return ask('explain_sets', EXPLAIN_SETS, sschema, blocks, {}).get('signatures', [])
            with ThreadPoolExecutor(min(self.cfg['workers'], 32)) as ex:
                return [x for g in ex.map(chunk, [rows[i:i + k] for i in range(0, len(rows), k)]) for x in g]
        with ThreadPoolExecutor(min(self.cfg['workers'], 64)) as ex:
            return list(ex.map(one, rows))

    def fixes(self, t, W, name, spec, strengths=(0.25, 0.5, 1.0)):
        """Decisions a screened distinction fixes when added to program W as a linear rule of strength u: u and the
        favoured side are chosen together on FIT by net decisions fixed (people may favour the opposite of what was
        proposed); reported on FIT with a one-sided sign test, and on CHECK at that u."""
        def net(tab, u):
            C = W.copy()
            C.rules.append({'field': name, 'when': None, 'utilities': _q_util(spec if u > 0 else _flipped(spec), abs(u))})
            v0, v1 = tab.values(tab.margins(W), self.cfg['tie']), tab.values(tab.margins(C), self.cfg['tie'])
            return int((v1 - v0 > 1e-9).sum()), int((v1 - v0 < -1e-9).sum())
        best = max(list(strengths) + [-u for u in strengths], key=lambda u: (lambda b, w: b - w)(*net(t['fit'], u)))
        bf, wf = net(t['fit'], best)
        bc, wc = net(t['check'], best)
        return {'u': abs(best), 'direction': 1 if best > 0 else -1, 'net_fit': bf - wf, 'fixed_fit': bf, 'broken_fit': wf,
                'p_fit': round(sign_test(bf, wf), 4), 'net_check': bc - wc, 'fixed_check': bc, 'broken_check': wc}

    def aggregate(self, state, d, t, W, s):
        """The pooled distinctions added with EQUAL strength (each a linear rule over its answers, its favoured side as
        learned on FIT, one common strength u fitted on FIT): many weak signals add up, and one parameter for all of
        them does not overfit the way a strength per field does."""
        self.add_pool(state)
        t.update(self.tables())
        for x in state['pool']:
            x['tries'] += 1
            x['aggregated'] = True
        pool = [x for x in state['pool'] if x['field'] in self.ev.fields]

        def with_u(u):
            C = W.copy()
            for x in pool:
                spec = self.ev.fields[x['field']]
                if x.get('favored'):
                    spec = {**spec, 'favored': x['favored']}
                C.rules = [r for r in C.rules if r['field'] != x['field']] + [
                    {'field': x['field'], 'when': None, 'utilities': _q_util(spec, u)}]
            return C
        best = max((0.1, 0.25, 0.5, 1.0, 2.0), key=lambda u: t['fit'].mean_value(with_u(u), self.cfg['tie']))
        C = with_u(best)
        moved, n = self.moved(t['check'], W, C, d['class'])
        return ({'step': s, 'kind': 'aggregate', 'hypothesis': f'{len(pool)} pooled distinctions, equal strength',
                 'change': {'kind': 'aggregate', 'fields': [x['field'] for x in pool], 'strength': best},
                 'implementation': {'passed': True, 'moved_share': round(moved, 3), 'direction_pairs_on_check': n}}, C)

    def add_pool(self, state):
        """Put the pooled distinctions' groups back into the evaluator (observations are cached), each group once."""
        have = {g['name'] for g in self.ev.spec['groups']}
        groups = []
        for x in state['pool']:
            if x['group']['name'] not in have:
                have.add(x['group']['name'])
                groups.append(x['group'])
        self.ev.spec['groups'] += groups
        if groups:
            self.collect(self.parts['fit'] + self.parts['check'], groups=[g['name'] for g in groups])
        return [x['field'] for x in state['pool']]

    def drop_unused(self, *progs):
        """Remove added observation groups that no kept version uses."""
        used = {r['field'] for p in progs for r in p.rules}
        self.ev.spec['groups'] = [g for g in self.ev.spec['groups']
                                  if not g['name'].startswith('g_') or set(g['fields']) & used]
