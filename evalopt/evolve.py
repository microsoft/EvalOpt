"""Depth-first evaluator evolution (EvalOpt): directions, implementation and effectiveness checks, W / R / B versions,
lessons, and validation-based selection.

A DIRECTION is a problem of the current evaluator and one correction. The problem is an error class found without model
calls (directions.diagnose: a field the program under-uses, or a residual class - the pairs of a task condition the
program gets wrong or ties). The correction is the agent's hypothesis about the raters and the change that implements
it: a `rule` on an existing field (optionally for tasks matching a sheet condition), a new observation `field`, or a
`revise`d field. Revisions within a direction repair or refine the same correction; a different correction is a new
direction, and a problem can be taken up again with a different correction.

Each attempt cites example errors of the direction and states what the evaluator should record on them.
  implementation  does the evaluator's intermediate process show the hypothesized phenomenon, item by item? On the
                  cited examples the judge must record the stated levels (at least `min_match` of at least
                  `min_examples` examples; for a mismatch the judge's evidence and a second look are recorded), and the
                  change - a rule of the stated direction whose strength is fitted on FIT - must score the item as
                  stated there (it applies, and favours the side that the stated levels and direction make better) and
                  move at least `min_moved` of the direction's CHECK pairs. Whether the final decisions are right is
                  the effectiveness check's question, not this one.
  effectiveness   do rankings agree more often with the raters? On CHECK, among the changed decisions: better vs worse
                  (one-sided exact sign test) with a positive vote-weighted gain, and no significant harm outside the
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
part, which no training decision uses (one-sided input-clustered bootstrap, z >= confirm_z); B is updated if W is
better. The next direction starts from W = R = B. The agent sees every earlier attempt with what it showed and keeps
LESSONS (findings with evidence). Search returns B.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .data import bootstrap, sign_test, split
from .directions import Table, association, diagnose, fit_rule, in_class, people_sign, quality
from .evaluator import Evaluator
from .llm import DEFAULT_MODEL, call_json, image, text
from .program import Program

GLANCE_PX = 384

PROPOSE = """You evolve a pointwise evaluator of {domain} outputs so that it agrees with how people choose.
The evaluator is: a TASK SHEET written once per task, OBSERVATIONS of one candidate (fields with operational
definitions and levels, recorded by a judge who sees the task, the sheet and ONE candidate) and a PREFERENCE PROGRAM
(utilities per observed value, optionally only for tasks matching a sheet condition; utilities are fitted from data).

Work proceeds in DIRECTIONS: a problem of the evaluator (an error class, with numbered example errors - A is the
candidate people preferred, B the other - and the fields whose observations differ) and ONE correction.
- "start" (first attempt of a direction): the hypothesis about the raters and the change that implements it.
- "repair": the last attempt was not implemented (the evaluator did not show the phenomenon) or was inconclusive (an
  improvement too small to be significant): change the implementation or the scope of the SAME correction - definition,
  levels, view, condition - using what the record shows.
- "close": the direction is done; say why.
Changes: "rule" on an existing field (expected_direction: higher_better / lower_better, value_good / value_bad with
expected_value, or remove; its strength is fitted), "field" (a new observation field), "revise" (a replacement for an
existing field; set "replaces"), "none" (with close). A field must define a DISTINCTION THAT RATERS CARE ABOUT AND THAT
A JUDGE SEEING ONE CANDIDATE CAN DECIDE: what to look at and where one level ends and the next begins; no abstract
quality words; no exemption that lets the cases you want to separate pass as equal. View "glance" shows a small image
(what anyone notices at first sight), "full" the full resolution.

In "cited_examples" list at least five of the numbered example errors that the correction explains, with the level of
the field for A and for B (not needed to remove a rule). The IMPLEMENTATION CHECK inspects the evaluator's intermediate
process on exactly those examples, item by item: does the judge record the item as you state, and does the scoring then
use that item as stated (the rule applies there and favours the side the stated levels make better)? It is about the
specific item, not whether the final decision is right; when the judge disagrees, the record shows what it saw and its
second look. Read it before repairing: if the judge is stable and its evidence fits the images, your stated levels were
wrong - the item does not explain these errors - so change the hypothesis (a new correction, or close) instead of
rewording the definition; only when the judge is unstable or misreads the images is the definition to be repaired.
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

_S = {'type': 'string'}
_LESSON = {'type': 'object', 'additionalProperties': False,
           'required': ['rule', 'evidence', 'example', 'context', 'exceptions', 'preserve'],
           'properties': {k: _S for k in ('rule', 'evidence', 'example', 'context', 'exceptions', 'preserve')}}
_PROPOSAL = {'type': 'object', 'additionalProperties': False,
             'required': ['step', 'hypothesis', 'change', 'cited_examples', 'reason', 'lessons'],
             'properties': {
                 'step': {'type': 'string', 'enum': ['start', 'repair', 'close']}, 'hypothesis': _S, 'reason': _S,
                 'lessons': {'type': 'array', 'items': _LESSON},
                 'change': {'type': 'object', 'additionalProperties': False, 'required': ['kind', 'rule', 'field'],
                            'properties': {
                                'kind': {'type': 'string', 'enum': ['rule', 'field', 'revise', 'none']},
                                'rule': {'type': 'object', 'additionalProperties': False,
                                         'required': ['field', 'when_field', 'when_values', 'decisive',
                                                      'expected_direction', 'expected_value'],
                                         'properties': {'field': _S, 'when_field': _S,
                                                        'when_values': {'type': 'array', 'items': _S},
                                                        'decisive': {'type': 'boolean'},
                                                        'expected_direction': {'type': 'string', 'enum': [
                                                            'higher_better', 'lower_better', 'value_good', 'value_bad',
                                                            'remove']},
                                                        'expected_value': _S}},
                                'field': {'type': 'object', 'additionalProperties': False,
                                          'required': ['name', 'replaces', 'definition', 'values', 'ordered', 'view'],
                                          'properties': {'name': _S, 'replaces': _S, 'definition': _S,
                                                         'values': {'type': 'array', 'items': _S},
                                                         'ordered': {'type': 'boolean'},
                                                         'view': {'type': 'string', 'enum': ['full', 'glance']}}}}},
                 'cited_examples': {'type': 'array', 'items': {
                     'type': 'object', 'additionalProperties': False, 'required': ['example', 'A_level', 'B_level'],
                     'properties': {'example': {'type': 'integer'}, 'A_level': _S, 'B_level': _S}}}}}


def _levels(spec):
    return [v for v in spec['values'] if v not in spec.get('na', [])]


def rule_direction(rule, spec):
    """What a rule rewards: higher_better / lower_better (ordered), value_good / value_bad + value, or remove (None)."""
    if rule is None:
        return {'direction': 'remove', 'value': ''}
    u = rule['utilities']
    if spec.get('ordered'):
        vals = _levels(spec)
        step = u.get(vals[-1], 0.0) - u.get(vals[0], 0.0)
        if step:
            return {'direction': 'higher_better' if step > 0 else 'lower_better', 'value': ''}
    v = max(u, key=lambda k: abs(u[k]))
    return {'direction': 'value_good' if u[v] > 0 else 'value_bad', 'value': v}


def stated_direction(spec, cited):
    """The direction cited examples state for a new field: A at the higher or lower level (ordered), or A's value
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
            what = (ch['rule'] if ch['kind'] == 'rule' else
                    {k: ch['field'].get(k) for k in ('name', 'replaces', 'definition', 'values', 'view')}
                    if ch['kind'] in ('field', 'revise') else None)
            out.append({'attempt': f"{d['id']}.{a['step']}",
                        'problem': d['class'].get('field') or d['class'].get('when'),
                        'hypothesis': a['hypothesis'][:300], 'kind': ch['kind'], 'change': what,
                        'fitted_rule': a.get('rule'), 'examples': {k: (a.get('examples') or {}).get(k)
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
                 confirm_z=1.64, min_gain=10.0, min_moved=.05, min_examples=5, min_match=.7, examples=12,
                 domain='text-to-image'):
        self.ev, self.out = evaluator, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.parts = split(pairs, {'fit': fit, 'check': check, 'confirm': confirm})
        self.pairs = {p['pair_id']: p for v in self.parts.values() for p in v}
        self.cfg = dict(tie=tie, workers=workers, model=model or DEFAULT_MODEL, effort=effort, steps=steps,
                        max_steps=max_steps, max_repairs=max_repairs, stage_limit=stage_limit, max_reopen=max_reopen,
                        alpha=alpha, confirm_z=confirm_z, min_gain=min_gain, min_moved=min_moved,
                        min_examples=min_examples, min_match=min_match, examples=examples, domain=domain)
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

    def group_of(self, field):
        return next(g for g in self.ev.spec['groups'] if field in g['fields'])

    # ------------------------------------------------------------------ propose
    def propose(self, state, d, fit, prog):
        """The proposal and the pair ids of the numbered example errors it was shown - the same ones throughout a
        direction, so that a repair looks at the cases the previous attempt got wrong."""
        wrong = self.wrong_rows(fit, prog, d['class'])
        random.Random(d['id']).shuffle(wrong)
        ctx = {'direction': {'problem': d['class'], 'attempts': d['attempts']}, 'tried': history(state, d),
               'lessons': state['lessons'], 'program': prog.report(),
               'observation_fields': {k: {'definition': v['definition'], 'values': v['values'],
                                          'view': 'glance' if self.group_of(k).get('view_px') else 'full'}
                                      for k, v in self.ev.fields.items()},
               'field_quality': quality(fit, self.ev.fields),
               'sheet_fields': {k: v.get('values', 'list') for k, v in self.ev.sheet_fields.items()}}
        for n in (self.cfg['examples'], self.cfg['examples'] // 2, 0):  # a rejected request (image budget, content
            # policy) is retried with fewer examples, finally text only
            try:
                return self._propose(ctx, wrong[:n], refused(state, d)), [r['pid'] for r in wrong[:n]]
            except RuntimeError as e:
                if 'HTTP 400' not in str(e) or n == 0:
                    raise

    def _propose(self, ctx, wrong, refuse):
        blocks = []
        for i, r in enumerate(wrong):
            p = self.pairs[r['pid']]
            diff = {k: [r['w'].get(k), r['l'].get(k)] for k in self.ev.fields if r['w'].get(k) != r['l'].get(k)}
            blocks.append(text(_dumps({'example': i, 'task': p['task'][:600], 'sheet': r['sheet'],
                                       'people_preferred': 'A', 'share': r['share'], 'differing_fields_A_B': diff})))
            for lab, side in (('A', 'winner'), ('B', 'loser')):
                body = f"\n{p[side]['content'][:3000]}" if p[side].get('content') else ''
                blocks.append(text(f'Candidate {lab}:{body}'))
                blocks += [image(path, 512) for path in p[side].get('images', [])[:2]]
        content = [text(_dumps(ctx)), text('Example errors of this direction:'), *blocks]
        for _ in range(3):  # a proposal must cite the examples it explains and must not repeat a refuted rule
            prop = call_json(model=self.cfg['model'], name='step', reasoning_effort=self.cfg['effort'],
                             schema=_PROPOSAL, system=PROPOSE.replace('{domain}', self.cfg['domain']),
                             content=content, cache_dir=self.cache / 'propose')
            ch, problem = prop['change'], None
            if change_key(ch) in refuse:
                r = refuse[change_key(ch)]
                problem = (f'this exact change was found against in attempt {r["attempt"]}: {r["reading"]}. Propose a '
                           'different correction or close the direction.')
            elif prop['step'] != 'close' and ch['kind'] != 'none' and not (
                    ch['kind'] == 'rule' and ch['rule']['expected_direction'] == 'remove'):
                values = (ch['field']['values'] if ch['kind'] in ('field', 'revise') else
                          self.ev.fields.get(ch['rule']['field'], {}).get('values', []))
                ok = [c for c in prop['cited_examples'] if 0 <= c['example'] < len(wrong)
                      and c['A_level'] in values and c['B_level'] in values]
                if len(ok) < self.cfg['min_examples']:
                    problem = (f'"cited_examples" holds {len(ok)} valid entries; list at least '
                               f'{self.cfg["min_examples"]} of the numbered example errors, each with A_level and '
                               "B_level taken from the field's values. Return the complete proposal again.")
            if problem is None:
                return prop
            content = content + [text(_dumps({'your_proposal': prop, 'problem': problem}))]
        return prop

    # ------------------------------------------------------------------ implementation
    def example_check(self, name, cited, shown, record):
        """Does the judge record the stated levels on the cited examples? On a mismatch its evidence is recorded."""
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
            case = {'example': c['example'], 'pid': p['pair_id'], 'expected': want, 'observed': got, 'agrees': bool(ok)}
            if not ok:
                try:  # a second look with the evidence (its level also shows whether the judge is stable here)
                    look = {lab: self.ev.explain(self.group_of(name), name, p['task'], r['sheet'], p[side], self.cache)
                            for lab, side in (('A', 'winner'), ('B', 'loser'))}
                    case['judge_evidence'] = {lab: x['evidence'] for lab, x in look.items()}
                    case['second_look'] = (look['A']['level'], look['B']['level'])
                except RuntimeError:
                    pass
            cases.append(case)
        match = sum(c['agrees'] for c in cases) / len(cases) if cases else 0.0
        record['examples'] = {'cited': len(cited), 'observed': len(cases), 'match': round(match, 3), 'cases': cases}
        if len(cases) >= self.cfg['min_examples'] and match >= self.cfg['min_match']:
            return True
        miss = [c for c in cases if not c['agrees']]
        stable = sum(1 for c in miss if c.get('second_look') and tuple(c['second_look']) == tuple(c['observed']))
        record['implementation'] = {'passed': False, 'reason': (
            f'{len(cited)} usable examples cited (at least {self.cfg["min_examples"]} needed)' if len(cases) <
            self.cfg['min_examples'] else f'the judge records {match:.0%} of the {len(cases)} cited examples as stated '
            f'(needs {self.cfg["min_match"]:.0%}); on {stable} of the {len(miss)} mismatches the judge gives the same '
            'levels on a second look - if its evidence fits the images, the stated levels (the hypothesis) are wrong, '
            'not the definition')}
        return False

    def candidate(self, prop, d, t, W, record):
        """Build the candidate C from W and run the implementation check. Returns C (also when the check fails but C
        runs) or None."""
        ch, when, tier, drop = prop['change'], None, None, ()
        cited = [{'example': c['example'], 'A': c['A_level'], 'B': c['B_level']} for c in prop['cited_examples']]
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
            if ch['kind'] == 'revise':
                if f['replaces'] not in self.ev.fields:
                    record['implementation'] = {'passed': False, 'reason': 'revise: unknown field to replace'}
                    return None
                drop = (f['replaces'],)
            if not field or field in self.ev.fields or field in self.ev.spec.get('retired', []) or \
                    len(set(f['values'])) < 2:
                record['implementation'] = {'passed': False, 'reason': 'invalid field (name taken or < 2 values)'}
                return None
            spec = {'definition': f['definition'], 'values': f['values'], 'ordered': f['ordered']}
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
            fitted = fit_rule(t['fit'], W, field, spec, when, tier, tie=self.cfg['tie'], drop=drop, require_gain=False,
                              keep=lambda r: rule_direction(r, spec) == {**want, 'value': want['value'] if want[
                                  'direction'] in ('value_good', 'value_bad') else ''})
        if not fitted:
            record['implementation'] = {'passed': False, 'reason': (
                'the field has no rule to remove for these tasks' if want['direction'] == 'remove' else
                'no rule of the field has the stated direction')}
            return None
        C, rule = fitted
        record['rule'] = rule or {'field': field, 'when': when, 'removed': True}
        if drop:
            record['retires'] = list(drop)
        # does the scoring use the item as stated? On the cited examples where the judge recorded the stated levels,
        # the rule must apply and score the item in the stated direction (whatever the final decision)
        agreed = [c for c in (record.get('examples') or {}).get('cases', []) if c['agrees']]
        rows = {r['pid']: r for r in Table([self.pairs[c['pid']] for c in agreed], self.data).rows}
        item, fires = Program([rule]) if rule else None, []
        for c in agreed if item else []:
            r = rows.get(c['pid'])
            if r is not None:
                got = item.score(r['sheet'], r['w']) - item.score(r['sheet'], r['l'])
                fires.append(got * item_sign(spec, want, *c['observed']) > 1e-9)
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
            'step': 0, 'directions': [], 'lessons': [], 'versions': None, 'validations': []}
        if 'spec' in state:
            self.ev = Evaluator(state['spec'])
        self.collect(list(self.pairs.values()))
        v = state['versions'] or {k: self.ev.program.to_json() for k in ('W', 'R', 'B')}
        W, R, B = (Program.from_json(v[k]) for k in ('W', 'R', 'B'))

        def save():
            state['versions'] = {'W': W.to_json(), 'R': R.to_json(), 'B': B.to_json()}
            state['spec'] = {**self.ev.spec, 'program': B.to_json()}
            path.write_text(_dumps(state, indent=1))
        for s in range(state['step'] + 1, self.cfg['steps'] + 1):
            t = self.tables()
            d = next((x for x in state['directions'] if x['status'] == 'open'), None)
            if d is None:
                W, R = B.copy(), B.copy()  # a new direction starts from the best validated evaluator
                d = self.open_direction(state, t, B, s)
                if d is None:
                    state['stopped'] = f'step {s}: no error class left'
                    break
            prop, shown = self.propose(state, d, t['fit'], W)
            state['lessons'] = prop['lessons']
            record = {'step': s, 'kind': prop['step'], 'hypothesis': prop['hypothesis'], 'change': prop['change'],
                      'cited_examples': prop['cited_examples'], 'shown': shown}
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
            state['step'] = s
            save()
            print(_dumps({'step': s, 'direction': d['id'], 'problem': d['class'], 'attempt': d['attempts'][-1],
                          'status': d['status'], 'validation': d.get('validation')}), flush=True)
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
            val = self.validate(t['confirm'], B, W)
            if val['selected']:  # a field replaced by a revision in the selected version is retired
                for old in {o for a in d['attempts'] for o in a.get('retires', [])}:
                    if all(r['field'] != old for r in W.rules):
                        self.ev.retire(old)
                B = W.copy()
            d['validation'] = {'selected': val['selected'], 'best_score': round(t['confirm'].mean_value(B), 4)}
            state['validations'].append({'step': s, 'direction': d['id'], **val})
        self.drop_unused(B)  # the next direction starts from B; a rejected change survives only as a record
        return B.copy(), B.copy(), B

    def validate(self, table, B, W):
        v0, v1 = table.values(table.margins(B), self.cfg['tie']), table.values(table.margins(W), self.cfg['tie'])
        by = defaultdict(list)
        for a, b, r in zip(v1, v0, table.rows):
            by[r['input']].append(a - b)
        bs = bootstrap(by)
        return {'diff': bs['diff'], 'ci': bs['ci'], 'z': round(bs['z'], 2), 'better': int((v1 - v0 > 1e-9).sum()),
                'worse': int((v1 - v0 < -1e-9).sum()), 'selected': bool(bs['z'] >= self.cfg['confirm_z'])}

    def drop_unused(self, *progs):
        """Remove added observation groups that no kept version uses."""
        used = {r['field'] for p in progs for r in p.rules}
        self.ev.spec['groups'] = [g for g in self.ev.spec['groups']
                                  if not g['name'].startswith('g_') or set(g['fields']) & used]
