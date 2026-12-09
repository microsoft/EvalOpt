"""Changes the agent proposes and states: a REWEIGHT of the observed fields (every field's direction stated, strengths
fitted together) or a CORRECTION (one rule, a new field or a revised field). Each comes with the examples it should fix
and is checked for M - does the evaluator now do what the hypothesis says? - before G decides whether it helps."""
from __future__ import annotations

import random
from collections import Counter

from .directions import Table, association, contributions, fit_rule, joint_fit, quality, residual_report
from .evaluator import CONTENT_CHARS
from .llm import call_json, image, text
from .program import Program
from .records import _dumps, change_key, history, refused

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
A REWEIGHT direction (problem kind "reweight") is about the program as a whole: people's choices often follow many small
differences at once, each too small to change many decisions alone, so a program that counts only a few fields leaves
near-ties to chance. Its change is "reweight": for EVERY observation field, state whether and which way it should count
(expected_direction, or "remove" for a field that should not count), judged from the field-quality table, the
association beyond the program, the joint fit and the example errors; the strengths of all rules are fitted together.
"joint_fit" shows what the FIT data says when all fields count together (each field's best shape given the others,
and how much FIT value is lost without it) - a field's role in the whole can differ from its agreement alone. Cite examples
for the fields you add or reverse, giving the field of each cited example.
A CORRECT direction (problem kind "residual") is a residual analysis of what the evaluator still gets wrong. The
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
existing field; set "replaces"), "reweight" (only in a reweight direction), "none" (with close). A field must define a DISTINCTION THAT RATERS CARE ABOUT AND THAT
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
                            'required': ['kind', 'rule', 'field', 'reweight'],
                            'properties': {
                                'kind': {'type': 'string', 'enum': ['rule', 'field', 'revise', 'reweight', 'none']},
                                'reweight': {'type': 'array', 'items': {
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



class ProposeMixin:
    BLIND = ("Apply the field definition below to each of the two outputs of every numbered example, independently: "
             "give the level of each output. You are not told which output anyone preferred; judge only what the "
             "definition asks.")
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
        if d['class']['kind'] == 'reweight':  # does each field predict raters beyond the current program?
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
        fields = ({p['field'] for p in ch['reweight'] if p['expected_direction'] != 'remove'} if ch['kind'] == 'reweight'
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
                                                 self.cache, p.get('task_images'))
                            for lab, side in (('A', 'winner'), ('B', 'loser'))}}
                    except RuntimeError:
                        pass
            blocks.append(text(_dumps(item)))
            blocks += self.task_images(p)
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
            allowed = ('reweight',) if kind == 'reweight' else ('rule', 'field', 'revise')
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
            items += self.task_images(p)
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
                    look = {lab: self.ev.explain(self.group_of(name), name, p['task'], r['sheet'], p[side], self.cache,
                                                 p.get('task_images'))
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
        if ch['kind'] == 'reweight':
            return self.reweight_candidate(ch['reweight'], cited, d, t, W, record)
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

    def reweight_candidate(self, items, cited, d, t, W, record):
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
