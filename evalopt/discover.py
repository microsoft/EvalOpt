"""DISCOVER directions: hypotheses that people reward properties the evaluator does not observe, each too weak to show
as a single correction. One step of the direction is a screen - questions about one output, written from many explained
disagreements, each checked for M (the judge's answers separate outputs) and G (decisions it fixes beyond the current
evaluator); the direction ends by weighing everything it pooled with one common strength."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from .directions import residual_report
from .evaluator import CONTENT_CHARS
from .llm import AuthError, call_json, image, text
from .data import sign_test
from .records import _dumps

_S = {'type': 'string'}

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

PILOT = """The judge has answered your questions on a few outputs (answers_pct per question). A question where one
answer takes 80% or more cannot separate outputs. Rewrite each saturated question so that outputs would spread over its
answers - define each level by concrete, visible markers, or ask about a finer distinction within the same idea - and
keep every other question exactly as it was. Return all the questions, in the same order."""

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


def _q_field(q):
    """The observation field of a screened question."""
    if q.get('scale') == 'three_level':  # a graded quality: low / medium / high, high favoured
        return {'definition': q['question'] + " Answer low, medium or high; not_applicable only when the question's "
                                              "condition does not hold for this task.",
                'values': LEVELS3 + ['not_applicable'], 'na': ['not_applicable'], 'favored': 'high', 'scale': 'three_level'}
    return {'definition': q['question'] + " Answer not_applicable only when the question's condition does not hold "
                                          "for this task.",
            'values': ['no', 'yes', 'not_applicable'], 'na': ['not_applicable'], 'favored': q['favored']}



class DiscoverMixin:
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
        # each step of the direction samples its own examples and explanations
        step = {**d, 'id': f"{d['id']}.{sum(a.get('kind') == 'screen' for a in d.get('attempts', [])) + 1}"}
        wrong = self.stratified_errors(fit, W, d['class'], step['id'])[:8]
        blocks = [text(_dumps({'current_fields': {k: v['definition'][:300] for k, v in self.ev.fields.items()},
                               'residual_report': {k: v for k, v in rep.items() if k != 'fields'},
                               'found_fixing_decisions': known, 'screened_not_kept': earlier})),
                  text('Example errors (A = the output people chose):')]
        for i, r in enumerate(wrong):
            p = self.pairs[r['pid']]
            blocks.append(text(_dumps({'example': i, 'task': p['task'][:600], 'sheet': r['sheet']})))
            blocks += self.task_images(p)
            for lab, side in (('A', 'winner'), ('B', 'loser')):
                blocks.append(text(f'Output {lab}:' + (f"\n{p[side]['content'][:CONTENT_CHARS]}" if p[side].get('content') else '')))
                blocks += [image(path, 512) for path in p[side].get('images', [])[:2]]
        if self.cfg['screen_explain']:  # hypotheses from MANY pairs, each explained on its own, merged by the screener
            many = self.explain_rows(fit, W, step)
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
        pilot = None
        if self.cfg['pilot']:  # ask the questions on a few outputs first; saturated ones are rewritten once
            qs, pilot = self.pilot(qs, blocks, schema, step)
        tag = hashlib.sha256(_dumps(qs).encode()).hexdigest()[:6]  # unique across runs (a resumed pool mixes runs)

        group = {'name': f'g_screen_{tag}', 'fields': {f's{tag}_{i}': _q_field(q) for i, q in enumerate(qs)}}
        self.ev.spec['groups'].append(group)
        self.collect(self.parts['fit'] + self.parts['check'], groups=[group['name']])
        t.update(self.tables())
        screened, pooled = [], []
        for (name, spec), q in zip(group['fields'].items(), qs):
            fx = self.fixes(t, W, name, spec)
            # G per question: its direction must replicate (net fixes on FIT and on CHECK); whether the weak signals are
            # strong enough is judged together, when the direction weighs its pool (G on CHECK, then validation)
            ok = fx['net_fit'] > 0 and fx['net_check'] > 0
            # how the judge answered it, one output at a time: a question most outputs get the same answer to cannot
            # separate them - the screener sees this to rewrite such questions
            ans = Counter(r[side].get(name) for r in t['fit'].rows for side in ('w', 'l'))
            tot = sum(ans.values()) or 1
            screened.append({'field': name, 'question': q['question'], 'favored': q['favored'], 'scale': q['scale'],
                             'answers_pct': {a: round(100 * v / tot) for a, v in ans.most_common() if a is not None},
                             'pooled': ok, **fx})
            state.setdefault('screened', []).append(screened[-1])
            if ok and name not in {x['field'] for x in state['pool']} and all(r['field'] != name for r in W.rules):
                extra = {'favored': _flipped(spec)['favored']} if fx['direction'] == -1 else {}
                state['pool'].append({'field': name, 'group': json.loads(_dumps(group)),  # exactly as observed (cached)
                                      **extra, 'from': d['id'], 'tries': 0})
                pooled.append(name)
        return {'step': s, 'kind': 'screen', 'hypothesis': f'{k} candidate distinctions screened by decisions fixed',
                'change': {'kind': 'screen', 'questions': qs}, 'shown': [r['pid'] for r in wrong],
                'screened': screened, 'pooled': pooled, 'pattern': out.get('what_fixing_ones_share'), 'pilot': pilot}

    def pilot(self, qs, blocks, schema, d):
        """Ask the screened questions on `pilot` FIT outputs; the screener rewrites those one answer dominates (>= 80%).
        Returns (questions, record)."""
        tag = hashlib.sha256(_dumps(qs).encode()).hexdigest()[:6]
        group = {'name': f'g_pilot_{tag}', 'fields': {f'p{tag}_{i}': _q_field(q) for i, q in enumerate(qs)}}
        pairs = random.Random(d['id'] + '_pilot').sample(self.parts['fit'], min(len(self.parts['fit']),
                                                                                 max(1, self.cfg['pilot'] // 2)))
        self.ev.spec['groups'].append(group)
        try:
            obs = self.ev.collect(pairs, self.cache, self.cfg['workers'], groups=[group['name']])['obs']
        finally:
            self.ev.spec['groups'] = [g for g in self.ev.spec['groups'] if g['name'] != group['name']]
        res = []
        for i, (name, q) in enumerate(zip(group['fields'], qs)):
            ans = Counter(o.get(name) for o in obs.values() if o.get(name) is not None)
            tot = sum(ans.values()) or 1
            pct = {a: round(100 * v / tot) for a, v in ans.most_common()}
            res.append({'index': i, 'question': q['question'][:300], 'answers_pct': pct,
                        'saturated': bool(ans) and max(ans.values()) / tot >= .8})
        record = {'outputs': len(obs), 'saturated': [x['index'] for x in res if x['saturated']]}
        if not record['saturated']:
            return qs, record
        out = call_json(model=self.cfg['model'], name='screen_pilot', reasoning_effort=self.cfg['effort'], schema=schema,
                        system=SCREEN.replace('{domain}', self.cfg['domain']).replace('{k}', str(len(qs))) + '\n\n' + PILOT,
                        content=blocks + [text(_dumps({'your_questions': qs, 'pilot': res}))], cache_dir=self.cache / 'propose')
        new = out['questions']
        if len(new) != len(qs):
            return qs, {**record, 'rewritten': False}
        return new, {**record, 'rewritten': True}

    def explain_rows(self, fit, W, d):
        """The FIT pairs to explain: the program's errors and ties, stratified by kind."""
        return self.stratified_errors(fit, W, d['class'], d['id'] + '_explain')[:self.cfg['screen_explain']]

    def explain_errors(self, rows, prog=None):
        """One short explanation per pair (what about the chosen output A people preferred), in parallel."""
        from concurrent.futures import ThreadPoolExecutor
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['property', 'kind'],
                  'properties': {'property': _S, 'kind': _S}}

        failed = []

        def ask(name, system, schema, blocks, empty):
            try:
                return call_json(model=self.cfg['model'], name=name, reasoning_effort=self.cfg['effort'], schema=schema,
                                 system=system.replace('{domain}', self.cfg['domain']), content=blocks,
                                 cache_dir=self.cache / 'explain')
            except AuthError:
                raise
            except Exception as e:  # one failed explanation does not stop the screen; most failing does (below)
                failed.append(str(e)[:300])
                return empty

        def checked(out, n):
            if len(failed) > n / 2:
                raise RuntimeError(f'{len(failed)} of {n} explanation calls failed, e.g.: {failed[0]}')
            return out

        def one(r):
            p = self.pairs[r['pid']]
            blocks = [text('Request:\n' + p['task'][:1500]), *self.task_images(p, 768)]
            for lab, side in (('A (chosen)', 'winner'), ('B', 'loser')):
                blocks.append(text(f'Output {lab}:' + (f"\n{p[side]['content'][:4000]}" if p[side].get('content') else '')))
                blocks += [image(path, 768) for path in p[side].get('images', [])[:2]]
            return ask('explain', EXPLAIN, schema, blocks, {})
        with ThreadPoolExecutor(min(self.cfg['workers'], 64)) as ex:
            return checked(list(ex.map(one, rows)), len(rows))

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

    def weigh(self, state, d, t, W, s):
        """The pooled distinctions added with EQUAL strength (each a linear rule over its answers, its favoured side as
        learned on FIT, one common strength u fitted on FIT): many weak signals add up, and one parameter for all of
        them does not overfit the way a strength per field does."""
        self.add_pool(state)
        t.update(self.tables())
        for x in state['pool']:
            x['tries'] += 1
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
        return ({'step': s, 'kind': 'weigh', 'hypothesis': f'{len(pool)} pooled distinctions, equal strength',
                 'change': {'kind': 'weigh', 'fields': [x['field'] for x in pool], 'strength': best},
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
