"""Evaluator evolution (EvalOpt) as a depth-first search over hypotheses about where the evaluator is wrong.

An evaluator asks a judge questions about ONE output (fields, answered from what is visible) and adds up what the
answers are worth (a program of rules). Evolution changes what is asked and what it is worth, and keeps a change only if
the decisions it makes agree with people more often on pairs no training decision used.

    evolve(B):                                   B = the best evaluator validated so far
      open a direction: a hypothesis of one kind (below), from B
      repeat - each step deepens the same direction:
        implement the hypothesis as a change C of the working evaluator W
        M  is it implemented? does the evaluator now do what the hypothesis says?
        G  does it help?      on CHECK, are the decisions C changes better significantly more often than worse?
        confirm (W = R = C) / stage (W = C, keep refining) / roll back (W = R)
      until the direction ends -> validate W against B on CONFIRM -> B'
      next direction: the same kind again if it was selected (go deeper from B'), otherwise the next kind that still
      has something to try; stop when none has.

Three kinds of hypothesis, of different grain:
  reweight  "the evaluator sees the right things but weighs them wrongly": the agent states, for every observed field,
            whether and which way it counts; the strengths of all rules are fitted together on FIT.
            M: each rule scores the stated levels as stated.  G: on CHECK.
  discover  "people reward properties the evaluator does not observe, each too weak to show on its own": one step is a
            screen - the agent explains many FIT disagreements one by one and writes questions about one output; each
            question is
              M: answerable and informative - asked first on a few outputs, a question one answer dominates is
                 rewritten;
              G: added alone to W, with the answer people favour and its strength chosen on FIT, it fixes more decisions
                 than it breaks on FIT and again on CHECK (its direction replicates) -> pooled. Whether the weak signals
                 are strong enough is judged together, when the direction weighs its pool.
            After `discover` steps the direction weighs everything pooled with ONE common strength (many weak signals add
            up; one parameter does not overfit) -> G on CHECK -> validation.
  correct   "one property is missing or wrong" (used instead of discover when `discover` is 0): the agent proposes one
            rule, a new field or a revised field for an error class the residual analysis points to.
            M: a blind second reader agrees with the judge on the cited examples, and the rule scores them as stated.
            G: on CHECK.
reweight and discover look again only if the evaluator changed since they last started (otherwise they would ask the
same question of the same evaluator); correct moves on to the next error class.

Validation: W against B on CONFIRM, which no training decision sees; the k-th selection on the same CONFIRM must clear a
stricter z (trying many candidates on one validation set would otherwise select luck). The agent sees every earlier
attempt and keeps LESSONS; an exact rule change found against is refused. The evaluator learns from labels only (which
output people chose), never from vote shares. Search returns B.
"""
from __future__ import annotations

import hashlib
import random
import warnings
from collections import Counter
import json
from pathlib import Path

from .data import split
from .directions import Table, diagnose, in_class, people_sign
from .discover import DiscoverMixin
from .evaluator import Evaluator
from .llm import DEFAULT_MODEL, image
from .program import Program
from .propose import ProposeMixin
from .records import _dumps, reading
from .verify import VerifyMixin
# names that earlier versions defined here
from .discover import EXPLAIN, LEVELS3, SCREEN, _flipped, _q_order, _q_util
from .propose import GLANCE_PX, PROPOSE, item_sign, rule_direction, stated_direction
from .records import change_key, history, refused

__all__ = ['Evolver', 'kind_of', 'KINDS',
           # defined here by earlier versions
           'EXPLAIN', 'LEVELS3', 'SCREEN', '_flipped', '_q_order', '_q_util', 'GLANCE_PX', 'PROPOSE', 'item_sign',
           'rule_direction', 'stated_direction', 'change_key', 'history', 'refused', 'reading']

KINDS = ('reweight', 'discover', 'correct')


def kind_of(d):
    """The kind of hypothesis a direction tests."""
    k = d['class']['kind']
    return k if k in ('reweight', 'discover') else 'correct'


def _upgrade(state):
    """A run directory of an earlier version, read in the current kinds: profile -> reweight; its screen and
    aggregate directions -> closed discover directions (an unfinished one is closed: the search goes on from B)."""
    for d in state['directions']:
        k = d['class']['kind']
        if k == 'profile':
            d['class']['kind'] = 'reweight'
            for a in d['attempts']:
                ch = a.get('change') or {}
                if ch.get('kind') == 'profile':
                    ch['kind'] = 'reweight'
                if 'profile' in ch:
                    ch['reweight'] = ch.pop('profile')
        elif k in ('screen', 'aggregate'):
            d['class']['kind'] = 'discover'
            for a in d['attempts']:
                if (a.get('change') or {}).get('kind') == 'aggregate':
                    a['change']['kind'] = a['kind'] = 'weigh'
            if d['status'] == 'open':
                d['status'], d['end'] = 'closed', 'closed when resumed by a newer version'
    return state


def _fingerprint(prog):
    return hashlib.sha256(_dumps(prog.to_json()).encode()).hexdigest()[:16]


class Evolver(ProposeMixin, DiscoverMixin, VerifyMixin):
    def __init__(self, evaluator: Evaluator, pairs, out, *, fit=1500, check=1000, confirm=1500, tie=0.0, workers=64,
                 model=None, effort=None, steps=12, max_steps=4, max_repairs=3, stage_limit=2, max_reopen=2, alpha=.05,
                 confirm_z=1.64, min_moved=.05, min_examples=5, min_match=.7, examples=12,
                 domain='text-to-image', exclude=(), split_seed='split', reweight=True, spend=True, prior_validations=0,
                 discover=0, screen_size=24, screen_explain=300, pilot=100, pool_init=(), screened_init=(), **earlier):
        if earlier:  # keyword names of earlier versions
            reweight = earlier.pop('profile', reweight)
            discover = earlier.pop('screen', discover)
            gone = {'min_gain', 'pool_min', 'pool_tries', 'screen_p', 'explain_from', 'explain_sets', 'explain_aware'}
            unknown = set(earlier) - gone
            if unknown:
                raise TypeError(f'unexpected keyword arguments: {sorted(unknown)}')
            if earlier:
                warnings.warn(f'no longer used: {sorted(earlier)}', DeprecationWarning, stacklevel=2)
        self.ev, self.out = evaluator, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        # the evaluator learns from the label only (which output was chosen), never from vote details
        pairs = [{**p, 'human_share': None} for p in pairs]
        self.parts = split(pairs, {'fit': fit, 'check': check, 'confirm': confirm}, seed=split_seed, exclude=exclude)
        self.pairs = {p['pair_id']: p for v in self.parts.values() for p in v}
        self.cfg = dict(tie=tie, workers=workers, model=model or DEFAULT_MODEL, effort=effort, steps=steps,
                        max_steps=max_steps, max_repairs=max_repairs, stage_limit=stage_limit, max_reopen=max_reopen,
                        alpha=alpha, confirm_z=confirm_z, min_moved=min_moved,
                        min_examples=min_examples, min_match=min_match, examples=examples, domain=domain,
                        reweight=reweight, spend=spend, prior_validations=prior_validations,
                        discover=discover, screen_size=screen_size, screen_explain=screen_explain, pilot=pilot)
        self.pool_init = list(pool_init)  # pooled distinctions carried over from an earlier run
        self.screened_init = list(screened_init)  # every distinction screened before, with how it did
        self.cache = self.out / 'cache'
        self.data = None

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

    def task_images(self, p, side=512):
        """Image blocks of a task that comes with images (shown to the agent next to the task text)."""
        return [image(path, side) for path in (p.get('task_images') or ())[:2]]

    def group_of(self, field):
        return next(g for g in self.ev.spec['groups'] if field in g['fields'])

    def run(self):
        path = self.out / 'state.json'
        state = json.loads(path.read_text()) if path.exists() else {
            'step': 0, 'directions': [], 'lessons': [], 'versions': None, 'validations': [],
            'pool': [{**x, 'tries': 0} for x in self.pool_init], 'screened': list(self.screened_init)}
        _upgrade(state)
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
                    state['stopped'] = f'step {s}: no kind of direction has anything left to try'
                    break
            if kind_of(d) == 'discover':
                W, R, B = self.discover_step(state, d, t, W, R, B, s)
            else:
                W, R, B = self.propose_step(state, d, t, W, R, B, s)
            done(s, d)
        d = next((x for x in state['directions'] if x['status'] == 'open'), None)
        if d is not None:
            W, R, B = self.end(state, d, 'step budget reached', W, R, B, state['step'])
        save()
        self.ev.program = B
        self.drop_unused(B)
        self.ev.save(self.out / 'final.json')
        return self.ev

    def propose_step(self, state, d, t, W, R, B, s):
        """One step of a reweight or correct direction: the agent's change, M, G, and the decision."""
        prop, shown = self.propose(state, d, t['fit'], W)
        state['lessons'] = prop['lessons']
        record = {'step': s, 'kind': prop['step'], 'hypothesis': prop['hypothesis'], 'change': prop['change'],
                  'cited_examples': prop['cited_examples'], 'shown': shown, 'diagnosis': prop.get('diagnosis') or []}
        if prop['step'] == 'close':
            d['attempts'].append({**record, 'reason': prop['reason']})
            return self.end(state, d, 'closed by the agent: ' + prop['reason'], W, R, B, s)
        C = self.candidate(prop, d, t, W, record)  # M: record['implementation']
        if record['implementation']['passed']:
            record['effectiveness'] = self.effectiveness(t['check'], W, C, d['class'])  # G
        verdict = (record.get('effectiveness') or {}).get('verdict')
        if verdict == 'passed':
            record['decision'] = 'confirm'
            W, R = C.copy(), C.copy()
            d['stages'], d['inconclusive'] = 0, None
        elif C is not None and verdict != 'against' and d.get('stages', 0) < self.cfg['stage_limit']:
            record['decision'] = 'stage'  # not yet implemented, or inconclusive: keep working from it
            W = C.copy()
            d['stages'] = d.get('stages', 0) + 1
            if verdict == 'inconclusive':  # the latest implemented, inconclusive candidate is kept for validation,
                d['inconclusive'] = C.to_json()  # also while unimplemented refinements are tried
        elif d.get('inconclusive'):  # back to the inconclusive candidate it was refined from: validation decides on it
            record['decision'] = 'rollback to the staged candidate'
            W = Program.from_json(d['inconclusive'])
        else:
            record['decision'] = 'rollback'
            W = R.copy()
        d['attempts'].append(record)
        self.drop_unused(W, R, B)
        if verdict == 'against':
            return self.end(state, d, 'implemented; effectiveness against: ' + reading(record), W, R, B, s)
        if sum(not a.get('implementation', {}).get('passed') for a in d['attempts']) >= self.cfg['max_repairs']:
            return self.end(state, d, f'{self.cfg["max_repairs"]} attempts without an implementation pass', W, R, B, s)
        if len(d['attempts']) >= self.cfg['max_steps']:
            return self.end(state, d, f'{self.cfg["max_steps"]} attempts', W, R, B, s)
        return W, R, B

    def discover_step(self, state, d, t, W, R, B, s):
        """One step of a discover direction: a screen while steps remain, then the weighing of the pool (G, validation)."""
        screens = sum(a.get('kind') == 'screen' for a in d['attempts'])
        if screens < self.cfg['discover']:
            d['attempts'].append(self.screen(state, d, t, W, s))
            self.drop_unused(W, R, B)
            if screens + 1 == self.cfg['discover'] and not state['pool']:
                return self.end(state, d, 'nothing pooled', W, R, B, s)
            return W, R, B
        record, C = self.weigh(state, d, t, W, s)
        record['effectiveness'] = self.effectiveness(t['check'], W, C, d['class'])  # G of the whole pool
        verdict = record['effectiveness']['verdict']
        record['decision'] = 'confirm' if verdict == 'passed' else 'stage' if verdict == 'inconclusive' else 'rollback'
        if verdict != 'against':
            W = C.copy()  # validation decides
        d['attempts'].append(record)
        return self.end(state, d, 'weighed: ' + reading(record), W, R, B, s)

    def open_direction(self, state, t, B, s):
        """Depth-first: the kind of the last direction first (deeper from the new best evaluator if it was selected),
        then the other kinds in order. reweight and discover are tried again only if the evaluator changed since they
        last started; correct takes the next error class (one already taken up can be taken up again with another
        correction, up to max_reopen times, after the untried ones)."""
        kinds = (['reweight'] if self.cfg['reweight'] else []) + ['discover' if self.cfg['discover'] else 'correct']
        closed = [x for x in state['directions'] if x['status'] == 'closed']
        last = kind_of(closed[-1]) if closed else None
        now = _fingerprint(B)
        for k in ([last] if last in kinds else []) + [k for k in kinds if k != last]:
            if k == 'correct':
                d = self.correct_direction(state, t, B, s)
                if d is not None:
                    return d
                continue
            started = [x for x in state['directions'] if kind_of(x) == k]
            if started and started[-1].get('program_at_open') == now:
                continue  # nothing changed since this kind last looked
            cls = {'field': None, 'when': None, 'kind': k, 'value': None, 'direction': None, 'n': len(t['fit'])}
            if k == 'reweight':
                m = t['fit'].margins(B)  # how the program as a whole uses the observed fields
                cls.update(wrong_or_tied=int(sum(x * people_sign(r) <= self.cfg['tie'] for x, r in zip(m, t['fit'].rows))),
                           fields_used=sorted({r['field'] for r in B.rules}),
                           fields_unused=sorted(set(self.ev.fields) - {r['field'] for r in B.rules}))
            d = {'id': f'd{len(state["directions"]) + 1}', 'class': cls, 'status': 'open', 'attempts': [], 'opened': s,
                 'program_at_open': now}
            state['directions'].append(d)
            return d
        return None

    def correct_direction(self, state, t, B, s):
        times = Counter(_dumps([x['class']['field'], x['class']['when'], x['class']['kind']])
                        for x in state['directions'])
        cands = [c for c in diagnose(t['fit'], B, self.ev.fields, self.ev.sheet_fields, self.cfg['tie'])
                 if times[_dumps([c['field'], c['when'], c['kind']])] < self.cfg['max_reopen']]
        cands.sort(key=lambda c: times[_dumps([c['field'], c['when'], c['kind']])])  # stable: untried first
        cls = cands[0] if cands else None
        if cls is None:
            return None
        d = {'id': f'd{len(state["directions"]) + 1}', 'class': cls, 'status': 'open', 'attempts': [], 'opened': s,
             'program_at_open': _fingerprint(B)}
        state['directions'].append(d)
        return d

    def end(self, state, d, why, W, R, B, s):
        """End a direction: validation compares W with B on CONFIRM and updates B. Returns (W, R, B). A refinement whose
        implementation never passed is not validated: the direction's inconclusive candidate is, if there is one."""
        d['status'], d['end'] = 'closed', why
        last = next((a for a in reversed(d['attempts']) if a.get('decision')), None)
        if last and last['decision'] == 'stage' and not (last.get('implementation') or {}).get('passed'):
            W = Program.from_json(d['inconclusive']) if d.get('inconclusive') else R.copy()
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
            state['pool'] = [x for x in state['pool'] if x['field'] not in used and x['tries'] < 2]
        self.drop_unused(B)  # the next direction starts from B; a rejected change survives only as a record
        return B.copy(), B.copy(), B

    def drop_unused(self, *progs):
        """Remove added observation groups that no kept version uses."""
        used = {r['field'] for p in progs for r in p.rules}
        self.ev.spec['groups'] = [g for g in self.ev.spec['groups']
                                  if not g['name'].startswith('g_') or set(g['fields']) & used]
