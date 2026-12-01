import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evalopt.evaluator as evm  # noqa: E402
import evalopt.evolve as evo  # noqa: E402
from evalopt.data import sign_test, split, value  # noqa: E402
from evalopt.directions import Table, association, diagnose, fit_rule  # noqa: E402
from evalopt.evaluator import Evaluator  # noqa: E402
from evalopt.program import Program, shapes  # noqa: E402

SPEC = {'name': 't', 'sheet': {'purpose': 'p', 'fields': {
            'category': {'definition': 'content', 'values': ['people', 'nature']},
            'required_major': {'definition': 'elements', 'list': True}}},
        'groups': [{'name': 'base', 'fields': {
            'quality': {'definition': '0 low .. 2 high', 'values': ['0', '1', '2'], 'ordered': True},
            'defect': {'definition': 'severity', 'values': ['none', 'severe', 'not_applicable'], 'ordered': True,
                       'na': ['not_applicable'], 'direction': 'down'},
            'noise': {'definition': 'random', 'values': ['a', 'b']}}}],
        'program': {'rules': []}}
RESIDUAL = {'field': None, 'when': None, 'kind': 'residual', 'value': None, 'direction': None, 'n': 300,
            'gain_max': 50.0}


def world(n=600, seed=0):
    """People prefer higher 'quality' (80%); in 'nature' tasks the preference is stronger."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        cat = 'people' if i % 2 else 'nature'
        qw, ql = rng.choice([(2, 0), (2, 1), (1, 0)])
        out.append({'pair_id': f'p{i}', 'input_id': f'i{i // 2}', 'task': f'cat={cat} task {i // 2}',
                    'human_share': 0.8,
                    'winner': {'content': f'q={qw} id=w{i}'}, 'loser': {'content': f'q={ql} id=l{i}'}})
    return out


def fake(**kw):
    sysmsg = kw['system']
    if sysmsg.startswith(evm.SHEET_ROLE):
        task = kw['content'][0]['text']
        return {'category': 'people' if 'cat=people' in task else 'nature', 'required_major': ['x']}
    if sysmsg.startswith(evm.OBSERVE_ROLE) and 'evidence' in kw['schema']['properties']:  # an explanation
        return {'level': kw['schema']['properties']['level']['enum'][0], 'evidence': 'what the judge saw'}
    if sysmsg.startswith(evm.OBSERVE_ROLE):
        cand = next(b['text'] for b in kw['content'] if b['type'] == 'text' and b['text'].startswith('Candidate:'))
        out = {}
        props = kw['schema']['properties']
        if 'quality' in props:
            out['quality'] = cand.split('q=')[1][0]
        if 'defect' in props:
            out['defect'] = 'none'
        if 'noise' in props:
            out['noise'] = random.Random(cand).choice('ab')
        for k in props:
            out.setdefault(k, props[k]['enum'][0])
        return out
    if kw['name'] == 'step':
        return proposal('start', 'rule', rule={'field': 'quality'})
    raise AssertionError(kw['name'])


def proposal(step, kind, rule=None, field=None):
    r = {'field': '', 'when_field': '', 'when_values': [], 'decisive': False, 'expected_direction': 'higher_better',
         'expected_value': '', **(rule or {})}
    f = {'name': '', 'replaces': '', 'definition': '', 'values': [], 'ordered': True, 'direction': 'none',
         'view': 'full', **(field or {})}
    return {'step': step, 'hypothesis': 'h', 'implementation_check': 'i', 'effectiveness_check': 'e', 'reason': 'r',
            'lessons': [{'rule': 'people reward quality', 'example': 'p1', 'context': 'all', 'exceptions': '-',
                         'preserve': '-'}],
            'change': {'kind': kind, 'rule': r, 'field': f},
            'cited_examples': [{'example': i, 'A_level': '2', 'B_level': '0'} for i in range(5)]}


def observing(extra):
    """A fake model that also observes the named extra fields, from the candidate's hidden quality (q=...) or
    at random."""
    def call(**kw):
        props = kw['schema'].get('properties', {})
        if 'evidence' in props:
            return fake(**kw)
        if any(k in props for k in extra):
            cand = next(b['text'] for b in kw['content'] if b['type'] == 'text' and b['text'].startswith('Candidate:'))
            return {k: (cand.split('q=')[1][0] if extra[k] == 'quality' else random.Random(cand + k).choice('012'))
                    for k in props}
        return fake(**kw)
    return call


def test_shapes_respect_na_and_direction():
    spec = SPEC['groups'][0]['fields']['defect']
    for t in shapes(spec):
        assert t['not_applicable'] == 0.0 and t['severe'] <= t['none']


def test_evaluator_sheet_observation_and_program(monkeypatch, tmp_path):
    monkeypatch.setattr(evm, 'call_json', fake)
    ev = Evaluator(SPEC)
    pairs = world(40)
    d = ev.collect(pairs, tmp_path)
    assert len(d['sheets']) == 20 and len(d['obs']) == 80
    ev.program = Program([{'field': 'quality', 'when': None, 'utilities': {'0': -1, '1': 0, '2': 1}}])
    t = Table(pairs, d)
    assert all(m > 0 for m in t.margins(ev.program))
    ev.save(tmp_path / 'e.json')
    assert Evaluator.load(tmp_path / 'e.json').program.report() == ev.program.report()


def test_diagnose_fit_and_association(monkeypatch, tmp_path):
    monkeypatch.setattr(evm, 'call_json', fake)
    ev = Evaluator(SPEC)
    pairs = world(400)
    t = Table(pairs, ev.collect(pairs, tmp_path))
    classes = diagnose(t, Program(), ev.fields, ev.sheet_fields, min_n=20)
    assert classes[0]['field'] == 'quality' and classes[0]['direction'] == 'up' and classes[0]['oracle'] >= .8
    new, rule = fit_rule(t, Program(), 'quality', ev.fields['quality'])
    assert new.rules == [rule] and t.mean_value(new) > t.mean_value(Program())
    assert association(t, Program(), 'quality', ev.fields['quality'])['z'] > 3  # raters follow it; the program is empty
    assert abs(association(t, new, 'quality', ev.fields['quality'])['z']) < 2  # nothing left beyond the program
    assert sign_test(30, 10) < .01 < sign_test(12, 10)


def test_split_is_input_disjoint():
    parts = split(world(200), {'a': 50, 'b': 50, 'c': 50})
    ins = [{p['input_id'] for p in v} for v in parts.values()]
    assert not ins[0] & ins[1] and not ins[0] & ins[2] and not ins[1] & ins[2]
    assert value(1.0, .8) == .8 and abs(value(-1.0, .8) - .2) < 1e-12 and value(0.0, .8) == .5


def test_a_rule_direction_is_confirmed_validated_and_returned(monkeypatch, tmp_path):
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', fake)
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    state = json.loads((tmp_path / 'state.json').read_text())
    d = state['directions'][0]
    a = d['attempts'][0]
    assert d['class']['field'] == 'quality' and a['hypothesis'] == 'h'
    assert a['implementation']['passed'] and a['effectiveness']['verdict'] == 'passed' and a['decision'] == 'confirm'
    assert d['validation']['selected'] and state['validations'][0]['selected']
    assert state['lessons'][0]['rule'] == 'people reward quality'
    assert 'quality' in out.program.report() and (tmp_path / 'final.json').exists()


def test_a_new_glance_field_is_piloted_then_observed_and_kept(monkeypatch, tmp_path):
    spec = json.loads(json.dumps(SPEC))
    spec['groups'][0]['fields'].pop('quality')  # the evaluator cannot see quality: a new field must be proposed
    call = observing({'quality_level': 'quality'})

    def model(**kw):
        if kw.get('name') == 'step':
            return proposal('start', 'field', field={'name': 'Quality level', 'definition': '0 low .. 2 high',
                                                     'values': ['0', '1', '2'], 'view': 'glance'})
        return call(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [RESIDUAL])
    out = evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['examples']['match'] == 1.0 and a['examples']['observed'] == 5
    assert a['association']['z'] > 2 and a['decision'] == 'confirm'
    assert 'quality_level' in out.fields
    assert next(g for g in out.spec['groups'] if 'quality_level' in g['fields'])['view_px'] == evo.GLANCE_PX


def test_a_field_people_ignore_ends_the_direction_and_is_dropped(monkeypatch, tmp_path):
    call = observing({'coin': 'random'})

    def model(**kw):
        if kw.get('name') == 'step':
            return proposal('start', 'field', field={'name': 'coin', 'definition': 'random', 'values': ['0', '1', '2']})
        return call(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [RESIDUAL])
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    d = json.loads((tmp_path / 'state.json').read_text())['directions'][0]
    a = d['attempts'][0]
    assert a['decision'] == 'rollback' and d['status'] == 'closed' and 'coin' not in out.fields
    assert not a['implementation']['passed'] and a['examples']['match'] < .7  # the judge does not order the examples


def test_revise_retires_the_old_field_once_validated(monkeypatch, tmp_path):
    spec = json.loads(json.dumps(SPEC))
    spec['groups'][0]['fields'].pop('quality')
    spec['groups'][0]['fields']['noise']['ordered'] = True
    spec['groups'][0]['fields']['noise']['values'] = ['0', '1', '2']
    call = observing({'quality_level': 'quality'})

    def model(**kw):
        if kw.get('name') == 'step':
            return proposal('start', 'revise', field={'name': 'quality_level', 'replaces': 'noise',
                                                      'definition': '0 low .. 2 high', 'values': ['0', '1', '2']})
        out = call(**kw)
        if 'noise' in kw['schema'].get('properties', {}):
            out['noise'] = random.Random(json.dumps(kw['content'][-1])).choice('012')
        return out
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    out = evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    state = json.loads((tmp_path / 'state.json').read_text())
    a = state['directions'][0]['attempts'][0]
    assert a['retires'] == ['noise'] and a['decision'] == 'confirm' and state['validations'][0]['selected']
    assert 'noise' in out.spec['retired'] and 'noise' not in out.fields


def test_a_field_that_does_not_separate_the_cited_examples_fails_its_implementation_check(monkeypatch, tmp_path):
    def model(**kw):
        if kw.get('name') == 'step':
            return proposal('start', 'field', field={'name': 'vague', 'definition': 'good or not',
                                                     'values': ['0', '1', '2']})
        if 'evidence' in kw['schema'].get('properties', {}):
            return fake(**kw)
        if 'vague' in kw['schema'].get('properties', {}):
            return {'vague': '2'}  # the judge rates every candidate the same: the definition does not separate them
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [RESIDUAL])
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['examples']['match'] == 0.0 and not a['implementation']['passed'] and 'pilot' not in a
    assert a['examples']['cases'][0]['judge_evidence']['A'] == 'what the judge saw'
    assert 'vague' not in out.fields


def test_a_field_proposal_without_cited_examples_is_asked_again(monkeypatch, tmp_path):
    spec = json.loads(json.dumps(SPEC))
    spec['groups'][0]['fields'].pop('quality')
    call, asked = observing({'quality_level': 'quality'}), []

    def model(**kw):
        if kw.get('name') == 'step':
            asked.append(1)
            p = proposal('start', 'field', field={'name': 'quality_level', 'definition': '0 low .. 2 high',
                                                  'values': ['0', '1', '2']})
            if len(asked) == 1:
                p['cited_examples'] = []  # the first answer forgets the citations
            return p
        return call(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [RESIDUAL])
    evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert len(asked) == 2 and a['examples']['cited'] == 5 and a['implementation']['passed']


def test_a_rule_against_the_raters_is_implemented_and_found_against(monkeypatch, tmp_path):
    def model(**kw):  # the item is recorded and scored as stated, but people prefer the other side
        if kw.get('name') == 'step':
            return proposal('start', 'rule', rule={'field': 'quality', 'expected_direction': 'lower_better'})
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['examples']['match'] == 1.0  # the judge records the item as stated
    assert (a.get('effectiveness') or {}).get('verdict') in ('against', None) and 'quality' not in out.program.report()


def test_history_reads_attempts_and_refuses_exact_repeats():
    rule = {'field': 'f', 'when_field': '', 'when_values': [], 'decisive': False, 'expected_direction': 'higher_better',
            'expected_value': ''}
    overlap = {'step': 3, 'kind': 'start', 'hypothesis': 'h', 'change': {'kind': 'rule', 'rule': rule},
               'implementation': {'passed': True, 'moved_share': .4, 'direction_pairs_on_check': 1000},
               'effectiveness': {'verdict': 'against', 'better': 18, 'worse': 21, 'p': .7}}
    unseen = {'step': 4, 'kind': 'start', 'hypothesis': 'h', 'change': {'kind': 'field', 'field': {'name': 'g'}},
              'implementation': {'passed': False, 'reason': 'the judge records 33% of the 3 cited examples as stated'}}
    state = {'directions': [{'id': 'd1', 'class': {'field': None, 'when': None}, 'attempts': [overlap, unseen]}]}
    current = {'id': 'd2', 'attempts': []}
    h = evo.history(state, current)
    assert 'reinforces decisions' in h[0]['reading'] and 'not implemented' in h[1]['reading']
    assert evo.change_key({'kind': 'rule', 'rule': dict(rule)}) in evo.refused(state, current)
    assert evo.change_key({'kind': 'rule', 'rule': {**rule, 'when_field': 'category', 'when_values': ['x']}}) \
        not in evo.refused(state, current)


def test_removing_a_rule_for_some_tasks_cancels_it_there(monkeypatch, tmp_path):
    spec = json.loads(json.dumps(SPEC))
    spec['program'] = {'rules': [{'field': 'quality', 'when': None, 'utilities': {'0': -1.0, '1': 0.0, '2': 1.0}}]}

    def model(**kw):
        if kw.get('name') == 'step':
            p = proposal('start', 'rule', rule={'field': 'quality', 'when_field': 'category', 'when_values': ['people'],
                                                'expected_direction': 'remove'})
            p['cited_examples'] = []
            return p
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [RESIDUAL])
    evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['rule']['when'] == {'category': ['people']} and a['rule']['utilities']['2'] == -1.0
    assert a['implementation']['moved_share'] > 0


def test_effectiveness_verdicts_and_problems_can_be_taken_up_again(monkeypatch, tmp_path):
    class T:  # changed decisions: values move from .5 to 1 (better) or 0 (worse); 'in' marks the direction's class
        def __init__(self, moves):
            self.rows = [{'pid': str(i), 'sheet': {}, 'w': {'k': 'in' if inside else 'out'}, 'l': {'k': 'x'},
                          'share': 1.0, 'input': str(i)} for i, (_, inside) in enumerate(moves)]
            self.moves = [m for m, _ in moves]

        def margins(self, prog):
            return np.array(self.moves if prog == 'C' else [0.0] * len(self.moves))

        def values(self, m, tie=0.0):
            return np.array([1.0 if x > 0 else 0.0 if x < 0 else .5 for x in m])
    ev = evo.Evolver(Evaluator(SPEC), world(40), tmp_path, fit=10, check=10, confirm=10, steps=0, workers=2)
    ev.ev.spec['groups'][0]['fields']['k'] = {'definition': 'd', 'values': ['in', 'out', 'x']}
    cls = {'field': 'k', 'when': None, 'kind': 'is', 'value': 'in'}
    assert ev.effectiveness(T([(1, True)] * 30 + [(-1, True)] * 5), 'W', 'C', cls)['verdict'] == 'passed'
    assert ev.effectiveness(T([(1, True)] * 12 + [(-1, True)] * 8), 'W', 'C', cls)['verdict'] == 'inconclusive'
    assert ev.effectiveness(T([(1, True)] * 8 + [(-1, True)] * 12), 'W', 'C', cls)['verdict'] == 'against'
    harm = ev.effectiveness(T([(1, True)] * 60 + [(-1, False)] * 20), 'W', 'C', cls)
    assert harm['collateral_harm'] and harm['verdict'] == 'against'

    def model(**kw):
        if kw.get('name') == 'step':
            p = proposal('close', 'none')
            p['cited_examples'] = []
            return p
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [RESIDUAL])
    evo.Evolver(Evaluator(SPEC), world(800), tmp_path / 'r', fit=300, check=200, confirm=250, steps=3, workers=4).run()
    state = json.loads((tmp_path / 'r' / 'state.json').read_text())
    assert len(state['directions']) == 2 and state['stopped'].startswith('step 3')  # taken up twice (max_reopen)
