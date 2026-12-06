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
    if kw['name'] == 'blind':  # a second reader: levels from each output's hidden quality (q=...) when they fit
        vals = kw['schema']['properties']['levels']['items']['properties']['X']['enum']
        out, ex = [], None
        for b in kw['content']:
            if b['type'] != 'text':
                continue
            if b['text'].startswith('{'):
                ex = {'example': json.loads(b['text'])['example']}
                out.append(ex)
            elif b['text'].startswith('Output ') and ex is not None:
                q = b['text'].split('q=')[1][0] if 'q=' in b['text'] else None
                ex[b['text'][7]] = q if q in vals else vals[0]
        return {'levels': out}
    raise AssertionError(kw['name'])


def proposal(step, kind, rule=None, field=None):
    r = {'field': '', 'when_field': '', 'when_values': [], 'decisive': False, 'expected_direction': 'higher_better',
         'expected_value': '', **(rule or {})}
    f = {'name': '', 'replaces': '', 'definition': '', 'values': [], 'ordered': True, 'direction': 'none',
         'view': 'full', **(field or {})}
    f.setdefault('criteria', [f'the observable condition for level {v} of this field' for v in f['values']])
    return {'step': step, 'hypothesis': 'h', 'implementation_check': 'i', 'effectiveness_check': 'e', 'reason': 'r',
            'lessons': [{'rule': 'people reward quality', 'example': 'p1', 'context': 'all', 'exceptions': '-',
                         'preserve': '-'}],
            'change': {'kind': kind, 'rule': r, 'field': f, 'profile': []},
            'cited_examples': [{'example': i, 'field': '', 'A_level': '2', 'B_level': '0'} for i in range(5)]}


def observing(extra):
    """A fake model that also observes the named extra fields from the candidate's hidden quality (q=...) or randomly."""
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
    left = split(world(200), {'a': 50}, exclude={'p0', 'p1'})['a']
    assert left and not {'p0', 'p1'} & {p['pair_id'] for p in left}


def test_the_evolver_learns_from_labels_only_and_uses_the_configured_model(tmp_path):
    import evalopt.llm as llm
    e = evo.Evolver(Evaluator(SPEC), world(40), tmp_path, fit=10, check=10, confirm=10, workers=2)
    assert e.cfg['model'] == llm.DEFAULT_MODEL and e.cfg['effort'] is None
    assert all(p['human_share'] is None for p in e.pairs.values())  # vote shares are never seen


def test_a_rule_direction_is_confirmed_validated_and_returned(monkeypatch, tmp_path):
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', fake)
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False, min_gain=10.0).run()
    state = json.loads((tmp_path / 'state.json').read_text())
    d = state['directions'][0]
    a = d['attempts'][0]
    assert d['class']['field'] == 'quality' and a['hypothesis'] == 'h'
    assert a['implementation']['passed'] and a['effectiveness']['verdict'] == 'passed' and a['decision'] == 'confirm'
    assert d['validation']['selected'] and state['validations'][0]['selected']
    assert state['lessons'][0]['rule'] == 'people reward quality'
    assert 'quality' in out.program.report() and (tmp_path / 'final.json').exists()


def test_a_new_glance_field_is_checked_then_observed_and_kept(monkeypatch, tmp_path):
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
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual',
                                                             'value': None, 'direction': None, 'n': 300,
                                                             'gain_max': 50.0}])
    out = evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['examples']['match'] == 1.0 and a['examples']['observed'] == 5
    assert a['association']['z'] > 2 and a['decision'] == 'confirm'
    assert 'quality_level' in out.fields
    assert next(g for g in out.spec['groups'] if 'quality_level' in g['fields'])['view_px'] == evo.GLANCE_PX


def test_a_field_people_ignore_ends_the_direction_and_is_dropped(monkeypatch, tmp_path):
    call = observing({'coin_flip': 'random'})

    def model(**kw):
        if kw.get('name') == 'step':
            return proposal('start', 'field', field={'name': 'coin_flip', 'definition': 'random', 'values': ['0', '1', '2']})
        return call(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual',
                                                             'value': None, 'direction': None, 'n': 300,
                                                             'gain_max': 50.0}])
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
    d = json.loads((tmp_path / 'state.json').read_text())['directions'][0]
    a = d['attempts'][0]
    assert a['decision'] == 'rollback' and d['status'] == 'closed' and 'coin_flip' not in out.fields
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
    out = evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
    state = json.loads((tmp_path / 'state.json').read_text())
    a = state['directions'][0]['attempts'][0]
    assert a['retires'] == ['noise'] and a['decision'] == 'confirm' and state['validations'][0]['selected']
    assert 'noise' in out.spec['retired'] and 'noise' not in out.fields


def test_revise_of_a_field_that_is_not_installed_is_a_new_field(monkeypatch, tmp_path):
    spec = json.loads(json.dumps(SPEC))
    spec['groups'][0]['fields'].pop('quality')
    call = observing({'quality_level': 'quality'})

    def model(**kw):
        if kw.get('name') == 'step':
            return proposal('start', 'revise', field={'name': 'quality_level', 'replaces': 'rolled_back_candidate',
                                                      'definition': '0 low .. 2 high', 'values': ['0', '1', '2']})
        return call(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual',
                                                             'value': None, 'direction': None, 'n': 300,
                                                             'gain_max': 50.0}])
    out = evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['implementation'].get('passed', True) and a['decision'] == 'confirm' and 'quality_level' in out.fields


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
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual', 'value': None,
                                                             'direction': None, 'n': 300, 'gain_max': 50.0}])
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['examples']['match'] == 0.0 and not a['implementation']['passed']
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
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual', 'value': None,
                                                             'direction': None, 'n': 300, 'gain_max': 50.0}])
    evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert len(asked) == 2 and a['examples']['cited'] == 5 and a['implementation']['passed']


def test_a_rule_against_the_raters_is_implemented_and_found_against(monkeypatch, tmp_path):
    def model(**kw):  # the item is recorded and scored as stated, but people prefer the other side
        if kw.get('name') == 'step':
            return proposal('start', 'rule', rule={'field': 'quality', 'expected_direction': 'lower_better'})
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    out = evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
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
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual', 'value': None,
                                                             'direction': None, 'n': 300, 'gain_max': 50.0}])
    evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4, profile=False).run()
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
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual', 'value': None,
                                                             'direction': None, 'n': 300, 'gain_max': 50.0}])
    evo.Evolver(Evaluator(SPEC), world(800), tmp_path / 'r', fit=300, check=200, confirm=250, steps=3, workers=4, profile=False).run()
    state = json.loads((tmp_path / 'r' / 'state.json').read_text())
    assert len(state['directions']) == 2 and state['stopped'].startswith('step 3')  # taken up twice (max_reopen)


def test_a_profile_revision_fits_all_stated_fields_together(monkeypatch, tmp_path):
    """The first direction is the profile: the agent states a direction per field; strengths are fitted jointly; a
    stated field without a rule of that direction fails the implementation check."""
    def call(**kw):
        if kw.get('name') == 'step':
            p = proposal('start', 'profile')
            p['change']['profile'] = [{'field': 'quality', 'expected_direction': 'higher_better', 'expected_value': ''},
                                      {'field': 'noise', 'expected_direction': 'remove', 'expected_value': ''}]
            p['cited_examples'] = [{'example': i, 'field': 'quality', 'A_level': '2', 'B_level': '0'} for i in range(5)]
            return p
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', call)
    evo.Evolver(Evaluator(SPEC), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4).run()
    state = json.loads((tmp_path / 'state.json').read_text())
    d = state['directions'][0]
    a = d['attempts'][0]
    assert d['class']['kind'] == 'profile' and 'quality' in d['class']['fields_unused']
    assert a['implementation']['passed'] and a['effectiveness']['verdict'] == 'passed'
    assert [r['field'] for r in a['rules']] == ['quality', 'noise'] and a['rules'][1].get('removed')
    assert a['rules'][0]['utilities']['2'] > a['rules'][0]['utilities']['0']
    assert any(r['field'] == 'quality' for r in state['versions']['B']['rules'])  # validated at the step budget


def test_a_stated_rule_must_score_the_cited_levels(monkeypatch, tmp_path):
    """'higher is better' cited on 2 vs 1 is not implemented by a rule that only penalizes level 0."""
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', fake)
    pairs = world(200)
    e = evo.Evolver(Evaluator(SPEC), pairs, tmp_path, fit=60, check=40, confirm=40, workers=4)
    e.collect(pairs)
    pid = next(p['pair_id'] for p in pairs if 'q=2' in p['winner']['content'] and 'q=1' in p['loser']['content'])
    spec, want = e.ev.fields['quality'], {'direction': 'higher_better', 'value': ''}
    keep = e._states(spec, want, [{'pid': pid, 'observed': ('2', '1'), 'agrees': True}])
    worst_only = {'field': 'quality', 'when': None, 'utilities': {'0': -2.0, '1': 0.0, '2': 0.0}}
    linear = {'field': 'quality', 'when': None, 'utilities': {'0': -1.0, '1': 0.0, '2': 1.0}}
    assert not keep(worst_only) and keep(linear) and not keep(None)


def test_middle_best_direction_and_joint_fit(monkeypatch, tmp_path):
    spec = {'values': ['0', '1', '2', '3', '4'], 'ordered': True}
    peak = {'field': 'x', 'when': None, 'utilities': {'0': -1.0, '1': 0.0, '2': 1.0, '3': 0.0, '4': -1.0}}
    assert evo.rule_direction(peak, spec) == {'direction': 'middle_best', 'value': '2'}
    up = {'field': 'x', 'when': None, 'utilities': {'0': -1.0, '1': -0.5, '2': 0.0, '3': 0.5, '4': 1.0}}
    assert evo.rule_direction(up, spec)['direction'] == 'higher_better'
    want = {'direction': 'middle_best', 'value': '2'}
    assert evo.item_sign(spec, want, '2', '4') == 1 and evo.item_sign(spec, want, '4', '3') == -1
    monkeypatch.setattr(evm, 'call_json', fake)
    ev = Evaluator(SPEC)
    pairs = world(300)
    t = Table(pairs, ev.collect(pairs, tmp_path))
    from evalopt.directions import joint_fit
    p, lost = joint_fit(t, Program(), ev.fields)
    assert any(r['field'] == 'quality' for r in p.rules) and lost['quality'] > 0


def test_the_judge_sees_both_images_and_source_of_a_candidate():
    from evalopt.evaluator import _candidate_blocks
    import evalopt.evaluator as ev_mod
    blocks = ev_mod._candidate_blocks({'images': [], 'content': 'print(1)'})
    assert any('print(1)' in str(b) for b in blocks)
    orig = ev_mod.image
    ev_mod.image = lambda path, side=None: {'type': 'image', 'path': path}
    try:
        blocks = _candidate_blocks({'images': ['a.png'], 'content': 'x' * 20000})
    finally:
        ev_mod.image = orig
    src = [b for b in blocks if 'Candidate source' in str(b)]
    assert len(src) == 1 and src[0]['text'].split('\n', 1)[1] == 'x' * ev_mod.CONTENT_CHARS


def test_residual_report_and_stratified_errors(monkeypatch, tmp_path):
    from evalopt.directions import residual_report, contributions
    monkeypatch.setattr(evm, 'call_json', fake)
    ev = Evaluator(SPEC)
    pairs = world(200)
    t = Table(pairs, ev.collect(pairs, tmp_path))
    prog = Program([{'field': 'quality', 'when': None, 'utilities': {'0': 1, '1': 0, '2': -1}}])  # reversed: all wrong
    rep = residual_report(t, prog, ev.fields, ev.sheet_fields)
    assert rep['pairs'] == 200 and rep['wrong'] == 200 and rep['fields']['quality']['sides_with_people_pct'] == 0.0
    assert rep['fields']['noise']['used'] is False and 'category' in rep['accuracy_by_request_fact']
    assert contributions(prog, t.rows[0])['quality'] < 0
    evo_ = evo.Evolver(ev, pairs, tmp_path / 'e', fit=100, check=50, confirm=50, workers=2)
    out = evo_.stratified_errors(t, prog, {'field': None, 'when': None, 'kind': 'residual'}, 'd1')
    assert len(out) == 200 and len({r['pid'] for r in out}) == 200


def test_residual_direction_shows_report_contributions_and_judge_evidence(monkeypatch, tmp_path):
    seen = {}

    def model(**kw):
        if kw.get('name') == 'step':
            seen['ctx'] = kw['content'][0]['text']; seen['ex'] = kw['content'][2]['text']
            return {**proposal('close', 'rule', rule={'field': 'quality'}), 'diagnosis': [
                {'example': 0, 'cause': 'missing_property', 'field': '', 'note': 'n'}]}
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    spec = json.loads(json.dumps(SPEC)); spec['program'] = {'rules': [{'field': 'quality', 'when': None,
                                                                       'utilities': {'0': 1, '1': 0, '2': -1}}]}
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual',
                                                             'value': None, 'direction': None, 'n': 300, 'gain_max': 50.0}])
    evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4,
                profile=False).run()
    assert 'residual_report' in seen['ctx'] and 'sides_with_people_pct' in seen['ctx']
    assert 'field_contributions' in seen['ex'] and 'judge_evidence' in seen['ex']
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['diagnosis'][0]['cause'] == 'missing_property'


def test_validation_threshold_rises_with_selections_on_the_same_confirm(tmp_path, monkeypatch):
    monkeypatch.setattr(evm, 'call_json', fake)
    ev = Evaluator(SPEC)
    e = evo.Evolver(ev, world(200), tmp_path, fit=100, check=50, confirm=50, workers=2)
    t = Table(world(200), ev.collect(world(200), tmp_path))
    P = Program([])
    Q = Program([{'field': 'quality', 'when': None, 'utilities': {'0': -1, '1': 0, '2': 1}}])
    v1, v7 = e.validate(t, P, Q, k=1), e.validate(t, P, Q, k=7)
    assert v1['z_required'] == 1.64 and v7['z_required'] > 2.4 and v1['z'] == v7['z']


def test_the_implementation_check_compares_the_judge_with_a_blind_reader(monkeypatch, tmp_path):
    spec = json.loads(json.dumps(SPEC))
    spec['groups'][0]['fields'].pop('quality')
    call = observing({'quality_level': 'quality'})

    def model(**kw):
        if kw.get('name') == 'step':  # the proposer states levels that favour A everywhere (it knows A was chosen)
            p = proposal('start', 'field', field={'name': 'quality_level', 'definition': '0 low .. 2 high',
                                                  'values': ['0', '1', '2']})
            p['cited_examples'] = [{'example': i, 'field': 'quality_level', 'A_level': '2', 'B_level': '2'}
                                   for i in range(6)]
            return p
        return call(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    monkeypatch.setattr(evo, 'diagnose', lambda *a, **k: [{'field': None, 'when': None, 'kind': 'residual',
                                                             'value': None, 'direction': None, 'n': 300, 'gain_max': 50.0}])
    evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, steps=1, workers=4,
                profile=False).run()
    a = json.loads((tmp_path / 'state.json').read_text())['directions'][0]['attempts'][0]
    assert a['blind_levels'] and all(b['stated'] == ['2', '2'] for b in a['blind_levels'])
    assert a['examples']['match'] >= .7  # the judge reads the definition as the blind reader does


def test_a_saturating_scale_is_reported_as_such(tmp_path, monkeypatch):
    monkeypatch.setattr(evm, 'call_json', fake)
    e = evo.Evolver(Evaluator(SPEC), world(100), tmp_path, fit=50, check=25, confirm=25, workers=2)
    rec = {'blind_levels': [{'example': i, 'stated': ['4', '3'], 'blind': ['4', '3']} for i in range(6)]}
    cases = [{'example': i, 'expected': ('4', '3'), 'observed': ('4', '4') if i < 4 else ('4', '3'), 'agrees': i >= 4}
             for i in range(6)]
    assert not e._judge_verdict(cases, 6, rec)
    assert rec['implementation']['saturates_at'] == '4' and 'saturates' in rec['implementation']['reason']


def test_a_new_profile_direction_opens_after_the_program_gains_a_field(monkeypatch, tmp_path):
    monkeypatch.setattr(evm, 'call_json', fake)
    e = evo.Evolver(Evaluator(SPEC), world(200), tmp_path, fit=100, check=50, confirm=50, workers=2)
    e.collect(list(e.pairs.values()))
    state = {'directions': []}
    B = Program([{'field': 'quality', 'when': None, 'utilities': {'0': -1, '1': 0, '2': 1}}])
    d1 = e.open_direction(state, e.tables(), B, 1)
    d1['status'] = 'closed'
    assert d1['class']['kind'] == 'profile' and d1['fields_at_open'] == ['quality']
    d2 = e.open_direction(state, e.tables(), B, 2)
    assert d2 is None or d2['class']['kind'] != 'profile'  # nothing new: no second profile
    state['directions'] = [d1]
    B2 = Program(B.rules + [{'field': 'noise', 'when': None, 'utilities': {'a': 1, 'b': 0}}])
    assert e.open_direction(state, e.tables(), B2, 3)['class']['kind'] == 'profile'  # gained a field: re-weigh all


# ---------------------------------------------------------------------- screening and accumulation
def screening_model(questions, seen=None):
    """A fake model whose screener proposes the given questions; the judge answers 'quality' questions from the
    candidate's hidden quality (q=2 -> yes / high) and the others at random."""
    def model(**kw):
        if kw.get('name') == 'explain':
            return {'property': 'higher quality', 'kind': 'quality'}
        if kw.get('name') == 'screen':
            if seen is not None:
                seen.append(kw)
            return {'what_fixing_ones_share': 'p', 'questions': questions}
        props = kw['schema'].get('properties', {})
        if any(k.startswith('s') and '_' in k for k in props):
            cand = next(b['text'] for b in kw['content'] if b['type'] == 'text' and b['text'].startswith('Candidate:'))
            out = {}
            for k in props:
                line = next(x for x in kw['system'].splitlines() if x.startswith(f'- {k}:'))
                q2 = cand.split('q=')[1][0] == '2'
                if 'quality' not in line:
                    out[k] = random.Random(cand + k).choice(props[k]['enum'][:2])
                elif 'low, medium or high' in line:
                    out[k] = 'high' if q2 else 'low'
                else:
                    out[k] = 'yes' if q2 else 'no'
            return out
        return fake(**kw)
    return model


def screening_evolver(monkeypatch, tmp_path, questions, seen=None, **kw):
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', screening_model(questions, seen))
    spec = json.loads(json.dumps(SPEC))
    spec['groups'][0]['fields'].pop('quality')
    e = evo.Evolver(Evaluator(spec), world(800), tmp_path, fit=300, check=200, confirm=250, workers=4,
                    **{'screen': 1, 'screen_size': len(questions), 'screen_explain': 0, **kw})
    e.collect(list(e.pairs.values()))
    return e


def test_screening_pools_distinctions_that_fix_decisions(monkeypatch, tmp_path):
    seen = []
    e = screening_evolver(monkeypatch, tmp_path, [{'question': 'Is the quality high?', 'favored': 'yes', 'scale': 'yes_no'},
                                                  {'question': 'Is it blue?', 'favored': 'yes', 'scale': 'yes_no'}], seen)
    state = {'directions': [{'id': 'd1', 'class': {'kind': 'profile'}, 'status': 'closed', 'attempts': []}],
             'pool': [], 'screened': [], 'validations': []}
    d = e.open_direction(state, e.tables(), e.ev.program, 2)
    assert d['class']['kind'] == 'screen'
    rec = e.screen(state, d, e.tables(), e.ev.program, 2)
    by = {x['question']: x for x in rec['screened']}
    q = by['Is the quality high?']
    assert q['pooled'] and q['net_fit'] > 0 and q['p_fit'] < .05 and q['net_check'] > 0 and q['direction'] == 1
    assert not by['Is it blue?']['pooled'] and [x['field'] for x in state['pool']] == rec['pooled']
    assert set(q['answers_pct']) == {'yes', 'no'}
    assert 'pooled' in evo.reading(rec) and 'does not agree' not in evo.reading(rec)
    # the screener sees example errors; the screening record outlives the pool and is carried by a resumed run
    assert any(b['type'] == 'text' and b['text'].startswith('{"example": 0') for b in seen[0]['content'])
    assert 'net_decisions_fixed' in seen[0]['system'] and len(state['screened']) == 2
    e2 = evo.Evolver(Evaluator(json.loads(json.dumps(e.ev.spec))), world(800), tmp_path / 'b', fit=300, check=200,
                     confirm=250, workers=4, screen=2, screen_size=2, screen_explain=0, screened_init=state['screened'])
    e2.collect(list(e2.pairs.values()))
    st2 = {'directions': [], 'pool': [], 'validations': [], 'screened': list(e2.screened_init)}
    e2.screen(st2, {'id': 'd9', 'class': {'kind': 'screen', 'when': None}}, e2.tables(), e2.ev.program, 1)
    ctx = json.loads(seen[-1]['content'][0]['text'])
    assert [x['distinction'] for x in ctx['found_fixing_decisions']] == ['Is the quality high?']
    assert 'Is it blue?' in [x['question'] for x in ctx['screened_not_kept']]


def test_screening_learns_the_favoured_side_from_data(monkeypatch, tmp_path):
    e = screening_evolver(monkeypatch, tmp_path, [{'question': 'Is the quality high?', 'favored': 'no',
                                                   'scale': 'yes_no'}])  # the proposal names the wrong side
    state = {'directions': [], 'pool': [], 'screened': [], 'validations': []}
    rec = e.screen(state, {'id': 'd1', 'class': {'kind': 'screen', 'when': None}}, e.tables(), e.ev.program, 1)
    assert rec['screened'][0]['direction'] == -1 and rec['screened'][0]['pooled']
    pooled = state['pool'][0]
    assert pooled['favored'] == 'yes' and pooled['group']['fields'][pooled['field']]['favored'] == 'no'  # group as observed


def test_screen_explains_many_errors_first(monkeypatch, tmp_path):
    seen = []
    e = screening_evolver(monkeypatch, tmp_path, [{'question': 'Is the quality high?', 'favored': 'yes', 'scale': 'yes_no'}],
                          seen, screen_explain=30)
    e.screen({'directions': [], 'pool': [], 'screened': [], 'validations': []},
             {'id': 'd1', 'class': {'kind': 'screen', 'when': None}}, e.tables(), e.ev.program, 1)
    ctx = json.loads(seen[0]['content'][1]['text'])['explanations_of_errors']
    assert ctx['n_explained'] == 30 and ctx['explanations'][0] == 'quality: higher quality'


def test_a_failed_explanation_is_skipped_but_an_auth_error_stops_the_run(monkeypatch, tmp_path):
    error = {'now': RuntimeError('timeout')}

    def model(**kw):
        if kw.get('name') == 'explain':
            raise error['now']
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    e = evo.Evolver(Evaluator(json.loads(json.dumps(SPEC))), world(200), tmp_path, fit=100, check=50, confirm=50,
                    workers=2)
    e.collect(list(e.pairs.values()))
    rows = e.stratified_errors(e.tables()['fit'], e.ev.program, {'kind': 'screen', 'when': None}, 's')[:2]
    assert e.explain_errors(rows) == [{}, {}]
    error['now'] = evo.AuthError('no key')
    try:
        e.explain_errors(rows)
        raise AssertionError('an auth error must stop the run')
    except evo.AuthError:
        pass


def test_aware_and_set_level_explanations(monkeypatch, tmp_path):
    calls = []

    def model(**kw):
        if kw.get('name') in ('explain', 'explain_sets'):
            calls.append(kw)
            return ({'property': 'p', 'kind': 'k'} if kw['name'] == 'explain' else
                    {'signatures': [{'property': 'p', 'kind': 'k'}, {'property': 'q', 'kind': 'k2'}]})
        return fake(**kw)
    for mod in (evm, evo):
        monkeypatch.setattr(mod, 'call_json', model)
    prog = Program.from_json({'rules': [{'field': 'quality', 'when': None, 'utilities': {'0': -1, '1': 0, '2': 1}}]})
    e = evo.Evolver(Evaluator(json.loads(json.dumps(SPEC))), world(200), tmp_path, fit=100, check=50, confirm=50,
                    workers=2, explain_aware=True)
    e.collect(list(e.pairs.values()))
    rows = e.stratified_errors(e.tables()['fit'], e.ev.program, {'kind': 'screen', 'when': None}, 's')[:8]
    e.explain_errors(rows[:2], prog)
    assert 'ALREADY records' in calls[0]['system'] and '0 low .. 2 high' in calls[0]['system']
    e.cfg['explain_sets'], calls[:] = 4, []
    out = e.explain_errors(rows)
    assert len(calls) == 2 and len(out) == 4 and out[0]['kind'] == 'k'


def test_screened_questions_are_linear_from_worst_to_best():
    s3 = {'scale': 'three_level', 'favored': 'high'}
    assert evo._q_order(s3) == ['low', 'medium', 'high']
    assert evo._q_util(s3, 1.0) == {'low': -1.0, 'medium': 0.0, 'high': 1.0}
    assert evo._q_util({'favored': 'no'}, .5) == {'yes': -.5, 'no': .5}
    assert evo._q_order(evo._flipped(s3)) == ['high', 'medium', 'low']


def test_the_pool_is_aggregated_with_one_strength_checked_and_validated(monkeypatch, tmp_path):
    e = screening_evolver(monkeypatch, tmp_path, [{'question': 'Is the quality high?', 'favored': 'no', 'scale': 'yes_no'},
                                                  {'question': 'How high is the quality?', 'favored': 'yes',
                                                   'scale': 'three_level'}], pool_min=2, profile=False)
    state = {'directions': [], 'pool': [], 'screened': [], 'validations': []}
    d = e.open_direction(state, e.tables(), e.ev.program, 1)
    rec = e.screen(state, d, e.tables(), e.ev.program, 1)
    assert len(rec['pooled']) == 2
    e.drop_unused(e.ev.program)  # the screening group leaves the evaluator; the pool keeps it
    d = e.open_direction(state, e.tables(), e.ev.program, 2)
    assert d['class']['kind'] == 'aggregate'  # also without a profile direction
    rec, C = e.aggregate(state, d, e.tables(), e.ev.program, 2)
    assert sorted(rec['change']['fields']) == sorted(x['field'] for x in state['pool'])
    assert len({g['name'] for g in e.ev.spec['groups']}) == len(e.ev.spec['groups'])  # one group, added once
    us = [next(r for r in C.rules if r['field'] == f)['utilities'] for f in rec['change']['fields']]
    assert us[0]['yes'] > us[0]['no'] and us[1]['high'] > us[1]['low']  # the favoured side learned on FIT
    assert {max(u.values()) for u in us} == {rec['change']['strength']}  # one common strength
    assert e.effectiveness(e.tables()['check'], e.ev.program, C, d['class'])['verdict'] == 'passed'


def test_a_screening_run_installs_its_pool_after_validation(monkeypatch, tmp_path):
    e = screening_evolver(monkeypatch, tmp_path, [{'question': 'Is the quality high?', 'favored': 'yes', 'scale': 'yes_no'},
                                                  {'question': 'How high is the quality?', 'favored': 'yes',
                                                   'scale': 'three_level'}], pool_min=2, profile=False, steps=2)
    ev = e.run()
    state = json.loads((tmp_path / 'state.json').read_text())
    assert [x['class']['kind'] for x in state['directions']] == ['screen', 'aggregate']
    assert state['validations'][0]['selected'] and {r['field'] for r in ev.program.rules} == set(
        state['directions'][1]['attempts'][0]['change']['fields'])
    assert state['pool'] == []  # installed distinctions leave the pool
    final = json.loads((tmp_path / 'final.json').read_text())
    assert any(g['name'].startswith('g_screen_') for g in final['groups'])


def test_a_trimmed_evaluator_keeps_the_seed_and_only_the_scored_added_questions():
    spec = json.loads(json.dumps(SPEC))
    spec['groups'] += [{'name': 'g_screen_a', 'fields': {'sa_0': {'definition': 'x', 'values': ['no', 'yes']},
                                                        'sa_1': {'definition': 'y', 'values': ['no', 'yes']}}},
                       {'name': 'g_screen_b', 'fields': {'sb_0': {'definition': 'z', 'values': ['no', 'yes']}}}]
    spec['program'] = {'rules': [{'field': 'quality', 'when': None, 'utilities': {'0': -1, '2': 1}},
                                 {'field': 'sa_1', 'when': None, 'utilities': {'no': -1, 'yes': 1}},
                                 {'field': 'sb_0', 'when': None, 'utilities': {'no': -1, 'yes': 1}}]}
    ev = Evaluator(spec)
    tr = ev.trimmed()
    assert [g['name'] for g in tr.spec['groups']] == ['base', 'g_scored']
    assert tr.spec['groups'][0] == SPEC['groups'][0] and set(tr.spec['groups'][1]['fields']) == {'sa_1', 'sb_0'}
    assert tr.program.to_json() == ev.program.to_json()
    spec['retired'] = ['noise', 'sa_0']  # a retired seed field stays retired; a dropped one is forgotten
    assert Evaluator(spec).trimmed().spec['retired'] == ['noise']
