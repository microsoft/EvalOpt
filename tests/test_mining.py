import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalopt import mining  # noqa: E402

# 20 tasks x 3 outputs; two independent groups judge "clarity", one group "completeness" with two correlated signals
POOL = [{'input_id': f't{i}', 'task': f'task {i}',
         'candidates': [{'content': f't{i}-o{j}'} for j in range(3)]} for i in range(20)]
SIGNALS = [
    {'name': 'm1', 'kind': 'python', 'callable': 'x:m1', 'group': 'model_1', 'dimension': 'clarity'},
    {'name': 'm2', 'kind': 'python', 'callable': 'x:m2', 'group': 'model_2', 'dimension': 'clarity'},
    {'name': 'c1', 'kind': 'python', 'callable': 'x:c1', 'group': 'metric_c', 'dimension': 'completeness'},
    {'name': 'c2', 'kind': 'python', 'callable': 'x:c2', 'group': 'metric_c', 'dimension': 'completeness'},
]


def fake_signals(name):
    def f(task, c):
        i, j = int(task.split()[1]), int(c['content'][-1])
        if name == 'm2' and i < 5:  # the two clarity models disagree on tasks 0-4
            return -j
        return j
    return f


def scored(monkeypatch):
    monkeypatch.setattr(mining, 'load_callable', lambda path: fake_signals(path.split(':')[1]))
    return mining.score_signals(POOL, SIGNALS, cache_dir=None)


def test_one_vote_per_group_and_dimension_and_contested_pairs_first(monkeypatch):
    scores = scored(monkeypatch)
    a, b = POOL[0]['candidates'][2], POOL[0]['candidates'][0]
    v = mining.votes('t0', a, b, SIGNALS, scores)
    assert v['clarity'] == [1, -1] and v['completeness'] == [1]  # c1 and c2 share a group: one vote
    sel = mining.select(POOL, SIGNALS, scores, budget=10, anchor_share=.2)
    contested = [c for c in sel if not c['anchor']]
    assert len(sel) == 10 and sum(c['anchor'] for c in sel) == 2
    assert all(c['disagreement'] == 1 and c['input_id'] in {f't{i}' for i in range(5)} for c in contested)


def test_blinded_annotation_adjudication_and_training_pairs(monkeypatch):
    scores = scored(monkeypatch)
    sel = mining.select(POOL, SIGNALS, scores, budget=4, anchor_share=0)
    questions, key = mining.annotation_tasks(sel, {'overall': 'Which is better?', 'clarity': 'Which is clearer?'})
    assert len(questions) == 8 and all('votes' not in q and 'disagreement' not in q for q in questions)
    answers = []
    for k, q in enumerate(q for q in questions if q['dimension'] == 'overall'):
        if k == 0:    # raters disagree, the adjudicator decides for A
            answers += [{'question_id': q['question_id'], 'rater': 'r1', 'answer': 'A'},
                        {'question_id': q['question_id'], 'rater': 'r2', 'answer': 'B'},
                        {'question_id': q['question_id'], 'rater': 'r3', 'answer': 'A', 'adjudicator': True}]
        elif k == 1:  # disagreement, no adjudicator yet
            answers += [{'question_id': q['question_id'], 'rater': 'r1', 'answer': 'A'},
                        {'question_id': q['question_id'], 'rater': 'r2', 'answer': 'tie'}]
        else:         # agreement
            answers += [{'question_id': q['question_id'], 'rater': r, 'answer': 'B'} for r in ('r1', 'r2')]
    labels, pending = mining.adjudicate(answers, key)
    assert len(labels) == 3 and len(pending) == 1
    pairs = mining.to_pairs(sel, key, labels)
    assert len(pairs) == 3 and {p['human_share'] for p in pairs} == {1.0, 2 / 3}
    shown = {q['question_id']: q for q in questions}
    for p in pairs:  # the winner is the output the raters picked, whatever order it was shown in
        qid = next(k for k, v in key.items() if v['pair_key'][:16] == p['pair_id'] and v['dimension'] == 'overall')
        picked = 'A' if any(a['question_id'] == qid and a['answer'] == 'A'
                            and (a.get('adjudicator') or a['rater'] == 'r2') for a in answers) else 'B'
        assert p['winner'] == shown[qid][picked]


def test_existing_preferences_label_without_annotation(monkeypatch):
    scores = scored(monkeypatch)
    sel = mining.select(POOL, SIGNALS, scores, budget=4, anchor_share=0)
    c = sel[0]
    pref = {'pair_id': 'x', 'input_id': c['input_id'], 'task': c['task'], 'winner': c['b'], 'loser': c['a']}
    known, unlabelled = mining.match_existing(sel, [pref])
    assert len(known) == 1 and len(unlabelled) == 3 and known[0]['winner'] == c['b']


def test_task_images_travel_with_the_task_through_mining(monkeypatch):
    pool = [{**it, 'task_images': [f'img/{it["input_id"]}.png']} for it in POOL]
    seen = []

    class FakeEvaluator:  # records what an evaluator signal is asked to observe
        program = None

        def collect(self, pairs, cache_dir, workers):
            seen.extend(pairs)
            return {'sheets': {}, 'obs': {}}
    monkeypatch.setattr(mining.Evaluator, 'load', staticmethod(lambda path: FakeEvaluator()))
    mining.score_signals(pool, [{'name': 'e', 'kind': 'evaluator', 'spec': 's.json', 'group': 'e',
                                 'dimension': 'overall'}], cache_dir=None)
    assert seen and all(p['task_images'] == [f'img/{p["input_id"]}.png'] for p in seen)
    monkeypatch.setattr(mining, 'load_callable', lambda path: fake_signals(path.split(':')[1]))
    scores = mining.score_signals(pool, SIGNALS, cache_dir=None)
    sel = mining.select(pool, SIGNALS, scores, budget=4, anchor_share=0)
    assert all(c['task_images'] for c in sel)
    questions, key = mining.annotation_tasks(sel, {'overall': 'Which is better?'})
    assert all(q['task_images'] for q in questions)  # annotators see the image the task is about
    labels = {q['question_id']: {'side': 'a', 'share': 1.0} for q in questions}
    assert all(p['task_images'] for p in mining.to_pairs(sel, key, labels))
    assert 'task_images' not in mining.select(POOL, SIGNALS, scores, budget=4, anchor_share=0)[0]  # text-only tasks
