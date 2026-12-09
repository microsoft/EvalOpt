"""Disagreement-based preference mining: which comparisons to ask people about, and how to turn their answers into
training pairs.

Selection. Candidate pairs come from a pool of tasks with several outputs each. Evaluation SIGNALS score every output;
each signal belongs to a GROUP (signals sharing a model or an underlying metric) and judges one quality DIMENSION.
For a pair, every group casts at most one vote per dimension (the sign of its signals' mean score difference), so
correlated signals do not dominate. A pair's disagreement is counted within each dimension only - conflicting
judgments about clarity are compared with each other, not with judgments about completeness - as the number of votes
on the minority side, summed over dimensions. The most contested pairs are selected, together with a random ANCHOR
group that can reveal errors all signals share. Disagreement decides which comparisons to ask about, never which output
is better.

Labels. The target order of a selected pair comes from a compatible existing human preference, or from new blinded
annotation: each question (overall, and optionally per dimension) shows the two outputs in a random order without any
signal information; two raters answer, and a third blinded rater resolves disagreements. Agreed or resolved answers
are decisive labels; ties and unresolved questions give none.

Dataset-specific parts - how the pool is loaded, which signals exist, how existing preferences are matched, how
annotation is collected - are plugged in through the mining config (see configs/mining.example.json).
"""
from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import random
from collections import defaultdict

from .evaluator import Evaluator, candidate_id, output_key


def load_callable(path):
    """'package.module:function' -> the function (for dataset-specific loaders, signals and matchers)."""
    module, name = path.split(':')
    return getattr(importlib.import_module(module), name)


def _hash(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _task(item):
    """The task as it travels with a pair: its text and, for tasks that come with images, those images."""
    return {'task': item['task'], **({'task_images': item['task_images']} if item.get('task_images') else {})}


def pair_key(input_id, a, b):
    """The same two outputs of the same task, in either order."""
    return _hash(str(input_id), sorted([candidate_id(a), candidate_id(b)]))


# ---------------------------------------------------------------------------------------------------------- signals
def score_signals(pool, signals, cache_dir, workers=32):
    """{signal name: {output key: score}}. Signal kinds:
      evaluator  the score of an evaluator spec ("spec")
      field      the level of one ordered observation field ("spec", "field"); higher is better unless the field's
                 direction is down
      python     a function ("callable"): (task, candidate) -> float"""
    pairs = [{'pair_id': f'{it["input_id"]}:{i}', 'input_id': it['input_id'], **_task(it), 'winner': c,
              'loser': c} for it in pool for i, c in enumerate(it['candidates'])]
    out, evaluators = {}, {}
    for s in signals:
        if s['kind'] in ('evaluator', 'field'):
            if s['spec'] not in evaluators:
                ev = Evaluator.load(s['spec'])
                evaluators[s['spec']] = (ev, ev.collect(pairs, cache_dir, workers))
            ev, d = evaluators[s['spec']]
            scores = {}
            for p in pairs:
                cid = output_key(p['input_id'], p['winner'])
                sheet, obs = d['sheets'].get(str(p['input_id'])), d['obs'].get(cid)
                if sheet is None or obs is None:
                    continue
                if s['kind'] == 'evaluator':
                    scores[cid] = ev.score(sheet, obs)
                else:
                    spec = ev.fields[s['field']]
                    if not spec.get('ordered'):
                        raise ValueError(f'signal {s["name"]}: field {s["field"]} is not ordered')
                    vals = [v for v in spec['values'] if v not in spec.get('na', [])]
                    if obs.get(s['field']) in vals:
                        lvl = vals.index(obs[s['field']])
                        scores[cid] = -lvl if spec.get('direction') == 'down' else lvl
            out[s['name']] = scores
        elif s['kind'] == 'python':
            fn = load_callable(s['callable'])
            out[s['name']] = {output_key(it['input_id'], c): float(fn(it['task'], c))
                              for it in pool for c in it['candidates']}
        else:
            raise ValueError(f'unknown signal kind {s["kind"]}')
    return out


def votes(input_id, a, b, signals, scores):
    """{dimension: [+1 / -1 per group]}: one vote per group and dimension, +1 when the group prefers a."""
    diffs = defaultdict(list)
    for s in signals:
        sa, sb = scores[s['name']].get(output_key(input_id, a)), scores[s['name']].get(output_key(input_id, b))
        if sa is not None and sb is not None:
            diffs[(s['dimension'], s['group'])].append(sa - sb)
    out = defaultdict(list)
    for (dim, _), d in diffs.items():
        m = sum(d) / len(d)
        if m:
            out[dim].append(1 if m > 0 else -1)
    return out


def disagreement(v):
    """Votes on the minority side, summed over dimensions (a dimension in conflict counts its weaker side)."""
    return sum(min(x.count(1), x.count(-1)) for x in v.values())


# ---------------------------------------------------------------------------------------------------------- selection
def select(pool, signals, scores, budget, anchor_share=.2, max_pairs_per_input=None, seed=0):
    """The `budget` comparisons to label: the most contested pairs, plus a random anchor share."""
    rng = random.Random(seed)
    cands = []
    for it in pool:
        pairs = list(itertools.combinations(it['candidates'], 2))
        rng.shuffle(pairs)
        for a, b in pairs[:max_pairs_per_input]:
            v = votes(it['input_id'], a, b, signals, scores)
            cands.append({'pair_key': pair_key(it['input_id'], a, b),
                          'input_id': it['input_id'], **_task(it), 'a': a, 'b': b,
                          'votes': dict(v), 'disagreement': disagreement(v)})
    n_anchor = round(budget * anchor_share)
    rng.shuffle(cands)
    anchors = cands[:n_anchor]
    rest = sorted(cands[n_anchor:], key=lambda c: (-c['disagreement'], -len(c['votes'])))
    contested = [c for c in rest if c['disagreement'] > 0][:budget - n_anchor]
    return [{**c, 'anchor': True} for c in anchors] + [{**c, 'anchor': False} for c in contested]


# ---------------------------------------------------------------------------------------------------------- labels
def annotation_tasks(selected, questions, seed=0):
    """Blinded questions (outputs in a random order, no signal information) and the key that un-blinds them.
    questions: {dimension or "overall": question text}."""
    rng = random.Random(seed)
    tasks, key = [], {}
    for c in selected:
        for dim, q in questions.items():
            swap = rng.random() < .5
            qid = _hash(c['pair_key'], dim)[:16]
            first, second = (c['b'], c['a']) if swap else (c['a'], c['b'])
            tasks.append({'question_id': qid, 'dimension': dim, 'question': q, **_task(c),
                          'A': first, 'B': second})
            key[qid] = {'pair_key': c['pair_key'], 'dimension': dim, 'swapped': swap}
    return tasks, key


def adjudicate(answers, key, raters=2):
    """{question_id: label}: 'a' / 'b' (in the selected pair's order) with the share of raters for it, from answers
    [{question_id, rater, answer: "A" | "B" | "tie", adjudicator?: bool}]. Two raters agreeing on A or B decide; if
    both answer tie there is no label; otherwise a third (adjudicator) answer decides, and a tie or a missing
    adjudication gives no label. Also returns the question ids that still need an adjudicator."""
    by = defaultdict(lambda: {'raters': [], 'adjudicator': None})
    for a in answers:
        slot = by[a['question_id']]
        if a.get('adjudicator'):
            slot['adjudicator'] = a['answer']
        else:
            slot['raters'].append(a['answer'])
    labels, pending = {}, []
    for qid, slot in by.items():
        first = slot['raters'][:raters]
        if len(first) < raters:
            continue
        if len(set(first)) == 1 and first[0] in ('A', 'B'):
            winner = first[0]
        elif set(first) == {'tie'}:  # the raters agree that neither is better
            continue
        elif slot['adjudicator'] in ('A', 'B'):
            winner = slot['adjudicator']
        elif slot['adjudicator'] is None:
            pending.append(qid)
            continue
        else:
            continue
        all_answers = first + ([slot['adjudicator']] if slot['adjudicator'] else [])
        share = all_answers.count(winner) / len(all_answers)
        side = {'A': 'b', 'B': 'a'}[winner] if key[qid]['swapped'] else {'A': 'a', 'B': 'b'}[winner]
        labels[qid] = {'side': side, 'share': share}
    return labels, pending


def to_pairs(selected, key, labels, dimension='overall'):
    """Training pairs (pair_id, input_id, task, winner, loser, human_share) from the labels of one question type."""
    by_pair = {c['pair_key']: c for c in selected}
    out = []
    for qid, lab in labels.items():
        k = key[qid]
        if k['dimension'] != dimension:
            continue
        c = by_pair[k['pair_key']]
        w, l = (c['a'], c['b']) if lab['side'] == 'a' else (c['b'], c['a'])
        out.append({'pair_id': k['pair_key'][:16], 'input_id': c['input_id'], **_task(c), 'winner': w,
                    'loser': l, 'human_share': lab['share'], 'anchor': c['anchor']})
    return out


def match_existing(selected, preferences):
    """Split the selection into pairs labelled by compatible existing preferences (same task, same two outputs) and
    pairs that need annotation. preferences: training pairs."""
    known = {pair_key(p['input_id'], p['winner'], p['loser']): p for p in preferences}
    labelled, unlabelled = [], []
    for c in selected:
        p = known.get(c['pair_key'])
        if p is None:
            unlabelled.append(c)
        else:
            labelled.append({**p, 'anchor': c['anchor']})
    return labelled, unlabelled
