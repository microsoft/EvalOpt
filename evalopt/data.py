"""Pairs, input-disjoint splits and the objective.

A pair: {"pair_id", "input_id", "task", "winner": candidate, "loser": candidate, "human_share"?: share of raters for
the winner}. The objective of one decision is its vote-weighted agreement: share if the evaluator prefers the winner,
1 - share if the loser, .5 for a tie (|margin| <= tie); accuracy when there is no share. Decision-based, so a program
cannot gain by stretching its scores.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics as st
from math import comb


def load_pairs(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def input_id(p):
    return str(p.get('input_id', p['pair_id']))


def value(margin, share=None, tie=0.0):
    s = 1.0 if share is None else float(share)
    return s if margin > tie else (1 - s) if margin < -tie else 0.5


def split(pairs, sizes, seed='split', exclude=()):
    """{name: pairs} with the given pair counts, by input (an input never spans two parts), fixed hash order.
    sizes: {name: n_pairs} in order; the last part may be smaller if pairs run out. exclude: pair ids left out (e.g.
    pairs an earlier run already used)."""
    ex = set(exclude)
    by = {}
    for p in pairs:
        if p['pair_id'] not in ex:
            by.setdefault(input_id(p), []).append(p)
    order = sorted(by, key=lambda k: hashlib.sha256(f'{seed}:{k}'.encode()).hexdigest())
    out, i = {}, 0
    for name, n in sizes.items():
        out[name] = []
        while i < len(order) and len(out[name]) < n:
            out[name] += by[order[i]]
            i += 1
    return out


def bootstrap(diffs_by_input, n=2000, seed=0):
    """Mean of per-input mean differences, its 95% interval and z (input-clustered)."""
    means = [st.mean(v) for v in diffs_by_input.values() if v]
    if len(means) < 3:
        return {'diff': None, 'ci': None, 'z': 0.0, 'inputs': len(means)}
    rng = random.Random(seed)
    bs = sorted(st.mean(rng.choice(means) for _ in means) for _ in range(n))
    mu, sd = st.mean(means), st.stdev(means)
    z = mu / (sd / len(means) ** .5) if sd else (99.0 if mu > 0 else -99.0 if mu < 0 else 0.0)  # no variance
    return {'diff': mu, 'ci': [bs[int(.025 * n)], bs[int(.975 * n) - 1]], 'z': z, 'inputs': len(means)}


def sign_test(better, worse):
    """One-sided exact sign (McNemar) test that changed decisions improve more often than they worsen: p-value."""
    n = better + worse
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(better, n + 1)) / 2 ** n
