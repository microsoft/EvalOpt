"""Preference program P: rules over one candidate's observations, optionally conditioned on its task sheet.

A rule: {"field": f, "utilities": {value: u}, "when": {sheet_field: [values]} | null, "tier": "decisive" | null}.
score(candidate) = sum of the utilities of its observed values over the rules that apply to its task (decisive rules
count 1000x, so they decide first). Neutral values carry 0, so a margin comes only from differences that matter.
Utilities are small numbers on fixed shapes (monotone / peaked / worst- or best-level-only / one value), fitted from
data; the program prints as a readable preference profile.
"""
from __future__ import annotations

import json

import numpy as np


class Program:
    def __init__(self, rules=None):
        self.rules = [dict(r) for r in (rules or [])]

    @classmethod
    def from_json(cls, d):
        return cls(d.get('rules', []))

    def to_json(self):
        return {'rules': self.rules}

    def copy(self):
        return Program(json_copy(self.rules))

    @staticmethod
    def applies(rule, sheet):
        return all(sheet.get(k) in v for k, v in (rule.get('when') or {}).items())

    def score(self, sheet, obs):
        s = 0.0
        for r in self.rules:
            if self.applies(r, sheet):
                u = r['utilities'].get(obs.get(r['field']), 0.0)
                s += 1000.0 * u if r.get('tier') == 'decisive' else u
        return s

    def report(self):
        lines = []
        for r in self.rules:
            cond = ' when ' + ', '.join(f"{k} in {v}" for k, v in r['when'].items()) if r.get('when') else ''
            vals = ', '.join(f'{v} {u:+.1f}' for v, u in r['utilities'].items() if abs(u) > 1e-9)
            lines.append(f"{r['field']}{cond}{' [decisive]' if r.get('tier') == 'decisive' else ''}: {vals}")
        return '\n'.join(lines)


def json_copy(x):
    return json.loads(json.dumps(x))


def shapes(spec, scales=(1.0, 2.0)):
    """Candidate utility tables for one observation field. Ordered fields: increasing / decreasing / peaked /
    worst-level-only / best-level-only over the ordered values (values in `na` stay 0), filtered by a definitional
    `direction`; nominal fields: one value up or down."""
    na = set(spec.get('na', []))
    vals = [v for v in spec['values'] if v not in na]
    n = len(vals)
    out = []
    if spec.get('ordered'):
        for s in scales:
            up = np.linspace(-s, s, n)
            out += [up, -up]
            out += [s / 2 - s * np.abs(np.arange(n) - k) / max(k, n - 1 - k) for k in range(1, n - 1)]
            out += [np.array([0.0] * (n - 1) + [-2 * s]), np.array([-2 * s] + [0.0] * (n - 1))]
        d = spec.get('direction')
        if d in ('up', 'down'):
            sign = 1 if d == 'up' else -1
            out = [t for t in out if all(sign * (t[k + 1] - t[k]) >= -1e-9 for k in range(n - 1))]
    else:
        for k in range(n):
            for s in scales:
                for sg in (1, -1):
                    e = np.zeros(n)
                    e[k] = sg * s
                    out.append(e)
    return [{**{v: round(float(u), 2) for v, u in zip(vals, t)}, **{v: 0.0 for v in na}} for t in out]
