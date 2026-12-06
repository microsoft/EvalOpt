"""Problems of an evaluator and statistics of a change - all from cached observations, without model calls.

  diagnose     error classes of the current program:
               field     an observation field (optionally within a task-sheet condition): on the pairs where its values
                         differ, how much value would be gained if the field decided them in its better direction
                         (gain_max), the class size and the raters' agreement with that direction (oracle);
               residual  the pairs of a task-sheet condition that the program decides wrongly or ties, with how many of
                         them no field separates (gain_max = the value lost on them).
  quality      per observation field: how often it separates the two candidates and how often people agree with its
               better level, overall and for adjacent vs. distant levels.
  association  do raters follow a field beyond what the program already decides? (Cochran-Mantel-Haenszel test,
               stratified by the program's margin.)
  fit_rule     the best rule of one field (replacing the program's rules on that field and condition), or its removal.
  joint_fit    all fields fitted together: the direction each field takes and the value lost without it.
  contributions    each field's contribution to one pair's margin.
  residual_report  where the program is still wrong, on all pairs: accuracy by margin band and by request fact, how
                   ties arise, and how often each field sides with people.
"""
from __future__ import annotations

import hashlib
import statistics as st
from collections import defaultdict

import numpy as np

from .data import input_id, value
from .evaluator import output_key
from .program import Program, shapes


class Table:
    """Pairs with their cached sheet and two observations (pairs without complete data are dropped)."""

    def __init__(self, pairs, data):
        self.rows = []
        for p in pairs:
            k = input_id(p)
            sh = data['sheets'].get(k)
            a, b = data['obs'].get(output_key(k, p['winner'])), data['obs'].get(output_key(k, p['loser']))
            if sh is not None and a is not None and b is not None:
                self.rows.append({'pid': p['pair_id'], 'input': k, 'share': p.get('human_share'),
                                  'sheet': sh, 'w': a, 'l': b})

    def __len__(self):
        return len(self.rows)

    def margins(self, prog):
        return np.array([prog.score(r['sheet'], r['w']) - prog.score(r['sheet'], r['l']) for r in self.rows])

    def values(self, margins, tie=0.0):
        return np.array([value(m, r['share'], tie) for m, r in zip(margins, self.rows)])

    def mean_value(self, prog, tie=0.0):
        """Input-clustered mean value (each input weighs the same)."""
        v = self.values(self.margins(prog), tie)
        by = defaultdict(list)
        for x, r in zip(v, self.rows):
            by[r['input']].append(x)
        return st.mean(st.mean(x) for x in by.values()) if by else 0.0


def _level(spec, v):
    vals = [x for x in spec['values'] if x not in set(spec.get('na', []))]
    return vals.index(v) if v in vals else None


def conditions(sheet_fields, table, min_n):
    """Task-sheet conditions worth splitting on: None, and each value of an enum sheet field with >= min_n pairs."""
    out = [None]
    for f, spec in sheet_fields.items():
        if 'values' in spec:
            for v in spec['values']:
                if sum(r['sheet'].get(f) == v for r in table.rows) >= min_n:
                    out.append({f: [v]})
    return out


def people_sign(row):
    return 1 if row['share'] is None or row['share'] >= .5 else -1


def diagnose(table, prog, fields, sheet_fields, tie=0.0, min_n=40, top=10):
    """Field classes (largest gain_max first, `top` of them) and residual classes (largest lost value first)."""
    m = table.margins(prog)
    cur = table.values(m, tie)
    classes, residual = [], []
    for cond in conditions(sheet_fields, table, min_n):
        idx = [i for i, r in enumerate(table.rows) if Program.applies({'when': cond}, r['sheet'])]
        bad = [i for i in idx if m[i] * people_sign(table.rows[i]) <= tie]
        # (a condition holding for nearly all pairs would repeat the unconditional residual class)
        if len(bad) >= min_n and (cond is None or len(idx) <= .7 * len(table)):
            same = sum(all(table.rows[i]['w'].get(f) == table.rows[i]['l'].get(f) for f in fields) for i in bad)
            lost = sum(value(people_sign(table.rows[i]), table.rows[i]['share']) - cur[i] for i in bad)
            residual.append({'field': None, 'when': cond, 'kind': 'residual', 'value': None, 'direction': None,
                             'n': len(idx), 'wrong_or_tied': len(bad), 'no_field_differs': same,
                             'current': round(float(np.mean(cur[idx])), 3), 'gain_max': round(float(lost), 1)})
        for f, spec in fields.items():
            keys = ([('higher', None)] if spec.get('ordered') else [('is', v) for v in spec['values']])
            for kind, val in keys:
                gains, agree, n = [], [], 0
                for i in idx:
                    r = table.rows[i]
                    if kind == 'higher':
                        a, b = _level(spec, r['w'].get(f)), _level(spec, r['l'].get(f))
                        if a is None or b is None or a == b:
                            continue
                        d = 1 if a > b else -1
                    else:
                        a, b = r['w'].get(f) == val, r['l'].get(f) == val
                        if a == b:
                            continue
                        d = 1 if a else -1
                    n += 1
                    agree.append(value(d, r['share']))
                    gains.append((value(d, r['share']), cur[i]))
                if n < min_n:
                    continue
                o = st.mean(agree)
                sign = 1 if o >= .5 else -1  # the better direction of this field in this class
                g = sum((x if sign > 0 else 1 - x) - c for x, c in gains)
                classes.append({'field': f, 'when': cond, 'kind': kind, 'value': val,
                                'direction': 'up' if sign > 0 else 'down', 'n': n,
                                'oracle': round(max(o, 1 - o), 3), 'current': round(st.mean(c for _, c in gains), 3),
                                'gain_max': round(g, 1)})
    classes.sort(key=lambda c: -c['gain_max'])
    residual.sort(key=lambda c: -c['gain_max'])
    return classes[:top] + residual


def quality(table, fields, min_n=20):
    """{field: {'separates': share of pairs, 'agree_higher' ('agree_lower' for a field whose direction is down):
    people agreement with the candidate at the higher (lower) level, 'adjacent' / 'distant': the same for neighbouring
    vs. further-apart levels} (nominal fields: agreement with each value)}."""
    out = {}
    for f, spec in fields.items():
        q, by = {}, defaultdict(list)
        for r in table.rows:
            if spec.get('ordered'):
                a, b = _level(spec, r['w'].get(f)), _level(spec, r['l'].get(f))
                if a is None or b is None or a == b:
                    continue
                v = value((1 if a > b else -1) * (-1 if spec.get('direction') == 'down' else 1), r['share'])
                by['agree_lower' if spec.get('direction') == 'down' else 'agree_higher'].append(v)
                by['adjacent' if abs(a - b) == 1 else 'distant'].append(v)
            else:
                a, b = r['w'].get(f), r['l'].get(f)
                if a != b:
                    by['_any'].append(1)
                    by[f'agree_with_{a}'].append(value(1, r['share']))
                    by[f'agree_with_{b}'].append(value(-1, r['share']))
        n = len(by.get('agree_higher') or by.get('agree_lower') or by.get('_any', []))
        q['separates'] = round(n / max(len(table), 1), 3)
        for k, v in by.items():
            if k != '_any' and len(v) >= min_n:
                q[k] = [round(float(np.mean(v)), 3), len(v)]
        out[f] = q
    return out


def in_class(row, cls, fields):
    if not Program.applies({'when': cls.get('when')}, row['sheet']):
        return False
    if cls['kind'] in ('residual', 'profile', 'aggregate', 'screen'):  # all pairs of the class's condition
        return True
    f = cls['field']
    if cls['kind'] == 'higher':
        a, b = _level(fields[f], row['w'].get(f)), _level(fields[f], row['l'].get(f))
        return a is not None and b is not None and a != b
    return (row['w'].get(f) == cls['value']) != (row['l'].get(f) == cls['value'])


def fit_rule(table, prog, field, spec, when=None, tier=None, scales=(1.0, 2.0, 4.0), tie=0.0, drop=(), keep=None,
             require_gain=True):
    """The best program that replaces prog's rules on (field, when) - and any rule on the fields in `drop` - by one rule
    of the field's shape family, or by nothing (removal), on this table. (program, rule | None), or None if no
    alternative beats prog. keep: only candidate rules (None = removal) for which keep(rule) is true;
    require_gain=False: the best candidate even if it does not beat prog."""
    rest = prog.copy()
    rest.rules = [r for r in rest.rules if not ((r['field'] == field and r.get('when') == when) or r['field'] in drop)]
    best, base = None, table.mean_value(prog, tie)
    for t in [None] + shapes(spec, scales):
        p = rest.copy()
        if t is not None:
            p.rules.append({'field': field, 'when': when, 'utilities': t, **({'tier': tier} if tier else {})})
        if keep is not None and not keep(p.rules[-1] if t is not None else None):
            continue
        v = table.mean_value(p, tie)
        if (v > base + 1e-6 or not require_gain) and (best is None or v > best[0]):
            best = (v, p, p.rules[-1] if t is not None else None)
    return None if best is None else best[1:]


def association(table, prog, field, spec, when=None, bins=(0.0, 1.0, 2.5, 5.0)):
    """Do raters follow `field` beyond what the program already decides? Cochran-Mantel-Haenszel test on the pairs
    the field separates (in tasks matching `when`), stratified by the program's |margin|: per stratum a 2x2 table of
    (field favours the program's choice?) x (raters' majority chose the program's choice?); ties are oriented to a
    pseudo-random side. The field's better side is its definitional direction, else the side raters follow overall.
    Returns n, the Mantel-Haenszel common odds ratio (> 1: raters follow the field beyond the program) and the signed
    z of the CMH statistic."""
    m = table.margins(prog)
    rows = []
    for r, x in zip(table.rows, m):
        a, b = _level(spec, r['w'].get(field)), _level(spec, r['l'].get(field))
        if Program.applies({'when': when}, r['sheet']) and a is not None and b is not None and a != b:
            rows.append((r, x, 1 if a > b else -1))  # +1: the field is higher for the raters' winner
    out = {'n': len(rows), 'separates': round(len(rows) / max(len(table), 1), 3), 'odds_ratio': None, 'z': 0.0}
    if not spec.get('ordered') or len(rows) < 10:
        return out
    sign = (-1 if spec.get('direction') == 'down' else 1 if spec.get('direction') == 'up' else
            (1 if np.mean([value(d, r['share']) for r, _, d in rows]) >= .5 else -1))
    # per stratum: a = field+ people+, b = field+ people-, c = field- people+, d = field- people-
    strata = defaultdict(lambda: np.zeros(4))
    for r, x, d in rows:
        # orientation: the program's choice; for a tie a fixed pseudo-random side (pairs are listed winner first)
        coin = 1 if int(hashlib.sha256(str(r['pid']).encode()).hexdigest(), 16) % 2 else -1
        o = 1 if x > 0 else -1 if x < 0 else coin
        f = sign * d * o > 0        # the field favours the program's choice
        p = people_sign(r) * o > 0  # the raters' majority chose it
        k = sum(abs(x) > t for t in bins)
        strata[k][(0 if p else 1) + (0 if f else 2)] += 1
    num = den = sa = ea = va = 0.0
    for a, b, c, d in strata.values():
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n
        den += b * c / n
        sa += a
        ea += (a + b) * (a + c) / n
        va += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    out['odds_ratio'] = round(float(num / den), 3) if den else None
    out['z'] = round(float((sa - ea) / va ** .5), 2) if va else 0.0
    return out


def joint_fit(table, prog, fields, scales=(1.0, 2.0, 4.0), tie=0.0, passes=3):
    """What the data says when all fields count together: coordinate ascent over each field's unconditional rule (a
    shape of its family, or none) on this table, from prog. Returns the program and, per field with a rule, the value
    lost without it (in percentage points). Evidence for the evolving agent, not an evaluator."""
    p = prog.copy()
    for _ in range(passes):
        changed = False
        for f, spec in fields.items():
            if 'values' not in spec:
                continue
            got = fit_rule(table, p, f, spec, tie=tie, scales=scales)
            if got:
                p, changed = got[0], True
        if not changed:
            break
    base, lost = table.mean_value(p, tie), {}
    for r in p.rules:
        if not r.get('when'):
            q = p.copy()
            q.rules = [x for x in q.rules if x is not r and not (x['field'] == r['field'] and not x.get('when'))]
            lost[r['field']] = round(100 * (base - table.mean_value(q, tie)), 2)
    return p, lost


def contributions(prog, row):
    """Each field's contribution to the margin (winner - loser) of one pair under prog."""
    out = defaultdict(float)
    for side, sg in (('w', 1), ('l', -1)):
        for r in prog.rules:
            if prog.applies(r, row['sheet']):
                u = r['utilities'].get(row[side].get(r['field']), 0.0)
                out[r['field']] += sg * (1000.0 * u if r.get('tier') == 'decisive' else u)
    return dict(out)


def residual_report(table, prog, fields, sheet_fields, min_group=30):
    """Where the program is still wrong, on all pairs of the table: accuracy by margin band and by request fact; how
    ties arise; for every field how often it sides with people where it decides (used fields) or how often it differs
    (unused fields)."""
    rows = table.rows
    if not rows:
        return {}
    m = np.array([x * people_sign(r) for x, r in zip(table.margins(prog), rows)])

    def acc(sel):
        return round(100 * float(np.mean((m[sel] > 1e-9) + 0.5 * (np.abs(m[sel]) <= 1e-9))), 1) if sel.any() else None
    rep = {'pairs': len(rows), 'accuracy': acc(np.ones(len(rows), bool)), 'right': int((m > 1e-9).sum()),
           'tie': int((np.abs(m) <= 1e-9).sum()), 'wrong': int((m < -1e-9).sum())}
    used = {r['field'] for r in prog.rules}
    ties = [r for r, x in zip(rows, m) if abs(x) <= 1e-9]
    rep['ties'] = {'all_fields_identical': sum(all(r['w'].get(f) == r['l'].get(f) for f in fields) for r in ties),
                   'used_fields_identical': sum(all(r['w'].get(f) == r['l'].get(f) for f in used) for r in ties)}
    nz = np.abs(m) > 1e-9
    if nz.sum() >= 3:
        q = np.quantile(np.abs(m[nz]), [1 / 3, 2 / 3])
        rep['accuracy_by_margin_band'] = {
            'small': acc(nz & (np.abs(m) <= q[0])), 'medium': acc((np.abs(m) > q[0]) & (np.abs(m) <= q[1])),
            'large': acc(np.abs(m) > q[1])}
    by = {}
    for f, spec in sheet_fields.items():
        if 'values' not in spec:
            continue
        g = defaultdict(list)
        for i, r in enumerate(rows):
            g[r['sheet'].get(f)].append(i)
        by[f] = {str(v): {'pairs': len(ix), 'accuracy': acc(np.isin(np.arange(len(rows)), ix))}
                 for v, ix in sorted(g.items(), key=lambda kv: -len(kv[1])) if len(ix) >= min_group}
    rep['accuracy_by_request_fact'] = by
    side = {}
    for f in fields:
        if f in used:
            c = np.array([contributions(prog, r).get(f, 0.0) * people_sign(r) for r in rows])
            d = np.abs(c) > 1e-9
            side[f] = {'used': True, 'decides_pairs': int(d.sum()),
                       'sides_with_people_pct': round(100 * float(np.mean(c[d] > 0)), 1) if d.any() else None}
        else:
            side[f] = {'used': False, 'differs_pairs': int(sum(r['w'].get(f) != r['l'].get(f) for r in rows))}
    rep['fields'] = side
    return rep
