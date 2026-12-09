"""G and validation. G: on CHECK, among the decisions a change alters, are there significantly more better than worse,
with a positive gain and no significant harm outside the direction? Validation: the working evaluator against the best one
on CONFIRM, which no training decision sees; the k-th selection on the same CONFIRM must clear a stricter threshold."""
from __future__ import annotations

from collections import defaultdict

from .data import bootstrap, sign_test
from .directions import in_class


class VerifyMixin:
    def moved(self, table, W, C, cls):
        """Share of the direction's pairs whose margin the candidate moves."""
        m0, m1 = table.margins(W), table.margins(C)
        idx = [i for i, r in enumerate(table.rows) if in_class(r, cls, self.ev.fields)]
        return sum(abs(m1[i] - m0[i]) > 1e-9 for i in idx) / max(len(idx), 1), len(idx)

    def effectiveness(self, table, W, C, cls):
        """Changed decisions on CHECK: better vs worse overall (one-sided sign test) with a positive vote-weighted gain,
        and no significant harm outside the direction's class."""
        v0, v1 = table.values(table.margins(W), self.cfg['tie']), table.values(table.margins(C), self.cfg['tie'])
        dv = v1 - v0
        inside = [in_class(r, cls, self.ev.fields) for r in table.rows]
        better, worse = int((dv > 1e-9).sum()), int((dv < -1e-9).sum())
        ob = sum(1 for x, i in zip(dv, inside) if x > 1e-9 and not i)
        ow = sum(1 for x, i in zip(dv, inside) if x < -1e-9 and not i)
        p, gain = sign_test(better, worse), float(dv.mean()) if len(dv) else 0.0
        harm = sign_test(ow, ob) < self.cfg['alpha']
        verdict = ('passed' if p < self.cfg['alpha'] and gain > 0 and not harm else
                   'against' if better <= worse or gain <= 0 or harm else 'inconclusive')
        return {'verdict': verdict, 'better': better, 'worse': worse, 'p': round(p, 4), 'gain': round(gain, 4),
                'outside': {'better': ob, 'worse': ow}, 'collateral_harm': bool(harm)}

    def validate(self, table, B, W, k=1):
        """W vs B on CONFIRM. The k-th selection made on the same CONFIRM must clear z >= Phi^-1(1 - alpha_c / k)
        (alpha_c = 1 - Phi(confirm_z)): trying many candidates on one validation set would otherwise select luck."""
        from statistics import NormalDist
        nd = NormalDist()
        zk = nd.inv_cdf(1 - (1 - nd.cdf(self.cfg['confirm_z'])) / k) if self.cfg['spend'] else self.cfg['confirm_z']
        v0, v1 = table.values(table.margins(B), self.cfg['tie']), table.values(table.margins(W), self.cfg['tie'])
        by = defaultdict(list)
        for a, b, r in zip(v1, v0, table.rows):
            by[r['input']].append(a - b)
        bs = bootstrap(by)
        return {'diff': bs['diff'], 'ci': bs['ci'], 'z': round(bs['z'], 2), 'better': int((v1 - v0 > 1e-9).sum()),
                'worse': int((v1 - v0 < -1e-9).sum()), 'z_required': round(zk, 2), 'k': k,
                'selected': bool(bs['z'] >= zk)}
