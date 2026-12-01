"""Score evaluators on held-out pairs and compare each with the first one (input-clustered bootstrap 95% intervals).
Evaluators that share the task sheet and observation groups reuse the same cached model calls."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalopt.data import bootstrap, load_pairs, value  # noqa: E402
from evalopt.directions import Table  # noqa: E402
from evalopt.evaluator import Evaluator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evaluator', action='append', required=True), ap.add_argument('--pairs', required=True)
    ap.add_argument('--cache', required=True), ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--tie', type=float, default=0.0)
    a = ap.parse_args()
    pairs = load_pairs(a.pairs)
    res = []
    for path in a.evaluator:
        ev = Evaluator.load(path)
        t = Table(pairs, ev.collect(pairs, a.cache, a.workers))
        m = t.margins(ev.program)
        rows = {r['pid']: (r, value(x, r['share'], a.tie), value(x, None, a.tie)) for r, x in zip(t.rows, m)}
        res.append((path, rows))
    base = res[0][1]
    for name, rows in res:
        keys = [k for k in rows if k in base]
        if not keys:
            print(f'{name}: no pair with complete observations')
            continue
        line = (f'{name} (n={len(keys)}): vote-weighted agreement {sum(rows[k][1] for k in keys) / len(keys):.4f}, '
                f'accuracy {sum(rows[k][2] for k in keys) / len(keys):.4f}')
        if rows is not base:
            for j, lab in ((1, 'agreement'), (2, 'accuracy')):
                by = defaultdict(list)
                for k in keys:
                    by[rows[k][0]['input']].append(rows[k][j] - base[k][j])
                b = bootstrap(by)
                if b['ci'] is not None:  # needs at least three tasks
                    line += f" | {lab} {100 * b['diff']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}]"
        print(line)


if __name__ == '__main__':
    main()
