"""Export a deployable evaluator: keep the seed's observation groups and, of the questions evolution added, only those
the program scores, asked together in one group. Check the result against the original with scripts/evaluate.py."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalopt.evaluator import Evaluator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evaluator', required=True, help='an evolved evaluator (e.g. a run\'s final.json)')
    ap.add_argument('--out', required=True, help='where to write the trimmed evaluator')
    a = ap.parse_args()
    ev = Evaluator.load(a.evaluator)
    tr = ev.trimmed()
    tr.save(a.out)
    n0 = sum(len(g['fields']) for g in ev.spec['groups'])
    n1 = sum(len(g['fields']) for g in tr.spec['groups'])
    print(f"{a.out}: {len(tr.spec['groups'])} groups (was {len(ev.spec['groups'])}), {n1} questions (was {n0}), "
          f"{len(tr.program.rules)} rules")


if __name__ == '__main__':
    main()
