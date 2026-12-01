"""Evolve an evaluator from preference pairs (see evalopt/evolve.py)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalopt.data import load_pairs  # noqa: E402
from evalopt.evaluator import Evaluator  # noqa: E402
from evalopt.evolve import Evolver  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', required=True, help='seed evaluator spec (JSON)')
    ap.add_argument('--pairs', required=True, help='training pairs (JSONL)')
    ap.add_argument('--out', required=True, help='run directory (state, cache, final evaluator)')
    ap.add_argument('--fit', type=int, default=1500, help='pairs for fitting utilities')
    ap.add_argument('--check', type=int, default=1000, help='pairs for the implementation and effectiveness checks')
    ap.add_argument('--confirm', type=int, default=1500, help='pairs for validation')
    ap.add_argument('--steps', type=int, default=12, help='attempts in total')
    ap.add_argument('--max-steps', type=int, default=4, help='attempts per direction')
    ap.add_argument('--max-repairs', type=int, default=3,
                    help='attempts without an implementation pass that end a direction')
    ap.add_argument('--model', default=None, help='model of the evolving agent (default: EVALOPT_MODEL)')
    ap.add_argument('--effort', default=None, help='reasoning effort of the evolving agent, for reasoning models')
    ap.add_argument('--domain', default='text-to-image',
                    help='the kind of outputs, e.g. text-to-image, webpage, slides, summarization')
    ap.add_argument('--workers', type=int, default=64)
    a = ap.parse_args()
    ev = Evolver(Evaluator.load(a.seed), load_pairs(a.pairs), a.out, fit=a.fit, check=a.check, confirm=a.confirm,
                 steps=a.steps, max_steps=a.max_steps, max_repairs=a.max_repairs, model=a.model, effort=a.effort,
                 domain=a.domain, workers=a.workers).run()
    print('final evaluator:', Path(a.out) / 'final.json')
    print(ev.program.report())


if __name__ == '__main__':
    main()
