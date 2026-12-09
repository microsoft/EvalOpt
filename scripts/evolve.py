"""Evolve an evaluator from preference pairs (see evalopt/evolve.py)."""
import argparse
import json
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
    ap.add_argument('--out', required=True, help='run directory (state, cache, final evaluator); a rerun resumes it')
    ap.add_argument('--fit', type=int, default=1500, help='pairs for the residual analysis and for fitting utilities')
    ap.add_argument('--check', type=int, default=1000, help='pairs for the implementation and effectiveness checks')
    ap.add_argument('--confirm', type=int, default=1500, help='pairs for validation')
    ap.add_argument('--steps', type=int, default=12, help='attempts in total')
    ap.add_argument('--max-steps', type=int, default=4, help='attempts per direction')
    ap.add_argument('--no-reweight', action='store_true',
                    help='no reweight directions (e.g. when continuing from an already reweighted evaluator)')
    ap.add_argument('--prior-validations', type=int, default=0,
                    help='selections already made on this CONFIRM part by earlier runs')
    ap.add_argument('--exclude', nargs='*', default=[], help='JSON files with lists of pair ids to leave out')
    ap.add_argument('--split-seed', default='split', help='seed of the task-disjoint FIT / CHECK / CONFIRM split')
    ap.add_argument('--model', default=None, help='model of the evolving agent (default: EVALOPT_MODEL)')
    ap.add_argument('--effort', default=None, help='reasoning effort of the evolving agent, for reasoning models')
    ap.add_argument('--domain', default='text-to-image',
                    help='the kind of outputs, e.g. text-to-image, webpage, slides, summarization')
    ap.add_argument('--workers', type=int, default=64, help='parallel judge calls')
    ap.add_argument('--discover', type=int, default=0,
                    help='discover directions with this many screens each (each writes candidate questions and pools '
                         'those that fix decisions; the direction ends by weighing its pool); 0: correct directions')
    ap.add_argument('--resume-from', default=None,
                    help="an earlier run's state.json: carry over its pool and screening record")
    # options of earlier versions, still accepted so that existing scripts keep working (not shown in --help)
    hide = argparse.SUPPRESS
    ap.add_argument('--screen', type=int, dest='discover', help=hide)  # now --discover
    ap.add_argument('--no-profile', action='store_true', dest='no_reweight', help=hide)  # now --no-reweight
    ap.add_argument('--tie', type=float, default=0.0, help=hide)
    ap.add_argument('--confirm-z', type=float, default=1.64, help=hide)
    ap.add_argument('--no-spend', action='store_true', help=hide)
    ap.add_argument('--max-repairs', type=int, default=3, help=hide)
    ap.add_argument('--min-gain', type=float, default=None, help=hide)  # field-class directions were removed
    ap.add_argument('--screen-size', type=int, default=24, help=hide)  # questions per screen
    ap.add_argument('--screen-explain', type=int, default=300, help=hide)  # pairs explained per screen
    for gone in ('--explain-from', '--explain-sets', '--screen-p', '--pool-min'):  # no longer used
        ap.add_argument(gone, default=None, help=hide)
    ap.add_argument('--explain-aware', action='store_true', help=hide)  # no longer used
    a = ap.parse_args()
    gone = [f for f, v in (('--min-gain', a.min_gain), ('--explain-from', a.explain_from), ('--explain-sets', a.explain_sets),
                           ('--screen-p', a.screen_p), ('--pool-min', a.pool_min), ('--explain-aware', a.explain_aware or None))
            if v is not None]
    if gone:
        print(f'note: {", ".join(gone)} no longer used (see README: How it works)', file=sys.stderr)
    prev = json.loads(Path(a.resume_from).read_text()) if a.resume_from else {}
    exclude = set().union(*[set(json.loads(Path(p).read_text())) for p in a.exclude]) if a.exclude else set()
    ev = Evolver(Evaluator.load(a.seed), load_pairs(a.pairs), a.out, fit=a.fit, check=a.check, confirm=a.confirm,
                 steps=a.steps, max_steps=a.max_steps, reweight=not a.no_reweight, prior_validations=a.prior_validations,
                 tie=a.tie, confirm_z=a.confirm_z, spend=not a.no_spend, max_repairs=a.max_repairs,
                 exclude=exclude, split_seed=a.split_seed, model=a.model, effort=a.effort, domain=a.domain,
                 workers=a.workers, discover=a.discover, screen_size=a.screen_size, screen_explain=a.screen_explain,
                 pool_init=prev.get('pool', []),
                 screened_init=prev.get('screened', [])).run()
    print('final evaluator:', Path(a.out) / 'final.json')
    print(ev.program.report())


if __name__ == '__main__':
    main()
