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
    ap.add_argument('--max-repairs', type=int, default=3,
                    help='attempts without an implementation pass that end a direction')
    ap.add_argument('--tie', type=float, default=0.0, help='margins up to this size count as ties')
    ap.add_argument('--confirm-z', type=float, default=1.64, help='z a first selection on CONFIRM must clear')
    ap.add_argument('--min-gain', type=float, default=1e9,
                    help='field classes below this gain open no direction (residual directions follow)')
    ap.add_argument('--no-profile', action='store_true',
                    help='no profile direction (e.g. when continuing from an already profiled evaluator)')
    ap.add_argument('--prior-validations', type=int, default=0,
                    help='selections already made on this CONFIRM part by earlier runs')
    ap.add_argument('--no-spend', action='store_true',
                    help='the same z threshold for every validation (no stricter threshold for repeated comparisons)')
    ap.add_argument('--exclude', nargs='*', default=[], help='JSON files with lists of pair ids to leave out')
    ap.add_argument('--model', default=None, help='model of the evolving agent (default: EVALOPT_MODEL)')
    ap.add_argument('--effort', default=None, help='reasoning effort of the evolving agent, for reasoning models')
    ap.add_argument('--domain', default='text-to-image',
                    help='the kind of outputs, e.g. text-to-image, webpage, slides, summarization')
    ap.add_argument('--workers', type=int, default=64, help='parallel judge calls')
    ap.add_argument('--screen', type=int, default=0,
                    help='screening directions: each writes candidate questions, keeps those that fix decisions (pool)')
    ap.add_argument('--screen-size', type=int, default=24, help='candidate questions per screening direction')
    ap.add_argument('--screen-explain', type=int, default=300,
                    help='FIT pairs explained one by one to lead the screener (0: none)')
    ap.add_argument('--explain-from', choices=['errors', 'uncertain', 'random'], default='errors',
                    help="which FIT pairs to explain: the program's errors, its least certain pairs, or a random sample")
    ap.add_argument('--explain-sets', type=int, default=0,
                    help='explain sets of this many pairs at once instead of single pairs (0 or 1: single pairs)')
    ap.add_argument('--explain-aware', action='store_true',
                    help='show the explainer what the program already records')
    ap.add_argument('--screen-p', type=float, default=.05, help='FIT sign-test level a pooled question must clear')
    ap.add_argument('--pool-min', type=int, default=2, help='new pooled questions that open an aggregate direction')
    ap.add_argument('--resume-from', default=None,
                    help="an earlier run's state.json: carry over its pool and screening record")
    a = ap.parse_args()
    prev = json.loads(Path(a.resume_from).read_text()) if a.resume_from else {}
    exclude = set().union(*[set(json.loads(Path(p).read_text())) for p in a.exclude]) if a.exclude else set()
    ev = Evolver(Evaluator.load(a.seed), load_pairs(a.pairs), a.out, fit=a.fit, check=a.check, confirm=a.confirm,
                 steps=a.steps, max_steps=a.max_steps, max_repairs=a.max_repairs, tie=a.tie, confirm_z=a.confirm_z,
                 min_gain=a.min_gain, profile=not a.no_profile, prior_validations=a.prior_validations,
                 spend=not a.no_spend, exclude=exclude, model=a.model, effort=a.effort, domain=a.domain,
                 workers=a.workers, screen=a.screen, screen_size=a.screen_size, screen_explain=a.screen_explain,
                 explain_from=a.explain_from, explain_sets=a.explain_sets, explain_aware=a.explain_aware,
                 screen_p=a.screen_p, pool_min=a.pool_min, pool_init=prev.get('pool', []),
                 screened_init=prev.get('screened', [])).run()
    print('final evaluator:', Path(a.out) / 'final.json')
    print(ev.program.report())


if __name__ == '__main__':
    main()
