"""Collect training preferences by disagreement-based mining (see evalopt/mining.py).

  python scripts/mine.py select --config configs/mining.example.json --out runs/mining
      scores the pool with the configured signals, selects contested + anchor comparisons, takes labels from
      compatible existing preferences and writes blinded annotation questions for the rest:
        selected.jsonl, labelled_pairs.jsonl, annotation/questions.jsonl, annotation/key.json
  python scripts/mine.py ingest --out runs/mining --answers answers.jsonl
      adjudicates the annotators' answers and writes the training pairs:
        pairs.jsonl (overall question + existing preferences), pairs_<dimension>.jsonl,
        annotation/needs_adjudication.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalopt import mining  # noqa: E402
from evalopt.data import load_pairs  # noqa: E402


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def cmd_select(a):
    cfg = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    pool = (mining.load_callable(cfg['loader'])(cfg['pool']) if cfg.get('loader') else load_pairs(cfg['pool']))
    scores = mining.score_signals(pool, cfg['signals'], out / 'cache', a.workers)
    sel = mining.select(pool, cfg['signals'], scores, cfg['budget'], cfg.get('anchor_share', .2),
                        cfg.get('max_pairs_per_input'), cfg.get('seed', 0))
    known = []
    if cfg.get('existing_preferences'):
        prefs = (mining.load_callable(cfg['preference_loader'])(cfg['existing_preferences'])
                 if cfg.get('preference_loader') else load_pairs(cfg['existing_preferences']))
        known, unlabelled = mining.match_existing(sel, prefs)
    else:
        unlabelled = sel
    questions, key = mining.annotation_tasks(unlabelled, cfg['questions'], cfg.get('seed', 0))
    write_jsonl(out / 'selected.jsonl', sel)
    write_jsonl(out / 'labelled_pairs.jsonl', known)
    write_jsonl(out / 'annotation' / 'questions.jsonl', questions)
    (out / 'annotation' / 'key.json').write_text(json.dumps(key, indent=1))
    print(f'selected {len(sel)} comparisons ({sum(c["anchor"] for c in sel)} anchors); {len(known)} labelled by '
          f'existing preferences; {len(questions)} questions for annotation in {out / "annotation"}')


def cmd_ingest(a):
    out = Path(a.out)
    sel = load_pairs(out / 'selected.jsonl')
    key = json.loads((out / 'annotation' / 'key.json').read_text())
    labels, pending = mining.adjudicate(load_pairs(a.answers), key, a.raters)
    pending = set(pending)
    write_jsonl(out / 'annotation' / 'needs_adjudication.jsonl',
                [q for q in load_pairs(out / 'annotation' / 'questions.jsonl') if q['question_id'] in pending])
    known = load_pairs(out / 'labelled_pairs.jsonl') if (out / 'labelled_pairs.jsonl').exists() else []
    dims = sorted({k['dimension'] for k in key.values()})
    for dim in dims:
        pairs = mining.to_pairs(sel, key, labels, dim)
        write_jsonl(out / ('pairs.jsonl' if dim == 'overall' else f'pairs_{dim}.jsonl'),
                    pairs + (known if dim == 'overall' else []))
        print(f'{dim}: {len(pairs)} decisive labels')
    print(f'{len(pending)} questions need a third (adjudicating) rater')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select')
    s.add_argument('--config', required=True), s.add_argument('--out', required=True)
    s.add_argument('--workers', type=int, default=32)
    i = sub.add_parser('ingest')
    i.add_argument('--out', required=True), i.add_argument('--answers', required=True)
    i.add_argument('--raters', type=int, default=2, help='raters per question before adjudication')
    a = ap.parse_args()
    {'select': cmd_select, 'ingest': cmd_ingest}[a.cmd](a)


if __name__ == '__main__':
    main()
