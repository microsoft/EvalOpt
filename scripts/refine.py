"""Critique-guided revision: an evaluator critiques each output (the observed levels that cost it the most score) and a
generator revises the output to address the critique. For outputs given as text (captions, summaries, page source).

Input JSONL: {"id": ..., "task": ..., "task_images": [...]?, "output": "...", "output_images": [...]?}; output JSONL
adds "critique" and "revised". output_images (e.g. screenshots of a rendered page) are shown to the evaluator and the
generator with the output. Without --evaluator the generator revises without a critique (a baseline)."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalopt.evaluator import TASK_PX, Evaluator  # noqa: E402
from evalopt.llm import DEFAULT_MODEL, AuthError, call_json, image, text  # noqa: E402

REVISE = """Revise the {domain} output below so that it better fulfils the task. {guide}Keep what is already good, do not
add anything you cannot support from the task, and return the complete revised output."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', required=True, help='JSONL with id, task, optional task_images, output')
    ap.add_argument('--out', required=True, help='JSONL to write')
    ap.add_argument('--evaluator', default=None, help='evaluator whose critique guides the revision (none: no critique)')
    ap.add_argument('--cache', required=True, help='cache directory for evaluator and generator calls')
    ap.add_argument('--model', default=None, help='generator model (default: EVALOPT_MODEL)')
    ap.add_argument('--effort', default=None, help='generator reasoning effort, for reasoning models')
    ap.add_argument('--domain', default='text', help='kind of output, e.g. image caption, summary, webpage')
    ap.add_argument('--top', type=int, default=5, help='weaknesses in each critique')
    ap.add_argument('--same-length', action='store_true', help='ask for a revision about as long as the original')
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.inputs) if line.strip()]
    ev = Evaluator.load(a.evaluator) if a.evaluator else None
    cache = Path(a.cache)

    def one(r):
        imgs = r.get('task_images') or ()
        critique = sheet = None
        if ev is not None:
            sheet = ev.sheet(r['task'], cache, imgs)
            out_cand = {'content': r['output'], 'images': r.get('output_images') or []}
            obs = ev.observe(r['task'], sheet, out_cand, cache, imgs)
            critique = ev.critique(sheet, obs, a.top)
        guide = ('Address these weaknesses an evaluator found (most important first):\n' +
                 Evaluator.critique_text(critique, sheet) + '\n') if ev is not None else ''
        content = [text('Task:\n' + r['task']), *[image(p, TASK_PX) for p in imgs], text('Output:\n' + r['output']),
                   *[image(p, TASK_PX) for p in r.get('output_images') or []]]
        out = call_json(model=a.model or DEFAULT_MODEL, name='revise', reasoning_effort=a.effort,
                        system=REVISE.replace('{domain}', a.domain).replace('{guide}', guide) + (
                            f' Keep it about as long as the original (within 10% of {len(r["output"])} characters).'
                            if a.same_length else ''), content=content,
                        schema={'type': 'object', 'additionalProperties': False, 'required': ['revised'],
                                'properties': {'revised': {'type': 'string'}}}, cache_dir=cache / 'revise')
        return {**r, 'critique': critique, 'revised': out['revised']}

    def safe(r):
        try:
            return one(r)
        except AuthError:
            raise
        except Exception as e:  # e.g. an output cut off at the model's length limit: recorded, not fatal
            return {**r, 'critique': None, 'revised': None, 'error': str(e)[:300]}
    failed = []
    with ThreadPoolExecutor(a.workers) as ex, open(a.out, 'w') as f:
        for x in ex.map(safe, rows):
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
            if x.get('error'):
                failed.append(x['error'])
    print(f'{len(rows) - len(failed)} of {len(rows)} outputs revised -> {a.out}')
    if failed:
        print(f'{len(failed)} failed (revised = null), e.g.: {failed[0]}', file=sys.stderr)
    if len(failed) > len(rows) / 2:  # most failing is an error, not a result
        raise SystemExit(1)


if __name__ == '__main__':
    main()
