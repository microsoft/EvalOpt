"""The evaluator: task sheet (A) -> observations (J) -> preference program (P). Pointwise throughout.

  A  once per task input, sees only the task: task-level facts shared by every candidate of that task (category,
     intent, the requested elements ...). One shared sheet makes candidates of a task comparable.
  J  once per candidate and observation group, sees the task, the shared sheet and ONE candidate: observable facts with
     operational definitions and anchored levels - no quality judgement.
  P  scores one candidate from its sheet and observations (evalopt/program.py).

Spec (JSON):
  {"name": ..., "model": <optional, default EVALOPT_MODEL>, "effort": <optional reasoning effort>,
   "sheet": {"purpose": "...",
             "fields": {name: {"definition": "...", "values": [...]} | {"definition": "...", "list": true}}},
   "groups": [{"name": ..., "view_px": null | 384, "fields": {name: {"definition": "...", "values": [...],
                                              "ordered": bool, "na": [...], "direction": "up"|"down"|null}}}],
   "retired": [fields no longer used by the program],
   "program": {...}}
view_px: J sees the images downscaled so that the longer side is view_px (a glance) instead of full resolution; per
group, or for the whole spec.
Prompts are assembled from the field definitions, so a field and its instruction can never disagree.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import input_id
from .llm import DEFAULT_MODEL, call_json, image, text
from .program import Program

SHEET_ROLE = ("You prepare a TASK SHEET for a text-to-output request, before any candidate is seen. Record task-level "
              "facts only, from the request itself, exactly by the field definitions below. Every candidate of this "
              "task will be observed against this same sheet.")
OBSERVE_ROLE = ("You record OBSERVABLE FACTS about ONE candidate output, using the shared task sheet as the reference "
                "for this task. Do not judge whether the candidate is good; fill each field by its definition, from "
                "what is visible in this candidate.")


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def _definitions(fields):
    return '\n'.join(f"- {k}: {v['definition']}" + (f" Values: {', '.join(v['values'])}." if 'values' in v else
                                                     ' A list of short strings.') for k, v in fields.items())


def _schema(fields):
    props = {k: ({'type': 'array', 'items': {'type': 'string'}} if v.get('list') else
                 {'type': 'string', 'enum': list(v['values'])}) for k, v in fields.items()}
    return {'type': 'object', 'additionalProperties': False, 'required': list(props), 'properties': props}


def candidate_id(candidate):
    return (candidate.get('images') or [None])[0] or _key(candidate)


def output_key(input_id, candidate):
    """Observations depend on the task, so they are keyed by task and output (the same output may recur)."""
    return f'{input_id}|{candidate_id(candidate)}'


CONTENT_CHARS = 12000  # how much of a candidate's text the judge (and the evolving agent's examples) see


def _candidate_blocks(candidate, side=None):
    """What the judge sees of one candidate: its images (e.g. a generated image, screenshots of a rendered page or
    slides) and its text (e.g. a summary, an answer, source code) - both, when it has both (e.g. a webpage's
    screenshots and its source)."""
    blocks = []
    for i, path in enumerate(candidate.get('images', ())):
        blocks += [text(f'Candidate image {i + 1}:'), image(path, side)]
    body = (candidate.get('content') or '')[:CONTENT_CHARS]
    if not candidate.get('images'):
        blocks.append(text('Candidate:\n' + body))
    elif body:
        blocks.append(text('Candidate source:\n' + body))
    return blocks


TASK_PX = 1024  # resolution of task images (e.g. the image to caption, the screenshot to reproduce)


def _task_blocks(task, images=(), chars=3000):
    """The task as the judge sees it: its text and, for tasks that come with images, those images."""
    blocks = [text('Task:\n' + task[:chars])]
    for i, path in enumerate(images or ()):
        blocks += [text(f'Task image {i + 1}:'), image(path, TASK_PX)]
    return blocks


class Evaluator:
    def __init__(self, spec):
        self.spec = json.loads(json.dumps(spec))
        self.program = Program.from_json(self.spec.get('program') or {})

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def save(self, path):
        self.spec['program'] = self.program.to_json()
        Path(path).write_text(json.dumps(self.spec, ensure_ascii=False, indent=1))

    # ------------------------------------------------------------------ fields
    @property
    def sheet_fields(self):
        return self.spec['sheet']['fields']

    @property
    def fields(self):
        """The observation fields in use (name -> spec) across groups."""
        retired = set(self.spec.get('retired', []))
        return {k: v for g in self.spec['groups'] for k, v in g['fields'].items() if k not in retired}

    def retire(self, name):
        """Stop using a field (its group, shared with other fields, is still observed)."""
        if name not in self.spec.setdefault('retired', []):
            self.spec['retired'].append(name)
        self.program.rules = [r for r in self.program.rules if r['field'] != name]

    def trimmed(self, name='g_scored'):
        """A deployable copy: the seed's groups as they are, and of the groups evolution added only the fields the
        program scores, merged into one group (one judge call per output instead of one per added group). The judge
        then answers fewer questions at once, so re-check the trimmed evaluator on held-out pairs before using it."""
        used = {r['field'] for r in self.program.rules}
        spec = json.loads(json.dumps(self.spec))
        added = [g for g in spec['groups'] if g['name'].startswith('g_')]
        kept = {k: v for g in added for k, v in g['fields'].items() if k in used}
        spec['groups'] = [g for g in spec['groups'] if not g['name'].startswith('g_')] + (
            [{'name': name, 'fields': kept}] if kept else [])
        left = {k for g in spec['groups'] for k in g['fields']}
        if spec.get('retired'):  # a retired seed field stays retired
            spec['retired'] = [k for k in spec['retired'] if k in left]
        spec['program'] = self.program.to_json()
        return Evaluator(spec)

    # ------------------------------------------------------------------ calls
    def _call(self, system, schema, content, cache_dir):
        return call_json(model=self.spec.get('model', DEFAULT_MODEL), system=system, schema=schema, content=content,
                         name='record', reasoning_effort=self.spec.get('effort'), cache_dir=cache_dir,
                         timeout=300)

    def sheet_key(self):
        return _key(self.spec.get('model'), self.spec.get('effort'), SHEET_ROLE, self.spec['sheet'])

    def sheet(self, task, cache_dir=None, images=()):
        sys_ = (SHEET_ROLE + '\nPurpose: ' + self.spec['sheet'].get('purpose', '') + '\n' +
                _definitions(self.sheet_fields))
        cd = Path(cache_dir) / 'sheet' / self.sheet_key() if cache_dir else None
        return self._call(sys_, _schema(self.sheet_fields), _task_blocks(task, images, 4000), cd)

    def observe_group(self, group, task, sheet, candidate, cache_dir=None, task_images=()):
        sys_ = OBSERVE_ROLE + '\n' + _definitions(group['fields'])
        content = [*_task_blocks(task, task_images), text('Shared task sheet:\n' + json.dumps(sheet, ensure_ascii=False)),
                   *_candidate_blocks(candidate, group.get('view_px', self.spec.get('view_px')))]
        cd = Path(cache_dir) / 'obs' / _key(self.sheet_key(), group) if cache_dir else None
        return self._call(sys_, _schema(group['fields']), content, cd)

    def observe(self, task, sheet, candidate, cache_dir=None, task_images=()):
        out = {}
        for g in self.spec['groups']:
            out.update(self.observe_group(g, task, sheet, candidate, cache_dir, task_images))
        return out

    def explain(self, group, field, task, sheet, candidate, cache_dir=None, task_images=()):
        """The judge's level for one field of one candidate with the visible evidence it relied on (for inspecting a
        field's implementation, not for scoring)."""
        spec = group['fields'][field]
        sys_ = (OBSERVE_ROLE + '\n' + _definitions({field: spec}) +
                '\nAlso say briefly what you see in this candidate that decides the level.')
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['level', 'evidence'],
                  'properties': {'level': {'type': 'string', 'enum': list(spec['values'])},
                                 'evidence': {'type': 'string'}}}
        content = [*_task_blocks(task, task_images), text('Shared task sheet:\n' + json.dumps(sheet, ensure_ascii=False)),
                   *_candidate_blocks(candidate, group.get('view_px', self.spec.get('view_px')))]
        cd = Path(cache_dir) / 'explain' if cache_dir else None
        return self._call(sys_, schema, content, cd)

    def score(self, sheet, obs):
        return self.program.score(sheet, obs)

    def critique(self, sheet, obs, top=5):
        """What costs this output the most score: for each rule that applies, the utility it loses against the rule's
        best level (summed per field), largest first - the field, its definition, the observed and the best level."""
        lost = {}
        for r in self.program.rules:
            if not self.program.applies(r, sheet) or r['field'] not in obs:
                continue
            u = r['utilities']
            best = max(u, key=u.get)
            cost = (u[best] - u.get(obs[r['field']], 0.0)) * (1000.0 if r.get('tier') == 'decisive' else 1.0)
            if cost > 1e-9:
                x = lost.setdefault(r['field'], {'field': r['field'], 'observed': obs[r['field']], 'best': best, 'cost': 0.0})
                x['cost'] += cost
        fields = self.fields
        items = sorted(lost.values(), key=lambda x: -x['cost'])[:top]
        return [{**x, 'cost': round(x['cost'], 3), 'definition': fields.get(x['field'], {}).get('definition', '')}
                for x in items]

    @staticmethod
    def critique_text(items, sheet=None):
        """The critique as plain text for a reviser; with the task sheet, the task facts the definitions refer to."""
        if not items:
            return 'No weakness found: keep the output as it is unless something is clearly wrong.'
        lines = [f"{i + 1}. {x['definition']} - this output: {x['observed']}; best: {x['best']}."
                 for i, x in enumerate(items)]
        if sheet:
            lines.append('Task facts these refer to: ' + json.dumps(sheet, ensure_ascii=False))
        return '\n'.join(lines)

    # ------------------------------------------------------------------ batch collection
    def collect(self, pairs, cache_dir, workers=64, groups=None):
        """{'sheets': {input_id: sheet}, 'obs': {output_key: observation}} for the pairs; failed calls are left out.
        groups: only these observation groups (others are not re-asked)."""
        tasks = {input_id(p): (p['task'], tuple(p.get('task_images') or ())) for p in pairs}

        def sheet_one(item):
            k, (task, images) = item
            try:
                return k, self.sheet(task, cache_dir, images)
            except RuntimeError:
                return k, None
        with ThreadPoolExecutor(workers) as ex:
            sheets = {k: v for k, v in ex.map(sheet_one, tasks.items()) if v}
        jobs = {}
        for p in pairs:
            k = input_id(p)
            if k in sheets:
                for side in ('winner', 'loser'):
                    jobs.setdefault(output_key(k, p[side]), (tasks[k], sheets[k], p[side]))
        use = [g for g in self.spec['groups'] if groups is None or g['name'] in groups]

        def obs_one(item):
            cid, ((task, images), sh, cand) = item
            out = {}
            for g in use:
                try:
                    out.update(self.observe_group(g, task, sh, cand, cache_dir, images))
                except RuntimeError:
                    return cid, None
            return cid, out
        with ThreadPoolExecutor(workers) as ex:
            obs = {k: v for k, v in ex.map(obs_one, jobs.items()) if v}
        return {'sheets': sheets, 'obs': obs}
