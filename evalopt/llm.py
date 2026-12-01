"""A small OpenAI-compatible client: one chat completion under a strict JSON schema, with an on-disk cache.

Configuration (environment variables):
  EVALOPT_BASE_URL         API base URL (default https://api.openai.com/v1)
  EVALOPT_API_KEY          API key (falls back to OPENAI_API_KEY)
  EVALOPT_MODEL            default model (a vision model with JSON-schema output)
  EVALOPT_MAX_CONCURRENCY  requests in flight per process (default 32)
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import mimetypes
import os
import random
import threading
import time
from pathlib import Path

import requests

DEFAULT_MODEL = os.environ.get('EVALOPT_MODEL', 'gpt-4o')
_slots = threading.BoundedSemaphore(int(os.environ.get('EVALOPT_MAX_CONCURRENCY', '32')))
_locks, _locks_guard = {}, threading.Lock()


class AuthError(Exception):
    """The endpoint refused the credentials; stops the run instead of counting as one failed call."""


def text(value) -> dict:
    return {'type': 'text', 'text': value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}


def image(path, side=None) -> dict:
    """An image block; side: downscale so that the longer side is at most `side` pixels."""
    if not side:
        mime = mimetypes.guess_type(str(path))[0] or 'image/png'
        data = base64.b64encode(Path(path).read_bytes()).decode()
        return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}}
    from PIL import Image
    im = Image.open(path).convert('RGB')
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=85)
    data = base64.b64encode(buf.getvalue()).decode()
    return {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{data}'}}


def call_json(*, model, system, content, schema, name='output', reasoning_effort=None, cache_dir=None, retries=6,
              timeout=600):
    """The JSON object the model returns for (system, content) under `schema`. Raises RuntimeError on failure."""
    body = {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
            'response_format': {'type': 'json_schema', 'json_schema': {'name': name, 'strict': True, 'schema': schema}},
            **({'reasoning_effort': reasoning_effort} if reasoning_effort else {})}
    if not cache_dir:
        return _post(body, retries, timeout)
    cache = Path(cache_dir) / (hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() + '.json')
    with _locks_guard:
        lock = _locks.setdefault(str(cache), threading.Lock())
    with lock:  # identical requests wait for the first one and share its answer
        if cache.exists():
            try:
                return json.loads(cache.read_text())
            except ValueError:
                pass
        value = _post(body, retries, timeout)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f'{cache.name}.{os.getpid()}.{threading.get_ident()}.tmp')
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        os.replace(tmp, cache)
        return value


def _post(body, retries, timeout):
    url = os.environ.get('EVALOPT_BASE_URL', 'https://api.openai.com/v1').rstrip('/') + '/chat/completions'
    key = os.environ.get('EVALOPT_API_KEY') or os.environ.get('OPENAI_API_KEY')
    headers = {'Content-Type': 'application/json', **({'Authorization': f'Bearer {key}'} if key else {})}
    error = None
    for attempt in range(1, retries + 1):
        try:
            with _slots:
                r = requests.post(url, headers=headers, json=body, timeout=timeout)
            if r.status_code in (401, 403):
                raise AuthError(f'HTTP {r.status_code}: {r.text[:200]}')
            if r.status_code in (429, 500, 502, 503, 504):
                error = f'HTTP {r.status_code}'
            elif r.status_code >= 400:  # a bad request does not improve with retries
                raise RuntimeError(f'model call failed: HTTP {r.status_code}: {r.text[:200]}')
            else:
                return json.loads(r.json()['choices'][0]['message']['content'])
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
            error = f'{type(exc).__name__}: {exc}'
        time.sleep(min(60, 2 ** attempt) * random.uniform(0.5, 1.0))
    raise RuntimeError(f'model call failed: {error}')
