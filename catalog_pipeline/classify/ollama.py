"""A general model through a local Ollama server, one page per call (the Sterlingrid pattern).

Blocks are regrouped by page and sent with their heading paths, so the model sees which program a
passage sits under. The reply is forced to a JSON schema with one key per block, each one of the
labels, so it cannot skip a block or invent a label. Each page's answer is cached on disk by a hash
of the model and prompt, so an interrupted run resumes where it stopped.
"""
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

OLLAMA_MODEL = 'qwen3.5:4b'
HOST = os.environ.get('OLLAMA_HOST_URL', 'http://127.0.0.1:11434')
CACHE = Path(os.environ.get('CATALOG_OLLAMA_CACHE', Path.home() / '.cache/catalog-pipeline/ollama'))
MAX_BLOCKS, MAX_CHARS = 40, 7000  # keeps prompt + reply inside a 4,096-token context


def chunks(blocks):
    """Consecutive blocks of one page, split when a page is too long for one call."""
    group, size = [], 0
    for b in blocks:
        if group and (b.page != group[0].page or len(group) >= MAX_BLOCKS or size + len(b.text) > MAX_CHARS):
            yield group
            group, size = [], 0
        group.append(b)
        size += len(b.text)
    if group:
        yield group


def render(group):
    lines, last = [], None
    for i, b in enumerate(group, 1):
        path = ' > '.join(b.path[-3:])
        if path != last:
            lines.append(f'## Under heading: {path or "(none)"}')
            last = path
        lines.append(f'[{i}] {b.text}')
    return f'Page {group[0].page}, {len(group)} blocks:\n' + '\n'.join(lines)


class Ollama:
    threshold = .5

    def __init__(self, model=OLLAMA_MODEL, ctx=4096, most=1):
        self.model, self.ctx, self.most = model, ctx, most
        self.calls = self.cached = 0
        self.in_tokens = self.out_tokens = 0
        CACHE.mkdir(parents=True, exist_ok=True)
        self.cache_path = CACHE / (model.replace(':', '-').replace('/', '_') + '.jsonl')
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.open():
                row = json.loads(line)
                self.cache[row['key']] = row['labels']
        self.revision = (model, self._digest())

    def _digest(self):
        with urllib.request.urlopen(f'{HOST}/api/tags', timeout=30) as r:
            for m in json.load(r)['models']:
                if m['name'] == self.model:
                    return m['digest']
        raise RuntimeError(f'Ollama at {HOST} does not have {self.model}; pull it first')

    def _ask(self, system, user, n, labels):
        one = {'type': 'string', 'enum': list(labels)}
        each = one if self.most == 1 else {'type': 'array', 'items': one, 'minItems': 1, 'maxItems': self.most}
        props = {str(i): each for i in range(1, n + 1)}
        body = dict(model=self.model, stream=False, think=False,
                    format={'type': 'object', 'properties': props, 'required': list(props),
                            'additionalProperties': False},
                    messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                    options=dict(temperature=0, num_ctx=self.ctx, num_predict=(16 if self.most == 1 else 12 + 14 * self.most) * n + 64))
        req = urllib.request.Request(f'{HOST}/api/chat', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=1200) as r:
            reply = json.load(r)
        self.in_tokens += reply.get('prompt_eval_count', 0)
        self.out_tokens += reply.get('eval_count', 0)
        return reply['message']['content']

    def predict(self, blocks, labels):
        if self.most == 1:
            task, answer_as = 'choose exactly one label from this list', 'its label'
        else:
            # One paragraph often describes a program, its careers and its teaching at once.
            task = (f'list every label that applies from this list, most important first, at most {self.most}; '
                    'most blocks need only one, but a block that also states careers, teaching, requirements '
                    'or outcomes gets those labels too')
            answer_as = 'a list of its labels'
        system = ('You label text blocks from a university catalog page. Each block sits under the heading '
                  f'shown above it. For every numbered block, {task}:\n'
                  + '\n'.join(f'- {k}: {v}' for k, v in labels.items())
                  + f'\n\nAnswer with a JSON object mapping every block number to {answer_as}.')
        ordered = sorted(blocks, key=lambda b: (b.page, b.id))
        groups = list(chunks(ordered))
        result, t0 = {}, time.time()
        for done, group in enumerate(groups, 1):
            user = render(group)
            key = hashlib.sha1(f'{self.model}\n{system}\n{user}'.encode()).hexdigest()
            if key in self.cache:
                self.cached += 1
                answer = self.cache[key]
            else:
                for attempt in range(3):
                    raw = self._ask(system, user, len(group), labels)
                    try:
                        answer = {int(k): v for k, v in json.loads(raw).items()}
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if self.most > 1 and all(isinstance(v, list) and v for v in answer.values()):
                        answer = {k: list(dict.fromkeys(v))[:self.most] for k, v in answer.items()}
                    chosen = {x for v in answer.values() for x in ([v] if isinstance(v, str) else v)}
                    if set(answer) == set(range(1, len(group) + 1)) and chosen <= set(labels):
                        break
                else:
                    raise RuntimeError(f'{self.model} gave no valid labels for page {group[0].page} after 3 tries: {raw[:300]}')
                self.calls += 1
                self.cache[key] = {str(k): v for k, v in answer.items()}
                with self.cache_path.open('a') as f:
                    f.write(json.dumps({'key': key, 'labels': self.cache[key]}) + '\n')
            for i, b in enumerate(group, 1):
                result[b.id] = answer[i] if i in answer else answer[str(i)]
            if done % 20 == 0 or done == len(groups):
                print(f'  ollama {self.model}: {done}/{len(groups)} page groups, {self.calls} calls, '
                      f'{self.cached} cached, {time.time() - t0:.0f}s', flush=True)
        picked = {k: [v] if isinstance(v, str) else v for k, v in result.items()}
        return [dict.fromkeys(labels, 0.) | dict.fromkeys(picked[b.id], 1.) for b in blocks]
