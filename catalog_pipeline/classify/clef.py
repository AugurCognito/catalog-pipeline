"""Clef REST adapter and network-free fixture replay."""
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

from ..model import ROOT

MODEL = 'clef-flash'
CHUNK = 40  # same partition as the recorded research requests


def body_for(blocks, labels):
    if not 1 <= len(blocks) <= 64:
        raise ValueError('Clef needs 1–64 questions per request')
    definitions = '\n'.join(f'{k}: {v}' for k, v in labels.items())
    state = definitions + '\n\n' + '\n'.join(f'[{i}] {x}' for i, x in enumerate(blocks, 1))
    return {'model': MODEL, 'state': state, 'questions': {
        f'b{i}': {'type': 'choice', 'instructions': f'What kind of catalog text is block [{i}]?',
                  'criteria': dict.fromkeys(labels)} for i in range(1, len(blocks)+1)}}


def unpack(data, size):
    return [data['answers'][f'b{i}']['probabilities'] for i in range(1, size+1)]


class Clef:
    """Explicit opt-in transport; the CLI only exposes ClefReplay."""

    def __init__(self, account, token, transport=urlopen):
        if not re.fullmatch(r'[a-zA-Z0-9]+', account) or not token:
            raise ValueError('A Cloudflare account ID and API token are required')
        self.url = f'https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/cloudflare/{MODEL}'
        self.token = token
        self.transport = transport
        self.input_tokens = 0

    def predict(self, blocks, labels):
        body = body_for([b.text for b in blocks], labels)
        request = Request(self.url, data=json.dumps(body).encode(), method='POST', headers={
            'Authorization': f'Bearer {self.token}', 'Content-Type': 'application/json'})
        with self.transport(request, timeout=120) as response:
            data = json.load(response)
        if data.get('success') is False:
            raise RuntimeError(f'Clef API error: {data.get("errors")}')
        data = data.get('result', data)
        self.input_tokens += data['usage']['input_tokens']
        return unpack(data, len(blocks))


def key_for(program, offset):
    return hashlib.sha1(f'{MODEL}{program}{offset}'.encode()).hexdigest()[:12]


def fingerprint(page, text):
    return page, re.sub(r'\s+', ' ', text).strip()


class ClefReplay:
    def __init__(self, data=ROOT / 'data/research'):
        data = Path(data)
        records = data / 'run_clef-flash'
        self.by_text = defaultdict(list)
        self.by_unit = {}
        self.recorded_input_tokens = 0
        self.covered = self.missing = 0
        cached = json.loads((records / 'labels.json').read_text())
        for unit in json.loads((data / 'units.json').read_text()):
            name = unit['program']
            if name not in cached:
                continue
            for start in range(0, len(unit['blocks']), CHUNK):
                batch = unit['blocks'][start:start+CHUNK]
                response = json.loads((records / f'{key_for(name, start)}.json').read_text())
                self.recorded_input_tokens += response['usage']['input_tokens']
                for block, scores in zip(batch, unpack(response, len(batch)), strict=True):
                    if cached[name][block['id']] != scores:
                        raise ValueError(f'Clef replay index disagrees with raw response: {name}/{block["id"]}')
                    self.by_text[fingerprint(block['page'], block['text'])].append(scores)
                    self.by_unit[name, block['id']] = scores

    def predict(self, blocks, labels):
        result = []
        for b in blocks:
            candidates = self.by_text.get(fingerprint(b.page, b.text), ())
            if not candidates:
                self.missing += 1
                result.append({})
            else:
                self.covered += 1
                result.append({k: max(p.get(k, 0.) for p in candidates) for k in labels})
        return result
