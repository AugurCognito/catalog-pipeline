"""Controlled Laya format check on production prose, using dev passages only."""
import argparse
from collections import Counter
from itertools import batched
import json
from pathlib import Path
from time import perf_counter

from ..evaluate import FIELD_LABEL, GOLD, pages, read_json, rubric
from ..model import Block
from . import Laya, select
from .labels import DESCRIPTIONS, PROGRAM


def probe(tape, device):
    dev = read_json(GOLD.with_name('sample.json'))['programs']['dev']
    gold = read_json(GOLD)['programs']
    targets = [(FIELD_LABEL[field], pages(g['pages']), g['value']) for item in dev
               for field, g in gold[item['title']]['fields'].items()
               if field in FIELD_LABEL and g['verdict'] != 'blank' and g['value']]
    wanted = set.union(*(ps for _, ps, _ in targets))
    with tape.open() as f:
        source = [b for b in map(json.loads, f) if b['page'] in wanted and b['kind'] in ('text', 'note')
                  and b.get('labels')]
    source.sort(key=lambda b: len(b['text']))
    blocks = [Block(b['page'], b['id'], b['text'], path=tuple(b['path'])) for b in source]
    model = Laya(device, 4)
    results = {}
    # Same prose and passage rubric in all arms. The exact legacy predictions
    # already exist on the production tape (legacy decoding at threshold .2).
    for mode in ('legacy', 'text-only', 'prose'):
        t = perf_counter()
        if mode == 'legacy':
            arms = {0.2: [set(b['labels']) for b in source]}
        else:
            raw = [p for batch in batched(blocks, 4) for p in model.predict_format(list(batch), PROGRAM, mode)]
            arms = {threshold: [select(p, threshold) for p in raw] for threshold in (.2, .35, .5)}
        scored = {}
        for threshold, predicted in arms.items():
            strict, lenient, word_count = 0, 0, 0
            for label, ps, value in targets:
                exact = [b.text for b, labels in zip(blocks, predicted) if b.page in ps and label in labels]
                loose = [b.text for b, labels in zip(blocks, predicted)
                         if b.page in ps and (label in labels or label in DESCRIPTIONS and DESCRIPTIONS & labels)]
                _, passed, words, _ = rubric(exact, value)
                strict += passed
                word_count += words
                lenient += rubric(loose, value)[0]
            scored[threshold] = dict(strict=strict, lenient=lenient, matched_words=word_count,
                                     selected=Counter(label for labels in predicted for label in labels))
        results[mode] = dict(seconds=perf_counter()-t, thresholds=scored)
        print(f'{mode}: {scored[.2]["strict"]}/{len(targets)} strict; '
              f'{scored[.2]["lenient"]}/{len(targets)} lenient; {results[mode]["seconds"]:.1f}s', flush=True)
    return dict(blocks=len(blocks), positives=len(targets), results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tape', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    args.out.write_text(json.dumps(probe(args.tape, args.device), indent=2) + '\n')
