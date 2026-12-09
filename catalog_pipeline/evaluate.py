"""Frozen-window classifier benchmark and evidence-grounded CSV gold evaluation."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from difflib import SequenceMatcher
from itertools import batched
import json
from pathlib import Path
import random
import re
import resource
import sys
from time import perf_counter

from .classify import load, select
from .classify.labels import DESCRIPTIONS, FIELDS, PROGRAM
from .model import Block, ROOT, TABLES

WORDS = re.compile('[a-z0-9]+')
GOLD = Path.home() / 'work/college-cataloguer/qa/gold/gold.json'
FIELD_LABEL = {field: label for label, fields in FIELDS.items() for field in fields}
FIELD_LABEL['stated_experiential_requirement_raw'] = 'experiential_learning'
DESC_FIELDS = [field for field, label in FIELD_LABEL.items() if label in DESCRIPTIONS]


def words(text):
    return WORDS.findall(str(text).lower())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def score_windows(units, predictions):
    """Comparable to research: description labels interchange for lenient only."""
    scores = dict(lenient=0, strict=0, positives=0, passing_words=0, passage_words=0)
    for unit in units:
        word_counts = {b['id']: len(words(b['text'])) for b in unit['blocks']}
        for field, gold in unit['gold'].items():
            ids = gold['blocks']
            label = FIELD_LABEL[field]
            fitted = [predictions.get((unit['program'], b), set()) for b in ids]
            got = sum(word_counts[b] for b, labels in zip(ids, fitted) if label in labels)
            n = sum(word_counts[b] for b in ids)
            scores['lenient'] += any(label in labels or label in DESCRIPTIONS and labels & DESCRIPTIONS for labels in fitted)
            scores['strict'] += n > 0 and got >= .5*n
            scores['positives'] += 1
            scores['passing_words'] += got
            scores['passage_words'] += n
    return scores


def benchmark(args):
    units = [u for u in read_json(ROOT / 'data/research/units.json') if u['split'] == args.split]
    blocks = [(u['program'], Block(b['page'], b['id'], b['text'])) for u in units for b in u['blocks']]
    if args.limit is not None and args.limit < len(blocks):
        blocks = random.Random(1228).sample(blocks, args.limit)
        scored = False
    else:
        scored = True
    print(f'Loading {args.classifier}/{args.device} for {len(blocks)} {args.split} blocks', file=sys.stderr, flush=True)
    t = perf_counter()
    model = load(args.classifier, args.device, args.threads)
    load_seconds = perf_counter()-t
    if args.classifier == 'clef-replay':
        predictions = {key: select(p, .2) for key, p in model.by_unit.items()}
        return {'score': score_windows(units, predictions), 'blocks': len(blocks),
                'recorded_input_tokens': model.recorded_input_tokens}
    model.predict([b for _, b in blocks[:args.batch_size]], PROGRAM)  # untimed warmup
    if args.device == 'cuda':
        model.torch.cuda.synchronize()
        model.torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    scores = {}
    for batch in batched(blocks, args.batch_size):
        predictions = model.predict([b for _, b in batch], PROGRAM)
        scores.update({(name, b.id): p for (name, b), p in zip(batch, predictions, strict=True)})
        if (len(scores) - len(batch)) // 100 < len(scores) // 100:
            print(f'  labeled {len(scores)}/{len(blocks)} benchmark blocks', file=sys.stderr, flush=True)
    vram = 0.
    if args.device == 'cuda':
        model.torch.cuda.synchronize()
        vram = model.torch.cuda.max_memory_reserved()/2**20
    elapsed = perf_counter()-t
    result = dict(classifier=args.classifier, device=args.device, blocks=len(blocks), split=args.split,
                  batch=args.batch_size, threads=args.threads, seconds=elapsed, blocks_per_second=len(blocks)/elapsed,
                  load_seconds=load_seconds, peak_vram_mib=vram,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if scored:
        result['threshold'] = args.threshold or model.threshold
        result['score'] = score_windows(units, {k: select(p, result['threshold']) for k, p in scores.items()})
    return result


def pages(value):
    result = set()
    for lo, hi in re.findall(r'(\d+)(?:\s*[-–]\s*(\d+))?', str(value)):
        result.update(range(int(lo), int(hi or lo)+1))
    return result


def passage_match(target, passages):
    """Credit contiguous matching words only, with no double-credit across spans."""
    target = words(target)
    if not target:
        return 0, 0
    hits = set()
    for text in passages:
        for match in SequenceMatcher(None, target, words(text), autojunk=False).get_matching_blocks():
            if match.size >= min(4, len(target)):
                hits.update(range(match.a, match.a+match.size))
    return len(hits), len(target)


def rubric(prediction, passage):
    # Any aligned source block is lenient; strict requires at least half of the
    # literal gold passage, with the correct field and physical source page.
    numerator, denominator = passage_match(passage, prediction)
    return numerator > 0, denominator > 0 and 2*numerator >= denominator, numerator, denominator


def course_gold(code, annotations):
    result = {f: annotations[f]['value'] for f in ('course_title_raw', 'credits_min', 'credits_max', 'prerequisites_raw')
              if f in annotations and annotations[f]['value'] not in ('', None)}
    raw = annotations.get('course_entry_raw', {}).get('value', '')
    head = re.search(r'^'+re.escape(code)+r'\s+(.+?)\s*\((\d*\.?\d+)\s*(?:[-–]\s*(\d*\.?\d+))?\)', raw, re.S)
    if head:
        result.setdefault('course_title_raw', head[1])
        result.setdefault('credits_min', head[2])
        result.setdefault('credits_max', head[3] or head[2])
    return result


def csv_score(out, gold_path, only=None):
    gold = read_json(gold_path)
    split = read_json(gold_path.with_name('sample.json'))
    course_rows = {' '.join(r['course_code_raw'].split()): r for r in read_csv(out/f'{TABLES[2]}.csv')}
    program_rows = defaultdict(list)
    for row in read_csv(out/f'{TABLES[1]}.csv'):
        program_rows[' '.join(words(row['degree_title_raw']))].append(row)
    tape = {}
    with (out/'blocks.jsonl').open(encoding='utf-8') as f:
        for line in f:
            b = json.loads(line)
            tape[b['id']] = b['text']
    passages = defaultdict(list)
    with (out/'evidence.csv').open(encoding='utf-8-sig', newline='') as f:
        for e in csv.DictReader(f):
            if e['table'] == TABLES[1] and e['column'] in FIELD_LABEL:
                passages[e['row_id'], e['column']].append((int(e['page']), tape[e['block_id']][int(e['char_start']):int(e['char_end'])]))
    output = {}
    for group in ([only] if only else ('dev', 'held_out')):
        ps = dict(lenient=0, strict=0, positives=0, passing_words=0, passage_words=0, missing_programs=[], misses=[])
        cs = defaultdict(lambda: [0, 0])
        course_misses = []
        for program in split['programs'][group]:
            name, first = program['title'], program['start_page']
            selected = [r for r in program_rows[' '.join(words(name))]
                        if first in json.loads(r['degree_pdf_pages'] or '[]')]
            if not selected:
                ps['missing_programs'].append(name)
            ids = [r['degree_year_id'] for r in selected]
            for field, g in gold['programs'][name]['fields'].items():
                if field not in FIELD_LABEL or g['verdict'] == 'blank' or not g['value']:
                    continue
                permitted = pages(g['pages'])
                # Grade each award row independently; do not union multiple awards' evidence.
                alternatives = [field] if field not in DESC_FIELDS else DESC_FIELDS
                strict_text = [[text for page, text in passages[i, field] if not permitted or page in permitted] for i in ids]
                lenient_text = [[text for c in alternatives for page, text in passages[i, c]
                                 if not permitted or page in permitted] for i in ids]
                best = max((rubric(pred, g['value']) for pred in strict_text), default=rubric([], g['value']), key=lambda x: x[2])
                lenient = any(rubric(pred, g['value'])[0] for pred in lenient_text)
                ps['lenient'] += lenient
                ps['strict'] += best[1]
                ps['positives'] += 1
                ps['passing_words'] += best[2]
                ps['passage_words'] += best[3]
                if not best[1]:
                    ps['misses'].append([name, field, best[2], best[3]])
        for course in split['courses'][group]:
            code = course['code']
            pred = course_rows.get(code, {})
            cs['coverage'][0] += bool(pred)
            cs['coverage'][1] += 1
            for field, value in course_gold(code, gold['courses'][code]).items():
                actual = pred.get(field)
                good = (Decimal(actual) == Decimal(value) if actual and field.startswith('credits_')
                        else bool(actual) and words(actual) == words(value))
                cs[field][0] += good
                cs[field][1] += 1
                if not good:
                    course_misses.append([code, field, actual, value])
        output[group] = dict(programs=ps, courses=dict(cs), course_misses=course_misses)
    return output


def main():
    parser = argparse.ArgumentParser(prog='python -m catalog_pipeline.evaluate')
    modes = parser.add_subparsers(dest='mode', required=True)
    bench = modes.add_parser('benchmark')
    bench.add_argument('--classifier', choices=('gliner2', 'laya', 'clef-replay'), required=True)
    bench.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    bench.add_argument('--split', choices=('dev', 'held_out'), default='dev')
    bench.add_argument('--threads', type=int, default=4)
    bench.add_argument('--batch-size', type=int, default=4)
    bench.add_argument('--threshold', type=float)
    bench.add_argument('--limit', type=int)
    scores = modes.add_parser('score')
    scores.add_argument('output', type=Path)
    scores.add_argument('--gold', type=Path, default=GOLD)
    scores.add_argument('--split', choices=('dev', 'held_out'))
    args = parser.parse_args()
    result = benchmark(args) if args.mode == 'benchmark' else csv_score(args.output, args.gold, args.split)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
