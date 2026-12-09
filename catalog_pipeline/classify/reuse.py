"""Reuse completed text-only Laya decisions from the same PDF and vocabulary."""
import csv
import json

from ..model import TABLES
from .labels import PROGRAM, UNIVERSITY


def load_text_only_labels(source, document_id, model, threshold):
    report = json.loads((source/'report.json').read_text())['classifier']
    expected = ('laya', 'text-only', tuple(model.revision), threshold)
    observed = (report['name'], report.get('input_format'), tuple(report.get('revision', ())), report['threshold'])
    if model.input_format != 'text-only' or observed != expected:
        raise ValueError('Laya label reuse requires the same model, text-only input and threshold')
    with (source/f'{TABLES[0]}.csv').open(encoding='utf-8-sig', newline='') as f:
        if next(csv.DictReader(f))['source_document_id'] != document_id:
            raise ValueError('Laya label reuse is limited to the same source PDF')
    # The tape stores final labels, not probabilities. Outputs from the two
    # vocabularies can share only "other"; never guess its vocabulary.
    from_tape = {'front': [], 'program': []}
    ambiguous = []
    with (source/'blocks.jsonl').open() as f:
        for block in map(json.loads, f):
            labels = frozenset(block.get('labels', ()))
            if not labels:
                continue
            item = (block['text'], labels)
            if labels == {'other'}:
                ambiguous.append(item)
            elif labels <= UNIVERSITY.keys():
                from_tape['front'].append(item)
            elif labels <= PROGRAM.keys():
                from_tape['program'].append(item)
    counts = {section: report[f'{section}_blocks'] for section in from_tape}
    if sum(map(len, from_tape.values())) + len(ambiguous) == sum(counts.values()):
        # We can resolve other-only when one vocabulary already accounts for
        # every input and the total count excludes any overlap on the tape.
        for complete, remaining in (('front', 'program'), ('program', 'front')):
            if len(from_tape[complete]) == counts[complete] and len(from_tape[remaining])+len(ambiguous) == counts[remaining]:
                from_tape[remaining].extend(ambiguous)
                break
    result = {}
    for section, items in from_tape.items():
        choices = {}
        for text, labels in items:
            choices.setdefault(text, set()).add(labels)
        result[section] = {text: next(iter(labels)) for text, labels in choices.items() if len(labels) == 1}
    return result
