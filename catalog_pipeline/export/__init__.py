import csv
from dataclasses import asdict
import json
from pathlib import Path

from ..model import TABLES

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / 'schema.json').read_text())
EVIDENCE = ('table', 'row_id', 'column', 'page', 'block_id', 'char_start', 'char_end', 'data_row')


def csv_value(value):
    if isinstance(value, (list, dict, bool)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return value


def export(out, tables, blocks, labels):
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    with (out / 'evidence.csv').open('w', newline='', encoding='utf-8-sig') as f:
        evidence = csv.writer(f)
        evidence.writerow(EVIDENCE)
        for table in TABLES:
            rows = tables[table]
            counts[table] = len(rows)
            ids = set()
            with (out / f'{table}.csv').open('w', newline='', encoding='utf-8-sig') as file:
                writer = csv.DictWriter(file, fieldnames=SCHEMA[table])
                writer.writeheader()
                for number, row in enumerate(rows, 1):
                    if row.id in ids:
                        raise ValueError(f'Duplicate {table} row ID {row.id}')
                    ids.add(row.id)
                    writer.writerow({key: csv_value(v) for key, v in row.values.items()})
                    for key, spans in row.evidence.items():
                        for s in spans:
                            if not 0 <= s.start < s.end <= len(s.block.text):
                                raise ValueError(f'Invalid evidence span {table}/{row.id}/{key}: {s}')
                            evidence.writerow((table, row.id, key, s.block.page, s.block.id, s.start, s.end, number))
    with (out / 'blocks.jsonl').open('w', encoding='utf-8') as file:
        for b in blocks:
            document = asdict(b)
            if b.id in labels:
                document['labels'] = sorted(labels[b.id])
            file.write(json.dumps(document, ensure_ascii=False, separators=(',', ':')) + '\n')
    return counts


def template_counts(path):
    counts = {}
    for table in TABLES:
        file = path / f'{table}.csv'
        if file.is_file():
            with file.open(newline='', encoding='utf-8-sig') as f:
                reader = csv.reader(f)
                if next(reader) != SCHEMA[table]:
                    raise ValueError(f'Template header changed: {file}')
                counts[table] = sum(1 for _ in reader)
    return counts
