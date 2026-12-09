import codecs
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from .evaluate import GOLD, csv_score, read_csv, read_json, rubric
from .model import ROOT, TABLES

PDF = ROOT / 'data/Auburn Catalog 2022-2023.pdf'


def run_slice(out, pages):
    if not PDF.is_file():
        pytest.skip('Auburn pilot PDF not available')
    subprocess.run([sys.executable, '-m', 'catalog_pipeline', 'run', str(PDF), '--classifier', 'clef-replay',
                    '--pages', pages, '--out', str(out)], cwd=ROOT, check=True)
    return out


def test_cli_auburn_slice(tmp_path):
    out = run_slice(tmp_path, '28,46,52,601-608,1751,1789-1791')
    rows = []
    for table in TABLES:
        actual = out/f'{table}.csv'
        assert actual.read_bytes().startswith(codecs.BOM_UTF8)
        with actual.open(encoding='utf-8-sig', newline='') as a, (
                ROOT/'data/templates'/f'{table}.csv').open(encoding='utf-8-sig', newline='') as t:
            assert next(csv.reader(a)) == next(csv.reader(t))
        rows.append(read_csv(actual))
    (school,), programs, courses, requirements = rows
    assert school['school_name_raw'] == 'Auburn University'
    assert school['catalog_year'] == '2022-2023'
    assert 'land-grant' in school['university_mission_raw']
    program = next(r for r in programs if r['degree_title_raw'] == 'Curriculum in Biosystems Engineering')
    assert program['total_required_credits_min'] == '126'
    course = next(r for r in courses if r['course_code_raw'] == 'BSEN 2210')
    assert course['credits_min'] == '2' and 'PHYS' in course['prerequisites_raw']
    assert any(r['degree_year_id'] == program['degree_year_id'] and r['course_year_id'] == course['course_year_id']
               and r['requirement_heading_raw'] == 'Fall' for r in requirements)
    tape = {b['id']: b for b in (json.loads(x) for x in (out/'blocks.jsonl').read_text().splitlines())}
    for e in read_csv(out/'evidence.csv'):
        b = tape[e['block_id']]
        assert 0 <= int(e['char_start']) < int(e['char_end']) <= len(b['text'])
        assert int(e['page']) == b['page']
        if e['table'] == TABLES[3]:
            requirement = requirements[int(e['data_row'])-1]
            assert e['row_id'].startswith(requirement['requirement_item_id'] + ':')
            assert requirement[e['column']]
    report = read_json(out/'report.json')
    assert report['structure']['tags']['Table'] == 1240
    assert report['course_census']['parsed_distinct'] == len(courses)
    assert report['cost']['paid_requests'] == 0


def test_word_recall_deduplicates_overlap_and_requires_half():
    gold = 'first second third fourth fifth sixth seventh eighth ninth tenth'
    assert rubric(['first second third fourth']*4, gold) == (True, False, 4, 10)
    assert rubric(['first second third fourth fifth'], gold) == (True, True, 5, 10)


def test_gold_against_real_output(tmp_path):
    gold = Path(os.environ.get('CATALOG_GOLD', GOLD))
    if not gold.is_file() or not gold.with_name('sample.json').is_file():
        pytest.skip('External hand-reviewed gold.json / sample.json not available')
    saved = os.environ.get('CATALOG_GOLD_OUTPUT')
    if saved:
        out = Path(saved)
    else:
        split = read_json(gold.with_name('sample.json'))
        relevant = {28, 46, 52}
        for items in split['courses'].values():
            relevant.update(p for entry in items for p in entry['pages'])
        units = read_json(ROOT/'data/research/units.json')
        relevant.update(b['page'] for unit in units for b in unit['blocks'])
        for items in split['programs'].values():
            relevant.update(x['start_page'] for x in items)
        out = run_slice(tmp_path, ','.join(map(str, sorted(relevant))))
    result = csv_score(out, gold)
    assert result['dev']['programs']['positives'] == 41
    assert result['held_out']['programs']['positives'] == 55
    for group, count in [('dev', 15), ('held_out', 25)]:
        p, c = (result[group][t] for t in ('programs', 'courses'))
        assert 0 <= p['strict'] <= p['lenient'] <= p['positives']
        assert c['coverage'][1] == c['credits_min'][1] == c['credits_max'][1] == c['course_title_raw'][1] == count
        assert c['credits_min'][0] >= .8*count  # Regression guard; not a claim of perfect extraction.
        assert c['course_title_raw'][0] >= .8*count
        assert c['prerequisites_raw'][1] > 0
