import json
import shutil
import subprocess
import sys

import pymupdf
import pytest

from .degrade import main as degrade
from .evaluate import read_csv, read_json
from .model import ROOT, TABLES
from .structure import extract
from .worst_case import distance


@pytest.mark.parametrize('reference, observed, edits', [
    ('', 'xx', 2), ('xx', '', 2), ('same', 'same', 0), ('kitten', 'sitting', 3),
    ('crème brûlée', 'creme brûlée', 1), ('xabcd', 'abcdy', 2),
])
def test_character_edit_distance(reference, observed, edits):
    assert distance(reference, observed) == distance(observed, reference) == edits


def test_mixed_routes_use_content_not_filename(tmp_path):
    if not shutil.which('tesseract'):
        pytest.skip('Tesseract executable is not available')
    path = tmp_path/'body-has-tags.pdf'
    with pymupdf.open() as pdf:
        native = pdf.new_page(width=420, height=260)
        native.insert_text((35, 90), 'Example University Academic Catalog', fontsize=18)
        raster = native.get_pixmap(dpi=200)
        scan = pdf.new_page(width=420, height=260)
        scan.insert_image(scan.rect, pixmap=raster)
        pdf.save(path)
    checkpoint = (tmp_path/'ocr.sqlite', 'test-document')
    blocks, _, _, report = extract(path, checkpoint_info=checkpoint)
    assert report['ocr_cached_pages'] == 0
    backed_up, _, _, cached = extract(path, checkpoint_info=checkpoint)
    assert cached['ocr_cached_pages'] == 1 and backed_up == blocks
    assert report['document_route'] == 'mixed'
    assert report['route_counts'] == {'layout': 1, 'ocr': 1}
    assert any(b.page == 2 and 'Example University' in b.text for b in blocks)
    blocks, _, _, report = extract(path, structure='layout')
    assert report['document_route'] == 'layout' and report['pages_without_text'] == [2]
    assert all(b.page == 1 for b in blocks)


@pytest.mark.parametrize('variant, route', [('untagged', 'layout'), ('scan-clean', 'ocr')])
def test_degraded_auburn_cli_slice(tmp_path, variant, route):
    source = ROOT/'data/Auburn Catalog 2022-2023.pdf'
    if not source.is_file():
        pytest.skip('Auburn PDF fixture is not available')
    if route == 'ocr' and not shutil.which('tesseract'):
        pytest.skip('Tesseract executable is not available')
    selected = [28, 46, 942, 943, 1957]  # Dev journalism program and a dev gold course.
    pdf = ROOT/'data/degraded'/f'{variant}.pdf'
    if not pdf.is_file():
        slice_path = tmp_path/'source-slice.pdf'
        with pymupdf.open(source) as original, pymupdf.open() as cropped:
            for p in selected:
                cropped.insert_pdf(original, from_page=p-1, to_page=p-1)
            cropped.save(slice_path)
        degrade([str(slice_path), '--out-dir', str(tmp_path), '--variant', variant])
        pdf = tmp_path/f'{variant}.pdf'
        selected = list(range(1, 6))
    out = tmp_path/'result'
    subprocess.run([sys.executable, '-m', 'catalog_pipeline', 'run', str(pdf), '--classifier', 'clef-replay',
                    '--structure', 'auto', '--pages', ','.join(map(str, selected)), '--out', str(out),
                    '--ocr-workers', '2' if route == 'ocr' else '1'],
                   cwd=ROOT, check=True)
    school, programs, courses, requirements = [read_csv(out/f'{key}.csv') for key in TABLES]
    assert len(school) == 1
    journalism = next(r for r in programs if r['degree_title_raw'] == 'Journalism — Sports Production Option')
    ismn = next(r for r in courses if r['course_code_raw'] == 'ISMN 8030')
    assert ismn['credits_min'] and json.loads(ismn['course_pdf_pages']) == [selected[-1]]
    assert any(r['degree_year_id'] == journalism['degree_year_id'] and 'ENGL 1100' in r['requirement_item_raw']
               and r['group_link_basis'] == 'inferred_curriculum_row' for r in requirements)
    report = read_json(out/'report.json')
    assert report['structure']['document_route'] == route
    assert [(r['page'], r['route']) for r in report['structure']['page_routes']] == [(p, route) for p in selected]
    assert report['structure']['layout_cells'] > 0 and report['structure']['tag_cells'] == 0
    assert report['structure']['ocr_seconds'] > 0 if route == 'ocr' else report['structure']['ocr_seconds'] == 0
    tape = {b['id']: b for b in map(json.loads, (out/'blocks.jsonl').read_text().splitlines())}
    for e in read_csv(out/'evidence.csv'):
        b = tape[e['block_id']]
        assert 0 <= int(e['char_start']) < int(e['char_end']) <= len(b['text'])
        assert int(e['page']) == b['page']
