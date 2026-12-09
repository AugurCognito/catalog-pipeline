"""Reproducible OCR quality/throughput samples and gold scan page selection."""
import argparse
from itertools import batched
import json
from pathlib import Path
import resource
from statistics import mean, median
from time import perf_counter
import unicodedata

import pymupdf

from .evaluate import GOLD, pages, read_json
from .model import Block, ROOT
from .structure.layout import lines_from_dict
from .structure.outline import bookmarks, parse_pages

# Fixed dev-only sample: front matter, prose, curriculum and course descriptions.
DEV_OCR_PAGES = '46,942-943,1374,1506,1557,1885,1957'


def reading_text(lines):
    """Common row-major order. CER includes ordering and segmentation errors."""
    rows = []
    for line in sorted(lines, key=lambda x: (x.bbox[1]+x.bbox[3])/2):
        x, top, _, bottom = line.bbox
        y = (top+bottom)/2
        if not rows or y-rows[-1][0] > 4.0:
            rows.append((y, []))
        rows[-1][1].append((x, line.text))
    text = ' '.join(text for _, row in rows for _, text in sorted(row))
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def distance(reference, hypothesis):
    """Exact Levenshtein distance, with one bit per reference prefix (Myers)."""
    width = len(reference)
    if not width:
        return len(hypothesis)
    masks = {}
    for i, c in enumerate(reference):
        masks[c] = masks.get(c, 0) | (1 << i)
    positive, negative, high, cost = -1, 0, 1 << (width-1), width
    for c in hypothesis:
        eq = masks.get(c, 0)
        v = eq | negative
        h = (((eq & positive) + positive) ^ positive) | eq
        ph = negative | ~(h | positive)
        mh = positive & h
        cost += bool(ph & high) - bool(mh & high)
        ph, mh = (ph << 1) | 1, mh << 1
        positive, negative = mh | ~(v | ph), ph & v
    return cost


def sample(source, inputs, spec, backend, device):
    from .structure.ocr import make_ocr_engine

    t = perf_counter()
    engine = make_ocr_engine(backend, device) if backend != 'native' else None
    startup = perf_counter()-t
    results = {}
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    with pymupdf.open(source) as pdf:
        selected = parse_pages(spec, len(pdf))
        refs = {p: reading_text(lines_from_dict(pdf[p-1].get_text('dict', flags=flags))) for p in selected}
        for variant in inputs:
            rows = []
            with pymupdf.open(variant) as inp:
                if len(inp) != len(pdf):
                    raise ValueError(f'{variant}: physical page count differs from source')
                for p in selected:
                    t = perf_counter()
                    page = inp[p-1]
                    lines = engine.page_lines(page).lines if engine else lines_from_dict(page.get_text('dict', flags=flags))
                    seconds = perf_counter()-t
                    actual = reading_text(lines)
                    edits = distance(refs[p], actual)
                    rows.append(dict(page=p, seconds=seconds, edits=edits, reference_chars=len(refs[p]),
                                     recognized_chars=len(actual), cer=edits/max(1, len(refs[p]))))
                    print(f'{variant.name} p{p}: {seconds:.2f}s, CER {rows[-1]["cer"]:.2%}', flush=True)
            times = [r['seconds'] for r in rows]
            results[variant.name] = dict(pages=rows, seconds=sum(times), seconds_per_page=mean(times),
                                         median_seconds_per_page=median(times), pages_per_second=1/mean(times),
                                         full_ocr_seconds=mean(times)*len(pdf) if engine else 0.,
                                         cer=sum(r['edits'] for r in rows)/max(1, sum(r['reference_chars'] for r in rows)))
    return dict(backend=backend, device=device, startup_seconds=startup, inputs=results,
                engine=engine.status if engine else None,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                peak_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024)


def laya_throughput(tape, device, threads):
    """Length-stratify actual Laya inputs, not short preselected block windows."""
    from .classify import LAYA_FORMAT, Laya
    from .classify.labels import PROGRAM, UNIVERSITY
    from .university import is_front

    with tape.open() as f:
        all_blocks = [Block(b['page'], b['id'], b['text'], path=tuple(b['path']))
                      for b in map(json.loads, f) if b.get('labels')]
    t = perf_counter()
    model = Laya(device, threads)
    load_seconds = perf_counter()-t
    breakdown = {}
    for front, n, vocabulary in ((True, 16, UNIVERSITY), (False, 48, PROGRAM)):
        ordered = sorted((b for b in all_blocks if is_front(b, True) == front), key=lambda b: len(b.text))
        if len(ordered) < n:
            raise ValueError('Laya throughput calibration needs a full labeled tagged tape')
        blocks = [ordered[(2*i+1)*len(ordered)//(2*n)] for i in range(n)]
        model.predict(blocks[:4], vocabulary)
        t = perf_counter()
        for batch in batched(blocks, 4):
            model.predict(list(batch), vocabulary)
        elapsed = perf_counter()-t
        breakdown['front' if front else 'program'] = dict(seconds=elapsed, blocks=n, blocks_per_second=n/elapsed)
    return dict(device=device, threads=threads, input_format=LAYA_FORMAT, load_seconds=load_seconds,
                throughput=breakdown, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def scan_manifest(source, gold_path=GOLD, splits=('dev', 'held_out')):
    """Use source bookmarks only to select evaluation pages, never as OCR inputs."""
    selected = read_json(gold_path.with_name('sample.json'))
    gold = read_json(gold_path)
    with pymupdf.open(source) as pdf:
        nodes = bookmarks(pdf)
    ids = {n.id: n for n in nodes}
    detail = {'front_matter': [28, 46, 52], 'programs': {}, 'subjects': {}}

    def range_at(i, following):
        node = nodes[i]
        last = next((n.page for n in nodes[i+1:] if following(n)), node.page)
        return set(range(node.page, max(node.page, last)+1))

    for split in splits:
        for program in selected['programs'][split]:
            name, start = program['title'], program['start_page']
            i = next(i for i, n in enumerate(nodes) if n.name == name and n.page == start)
            node = nodes[i]
            body = range_at(i, lambda n: len(n.parents) <= len(node.parents))
            surrounding = set()
            ancestors = [ids[x] for x in node.parents if x in ids]
            # A separately indexed accelerated award can live outside its department.
            for family in nodes:
                if family.name.casefold() == program['family'].casefold() and family != node:
                    ancestors += [ids[x] for x in family.parents if x in ids] + [family]
            for parent in ancestors:
                # Cover each lead-in and the next page where the intro continues;
                # long directories are not college/department overview narrative.
                j = nodes.index(parent)
                intro = range_at(j, lambda n: True)
                surrounding |= {p for p in intro if p <= parent.page+1}
            for annotation in gold['programs'][name]['fields'].values():
                body |= pages(annotation['pages'])
            detail['programs'][name] = dict(body=sorted(body), college_department=sorted(surrounding), split=split)
        for course in selected['courses'][split]:
            code = course['code']
            subject = code.split()[0]
            if subject not in detail['subjects']:
                candidates = [(i, n) for i, n in enumerate(nodes) if n.name.endswith(' - '+subject)
                              and any(ids[x].name == 'Courses of Instruction' for x in n.parents if x in ids)]
                if not candidates:
                    raise ValueError(f'Cannot locate Courses of Instruction subject: {subject}')
                i, node = candidates[0]
                window = range_at(i, lambda n: len(n.parents) <= len(node.parents))
                window.add(next(ids[x].page for x in node.parents if ids[x].name == 'Courses of Instruction'))
                detail['subjects'][subject] = sorted(window)
            detail['subjects'][subject] = sorted(set(detail['subjects'][subject]) | set(course['pages']))
    covered = set(detail['front_matter'])
    for p in detail['programs'].values():
        covered.update(p['body'])
        covered.update(p['college_department'])
    detail['classifier_pages'] = sorted(covered)
    detail['classifier_page_spec'] = ','.join(map(str, detail['classifier_pages']))
    for ps in detail['subjects'].values():
        covered.update(ps)
    detail['pages'] = sorted(covered)
    detail['page_spec'] = ','.join(map(str, detail['pages']))
    return detail


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='command', required=True)
    ocr = modes.add_parser('ocr')
    ocr.add_argument('source', type=Path)
    ocr.add_argument('inputs', type=Path, nargs='+')
    ocr.add_argument('--pages', default=DEV_OCR_PAGES)
    ocr.add_argument('--backend', choices=('native', 'tesseract', 'rapidocr'), required=True)
    ocr.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ocr.add_argument('--out', type=Path, required=True)
    manifest = modes.add_parser('manifest')
    manifest.add_argument('--source', type=Path, default=ROOT/'data/Auburn Catalog 2022-2023.pdf')
    manifest.add_argument('--out', type=Path, required=True)
    throughput = modes.add_parser('laya-throughput')
    throughput.add_argument('tape', type=Path)
    throughput.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    throughput.add_argument('--threads', type=int, default=4)
    throughput.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'ocr':
        result = sample(args.source, args.inputs, args.pages, args.backend, args.device)
    elif args.command == 'manifest':
        result = scan_manifest(args.source)
    else:
        result = laya_throughput(args.tape, args.device, args.threads)
    args.out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
