"""Extract a page-local text tape, joining outline, tagged cells and headings."""
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
import re
from time import perf_counter

import pymupdf

from ..courses import CENSUS, HEADS
from ..model import Block
from .outline import Node, bookmarks, parse_pages
from .tags import from_origin, origins, read_tags
from .triage import page_record


def norm(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


@dataclass(frozen=True, slots=True)
class Atom:
    id: str
    text: str
    y: float
    x: float
    level: int = 0
    kind: str = 'text'
    table: str = ''
    row: str = ''


def text_blocks(blocks):
    for b in blocks:
        if b.get('type') == 0:
            yield b
        elif 'children' in b:
            yield from text_blocks(b['children'])
        elif 'blocks' in b:
            yield from text_blocks(b['blocks'])


def atoms(page, tag_index, courseleaf):
    flags = (pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_COLLECT_STRUCTURE) & ~pymupdf.TEXT_PRESERVE_IMAGES
    chunks = list(text_blocks(page.get_text('dict', flags=flags)['blocks']))
    location = origins(page, tag_index)
    hist = Counter()
    for b in chunks:
        for line in b['lines']:
            for s in line['spans']:
                hist[round(s['size'], 1)] += len(s['text'])
    body = hist.most_common(1)[0][0] if hist else 10.
    groups = defaultdict(list)
    meta = {}
    for b in chunks:
        for li, line in enumerate(b['lines']):
            for s in line['spans']:
                tag = from_origin(location, s['origin'])
                cell = tag.cell if tag else ''
                key = cell or f'b{b["number"]}'
                groups[key].append((b['number'], li, s))
                if key not in meta or tag and (tag.heading or tag.row or tag.note):
                    meta[key] = tag
    for key, source in groups.items():
        lines = defaultdict(list)
        for number, line, s in source:
            lines[number, line].append(s['text'])
        text = '\n'.join(''.join(parts).rstrip() for parts in lines.values()).strip('\n')
        if not text.strip():
            continue
        y = min(s['bbox'][1] for _, _, s in source)
        level, kind = 0, 'text'
        tag = meta.get(key)
        if tag and tag.cell:
            kind = 'cell'
        elif courseleaf and y < 55:
            kind = 'artifact'
        elif tag and tag.heading:
            level, kind = tag.heading, 'heading'
        elif tag and tag.note:
            kind = 'note'
        elif CENSUS.match(text):
            if any(p.match(text) for p in HEADS):
                kind = 'course'
        elif (len(text) <= 230 and len(lines) <= 3 and all(s['flags'] & 16 for _, _, s in source)
              and min(s['size'] for _, _, s in source) >= body * 1.13):
            size = max(s['size'] for _, _, s in source)
            level, kind = (2 if size >= body*1.7 else 3 if size >= body*1.4 else 4), 'heading'
        x = min(s['bbox'][0] for _, _, s in source)
        yield Atom(f'p{page.number+1:04d}:{key}', text, y, x, level, kind,
                   tag.table if tag else '', tag.row if tag else '')


def prepare_ocr(path, doc, targets, engine, backend, workers, checkpoint_info):
    from .ocr import parallel_pages

    store = nullcontext()
    if checkpoint_info is not None:
        from .ocr_checkpoint import checkpoint

        checkpoint_path, digest = checkpoint_info
        store = checkpoint(checkpoint_path, digest, engine.status)
    t = perf_counter()
    geometric = {}
    with store as cache:
        if cache is not None:
            for p in targets:
                if (found := cache.read(p)) is not None:
                    geometric[p] = found
        cached = len(geometric)
        if cached:
            print(f'  Restored OCR geometry for {cached}/{len(targets)} pages from checkpoint', flush=True)
        missing = [p for p in targets if p not in geometric]
        recognized = (parallel_pages(path, missing, backend, workers) if workers > 1 and missing
                      else (engine.page_lines(doc[p-1]) for p in missing))
        for i, result in enumerate(recognized, cached+1):
            if cache is not None:
                cache.write(result)
            geometric[result.page] = result
            if i % 50 == 0 or i == len(targets):
                print(f'  OCR {i}/{len(targets)} pages', flush=True)
    return geometric, cached, perf_counter()-t


def extract(path, page_spec=None, structure='auto', ocr_backend='tesseract', ocr_device='cpu', ocr_workers=1,
            checkpoint_info=None):
    from .layout import LayoutState, PageLines, layout_atoms, lines_from_dict, running_matter

    blocks = []
    with pymupdf.open(path) as doc:
        pages = parse_pages(page_spec, len(doc))
        tagged_pages = set()
        tags, inventory = read_tags(path, pages, tagged_pages)
        records = {p: page_record(doc[p-1], p in tagged_pages, structure) for p in pages}
        route_counts = Counter(r['route'] for r in records.values())
        outline = bookmarks(doc) if route_counts['tags'] else []
        courseleaf = 'courseleaf' in doc.metadata.get('creator', '').casefold()
        metadata = dict(doc.metadata)
        geometric = {}
        ocr_seconds = ocr_load_seconds = 0.
        ocr_cached_pages = 0
        engine = None
        if route_counts['ocr']:
            from .ocr import make_ocr_engine

            t = perf_counter()
            engine = make_ocr_engine(ocr_backend, ocr_device)
            ocr_load_seconds = perf_counter()-t
            targets = [p for p, record in records.items() if record['route'] == 'ocr']
            geometric, ocr_cached_pages, ocr_seconds = prepare_ocr(path, doc, targets, engine, ocr_backend,
                                                                    ocr_workers, checkpoint_info)
        native_flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        for number, record in records.items():
            if record['route'] == 'layout':
                textpage = doc[number-1].get_textpage(flags=native_flags)
                d = textpage.extractDICT()
                geometric[number] = PageLines(number, d['width'], d['height'], lines_from_dict(d, textpage.extractWORDS()))
        running = running_matter(geometric[p] for p in pages if p in geometric)
        nodes = {n.id: n for n in outline}
        by_page = defaultdict(list)
        unique = {}
        for n in outline:
            unique.setdefault((n.page, round(n.y, 1), norm(n.name)), n)
        queue = sorted(unique.values(), key=lambda n: (n.page, n.y, len(n.parents)))
        for n in queue:
            by_page[n.page].append(n)
        cursor, current, locals_, inferred = 0, (), [], []
        previous_route = None
        layout_state = LayoutState()
        table_scope, pages_without_text = {}, []
        for page in pages:
            tagged = records[page]['route'] == 'tags'
            if not tagged and previous_route == 'tags':
                bridge = current + tuple(n for _, n in locals_)
                inferred = [(level*10, node) for level, node in enumerate(bridge, 1)]
            previous_route = records[page]['route']
            by_name = defaultdict(list)
            if tagged:
                for n in by_page[page]:
                    by_name[norm(n.name)].append(n)
                lines = list(atoms(doc[page-1], tags.get(page, {}), courseleaf))
            else:
                lines = list(layout_atoms(geometric[page], running, state=layout_state))
            if not lines:
                pages_without_text.append(page)
            previous_table = ''
            for a in lines:
                same = by_name.get(norm(a.text), ()) if a.kind not in ('artifact', 'cell') else ()
                match = min(same, key=lambda n: abs(n.y-a.y)) if same else None
                if match and abs(match.y-a.y) > 65:
                    match = None
                # Bookmark destinations may sit below the top of their printed heading.
                while tagged and cursor < len(queue) and ((queue[cursor].page, queue[cursor].y) <= (page, a.y + 2)
                      or match is not None and queue[cursor] == match):
                    current = queue[cursor].scope
                    locals_ = []
                    cursor += 1
                kind = a.kind
                if not tagged:
                    if kind == 'heading':
                        while inferred and inferred[-1][0] >= a.level:
                            inferred.pop()
                        node = Node(a.id, a.text, page, a.y, tuple(n for _, n in inferred))
                        nodes[node.id] = node
                        inferred.append((a.level, a.id))
                elif match:
                    current, locals_, kind = match.scope, [], 'heading'
                elif kind == 'heading':
                    while locals_ and locals_[-1][0] >= a.level:
                        locals_.pop()
                    node = Node(a.id, a.text, page, a.y, current + tuple(n for _, n in locals_))
                    nodes[node.id] = node
                    locals_.append((a.level, a.id))
                scope = (current + tuple(n for _, n in locals_) if tagged else
                         tuple(n for _, n in inferred))
                if a.table and a.kind == 'cell':
                    if a.table != previous_table:
                        # A table can resume on a later page; chart scope remains that of its first row.
                        table_scope.setdefault(a.table, scope)
                    scope = table_scope[a.table]
                    previous_table = a.table
                elif kind not in {'artifact', 'note'}:
                    previous_table = ''
                path_names = tuple(nodes[x].name for x in scope if x in nodes)
                blocks.append(Block(page, a.id, a.text, kind, path_names, scope, a.table, a.row, a.x,
                                    records[page]['route']))
        layout_pages = set(geometric)
        stats = dict(pdf_pages=len(doc), pages_read=len(pages), outline_headings=len(outline), tags=dict(inventory),
                     pages_without_text=pages_without_text,
                     tag_cells=sum(b.kind == 'cell' and b.page not in layout_pages for b in blocks),
                     layout_cells=sum(b.kind == 'cell' and b.page in layout_pages for b in blocks),
                     courseleaf=courseleaf and bool(outline) and not layout_pages, structure_mode=structure,
                     document_route=next(iter(route_counts)) if len(route_counts) == 1 else 'mixed',
                     document_has_tags=doc.xref_get_key(doc.pdf_catalog(), 'StructTreeRoot')[0] != 'null',
                     route_counts=dict(route_counts),
                     page_routes=list(records.values()), ocr_seconds=ocr_seconds, ocr_load_seconds=ocr_load_seconds,
                     ocr_cached_pages=ocr_cached_pages,
                     ocr_backend=ocr_backend if engine else None, ocr_device=ocr_device if engine else None,
                     ocr_engine=(engine.status | {'pages_processed': route_counts['ocr'], 'workers': ocr_workers}
                                 if engine else None))
    return blocks, nodes, metadata, stats
