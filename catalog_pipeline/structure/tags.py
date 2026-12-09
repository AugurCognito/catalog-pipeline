"""Index PDF tags by (physical page, MCID), then locate marked text by its origin."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import re

import pikepdf
import pymupdf


@dataclass(frozen=True, slots=True)
class Tag:
    table: str = ''
    row: str = ''
    cell: str = ''
    heading: int = 0
    note: str = ''


def read_tags(path, pages, tagged_pages=None):
    index, count = defaultdict(dict), Counter()
    with pikepdf.open(path) as doc:
        root = doc.Root.get('/StructTreeRoot')
        if root is None:
            return index, count
        numbers = {p.obj.objgen: i for i, p in enumerate(doc.pages, 1)}
        wanted = set(pages)
        roles = root.get('/RoleMap', {})
        stack = [(root.get('/K'), 0, Tag())]
        seen = set()
        seq = 0
        while stack:
            item, page, tag = stack.pop()
            if isinstance(item, int):
                if page in wanted:
                    if tagged_pages is not None:
                        tagged_pages.add(page)
                    if tag != Tag():
                        index[page][item] = tag
            elif isinstance(item, pikepdf.Array):
                stack.extend((v, page, tag) for v in reversed(item))
            elif isinstance(item, pikepdf.Dictionary):
                if item.is_indirect:
                    if item.objgen in seen:
                        continue
                    seen.add(item.objgen)
                pg = item.get('/Pg')
                if pg is not None:
                    page = numbers.get(pg.objgen, page)
                if (mcid := item.get('/MCID')) is not None and page in wanted:
                    if tagged_pages is not None:
                        tagged_pages.add(page)
                    if tag != Tag():
                        index[page][int(mcid)] = tag
                if t := item.get('/S'):
                    role = str(roles.get(str(t), t)).lstrip('/')
                    count[role] += 1
                    seq += 1
                    if role == 'Table':
                        tag = replace(tag, table=f't{seq}', row='', cell='')
                    elif role == 'TR':
                        tag = replace(tag, row=f'r{seq}', cell='')
                    elif role in ('TH', 'TD'):
                        tag = replace(tag, cell=f'{role.lower()}{seq}')
                    elif re.fullmatch(r'H[1-6]', role):
                        tag = replace(tag, heading=int(role[1]))
                    elif role == 'Note':
                        tag = replace(tag, note=f'n{seq}')
                if (child := item.get('/K')) is not None:
                    stack.append((child, page, tag))
    return index, count


NUM = rb'[-+]?(?:\d+\.?\d*|\.\d+)'
OPS = re.compile(rb'(?m)(?:^(?P<stack>[qQ])\s*$|/MCID\s+(?P<mcid>\d+)'
                 rb'|^(?P<mark>EMC|BMC|BDC)\s*$|(?P<matrix>' + rb'[ \t]+'.join([NUM]*6)
                 + rb')[ \t]+(?P<op>Tm|cm)(?=[ \t\r\n]))')


def origins(page, tags):
    """Read ordinary marked content from the page stream (not Form XObjects)."""
    if not tags:
        return {}
    mat = pymupdf.Matrix(1, 1)
    world = page.transformation_matrix
    graphics, marks = [], []
    pending = None
    result = {}
    for m in OPS.finditer(page.read_contents()):
        if m['stack'] == b'q':
            graphics.append(mat)
        elif m['stack'] == b'Q':
            if graphics:
                mat = graphics.pop()
        elif m['mcid'] is not None:
            pending = tags.get(int(m['mcid']))
        elif m['mark'] in (b'BDC', b'BMC'):
            marks.append(pending)
            pending = None
        elif m['mark'] == b'EMC':
            if marks:
                marks.pop()
        elif m['op'] == b'cm':
            mat = pymupdf.Matrix(*map(float, m['matrix'].split())) * mat
        elif m['op'] == b'Tm' and marks and marks[-1]:
            x, y = map(float, m['matrix'].split()[-2:])
            p = pymupdf.Point(x, y) * mat * world
            result[round(p.x, 1), round(p.y, 1)] = marks[-1]
    return result


def from_origin(index, origin):
    x, y = (round(c, 1) for c in origin)
    return index.get((x, y)) or index.get((round(x-.1, 1), y)) or index.get((round(x+.1, 1), y))
