"""Layout structure from native PDF lines or geometrically equivalent OCR lines."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import re
from statistics import median

from ..courses import CENSUS, HEADS
from . import Atom

BBox = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    bbox: BBox


@dataclass(frozen=True, slots=True)
class Line:
    text: str
    bbox: BBox
    size: float | None = None
    bold: bool = False
    block: int | str | None = None
    words: tuple[Word, ...] = ()
    spans: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class PageLines:
    page: int
    width: float
    height: float
    lines: list[Line]


def _text_blocks(blocks):
    for block in blocks:
        if block.get('type') == 0:
            yield block
        elif children := block.get('children') or block.get('blocks'):
            yield from _text_blocks(children)


def lines_from_dict(page_dict, words=()):
    """Convert a PyMuPDF dict; optionally retain geometry from get_text('words')."""
    by_line = {}
    for x0, y0, x1, y1, text, block, line, _ in words:
        by_line.setdefault((block, line), []).append(Word(text, (x0, y0, x1, y1)))
    lines = []
    for b in _text_blocks(page_dict['blocks']):
        for li, line in enumerate(b['lines']):
            spans = line['spans']
            text = ''.join(s['text'] for s in spans)
            if not text.strip():
                continue
            usable = [s for s in spans if s['text'].strip()]
            largest = max(usable, key=lambda s: len(s['text'].strip()))
            lines.append(Line(text, tuple(line['bbox']), largest['size'], bool(largest['flags'] & 16),
                              b['number'], tuple(by_line.get((b['number'], li), ())),
                              tuple(Word(s['text'], tuple(s['bbox'])) for s in spans)))
    return lines


_PAGENUM = re.compile(r'^(?:page\s+)?(\d{1,5})(?:\s+(?:of|/)\s+\d{1,5})?$', re.I)
_FUSED_PAGENUM = re.compile(r'^(\d{1,5})\s+[^\W\d_]|[^\W\d_]\S*\s+(\d{1,5})$')
_RUNNING_TOKEN = re.compile(r'\d+')
_NUMBERED = re.compile(r'^(\d+(?:\.\d+)*)([.)]?)\s+([A-Z].*)$')
_DIRECTORY = re.compile(r'(?:\(p\.\s*\d+\)|\.{3,}\s*\d+)$', re.I)
_SECTION = re.compile(r'^(?:undergraduate|graduate(?: school)?|undergraduate (?:studies|programs)|'
                      r'academic programs|degree programs|programs of study|courses of instruction|'
                      r'course descriptions|table of contents|index|accelerated .+\(abm\) programs)$', re.I)
_COLLEGE = re.compile(r'\b(?:college of|faculty of)\b', re.I)
_SCHOOL = re.compile(r'^(?:school|division|department) of\b', re.I)
_AWARD = re.compile(r'\b(?:Ph\.?D\.?|EdD|EdS|DNP|DVM|PharmD|M[A-Z][A-Za-z]{0,3}|B[A-Z][A-Za-z]{0,3}|'
                    r'ABM|minor|certificate|option|concentration|track|major)\b')
_PROGRAM = re.compile(r'^(?:curriculum (?:in|for)|major in|bachelor of|master of|doctor of)\b|'
                      r'\b(?:minor|certificate|option|concentration|track|major)\)?\s*$', re.I)
_LOCAL = re.compile(r'\b(?:requirements?|admissions?|policies|electives|prerequisites|outcomes)\b', re.I)
_CREDIT = re.compile(r'\d{1,2}(?:\.\d+)?(?:\s*[-–—]\s*\d{1,2}(?:\.\d+)?)?')
_CREDIT_HEAD = re.compile(r'(?:Credit(?: Hours?|s)?|Hours?|Units?)', re.I)
_CODE_HEAD = re.compile(r'(?:Code|Course(?: Code| Number)?)', re.I)
_TITLE_HEAD = re.compile(r'(?:Title|Course (?:Title|Name|Description))', re.I)
_TERM = re.compile(r'(?:Fall|Spring|Summer|Winter)(?: (?:Semester|Term))?', re.I)
_YEAR = re.compile(r'(?:Freshman|Sophomore|Junior|Senior|[A-Z][a-z]+ Year|Year [1-9])', re.I)
_TOTAL = re.compile(r'^(?:Total(?: Required)? (?:Hours|Credits)|Credit Hours(?: Required)?|Total)(?:\s*:\s*\d.*)?$', re.I)
_RULE = re.compile(r'^(?:select|choose|complete|take|at least|minimum|up to|either|one of|any)\b', re.I)
_NOTE = re.compile(r'^(?:notes?\s*:|[*†‡]+\s+)', re.I)
_LINK = re.compile(r'https?\s*:|\bwww\.[a-z0-9]', re.I)
_CELLCODE = re.compile(r'^(?:[•*†‡-]\s*)?' + CENSUS.pattern.removeprefix(r'^\s*'))


def _height(line):
    return max(line.bbox[3] - line.bbox[1], 1.)


def _size(line):
    return line.size or _height(line)


def _mode(lines, *, sizes=False):
    counts = Counter()
    for line in lines:
        raw = _size(line) if sizes else _height(line)
        # OCR boxes vary even on the same type size; use coarser bins for those.
        key = round(raw, 1) if sizes and line.size else round(raw)
        counts[key] += min(len(line.text.strip()), 120)
    return counts.most_common(1)[0][0] if counts else 10.


def _edge(line, height):
    if line.bbox[1] < .08 * height:
        return 'top', line.bbox[1] / height
    if line.bbox[1] > .935 * height:
        return 'bottom', (height - line.bbox[3]) / height
    return None


def running_matter(pages):
    """Return (physical page, zero-based line index) keys for recurrent margin marks."""
    pages = list(pages)
    marks, seen, numbers, edges = set(), defaultdict(list), defaultdict(list), {}
    for p in pages:
        mids = sorted(l.bbox[1] for l in p.lines if not _edge(l, p.height))
        for i, line in enumerate(p.lines):
            edge = _edge(line, p.height)
            text = line.text.strip()
            if not edge or not text or len(text) > 130:
                continue
            side, y = edge
            if mids and ((mids[0]-line.bbox[3] if side == 'top' else line.bbox[1]-mids[-1])
                         < .85*_height(line)):
                continue
            key = p.page, i
            signature = _RUNNING_TOKEN.sub('#', ' '.join(text.casefold().split()))
            seen[(side, signature)].append((p.page, i, y))
            edges[key] = (side, y, line)
            if m := _PAGENUM.fullmatch(text):
                # A page number is isolated at a conventional margin position.
                x0, _, x1, _ = line.bbox
                if (x0 < .12*p.width or x1 > .88*p.width or abs((x0+x1)/2 - p.width/2) < .08*p.width
                        or text.casefold().startswith('page')):
                    numbers[(side, int(m[1])-p.page)].append((p.page, i, y))
            elif line.size is None and (m := _FUSED_PAGENUM.search(text)):
                # OCR can recognize a page counter and its running title as one line.
                # Require the isolated outermost word box as geometric corroboration.
                word = (line.words[0] if m[1] else line.words[-1]) if line.words else None
                number = m[1] or m[2]
                if word and word.text == number and (word.bbox[0] < .12*p.width or word.bbox[2] > .88*p.width):
                    numbers[(side, int(number)-p.page)].append((p.page, i, y))
    threshold = 2 if len(pages) <= 4 else 3
    for (_, signature), occurrences in seen.items():
        if signature in {'#', '#. #'} or len(occurrences) < threshold:
            continue
        ordered = sorted(occurrences, key=lambda item: item[2])
        lo = 0
        by_page = Counter()
        for hi, (page, idx, y) in enumerate(ordered):
            by_page[page] += 1
            while y - ordered[lo][2] > .012:
                prior = ordered[lo][0]
                by_page[prior] -= 1
                if not by_page[prior]:
                    del by_page[prior]
                lo += 1
            if len(by_page) >= threshold:
                marks.add((page, idx))
                # Look ahead independently when deciding earlier rows of this band.
                if len(by_page) == threshold:
                    marks.update((a, b) for a, b, _ in ordered[lo:hi+1])
    by_page = defaultdict(lambda: defaultdict(list))
    for (side, delta), occurrences in numbers.items():
        if len({p for p, _, _ in occurrences}) >= threshold or delta == 0:
            for page, idx, y in occurrences:
                marks.add((page, idx))
                # Learn neighboring variable text only from a recurrent band.
                if len(occurrences) >= threshold:
                    by_page[page][side].append((y, _height(edges[page, idx][2])))
    for key, (side, y, line) in edges.items():
        if not line.bold and any(abs(y-a) <= .009 and _height(line) < 1.28*h
                                 for a, h in by_page[key[0]][side]):
            marks.add(key)
    return marks


@dataclass(frozen=True, slots=True)
class _Part:
    line: int
    start: int
    text: str
    bbox: BBox

    @property
    def clean(self):
        return self.text.strip()


def _box(boxes):
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _parts(idx, line, unit):
    text = line.text
    whole = _Part(idx, 0, text, line.bbox)
    if not line.words and len(line.spans) < 2 or any(p.match(text) for p in HEADS):
        return [whole]
    geometry = []
    cursor = 0
    # PyMuPDF can fuse adjacent cells, even with a normal inter-word space.
    # Use the original text slices, not a rewritten concatenation of OCR words.
    for word in line.words or line.spans:
        if not word.text.strip():
            continue
        at = text.find(word.text, cursor)
        if at < 0:
            return [whole]
        geometry.append((at, at + len(word.text), word))
        cursor = at + len(word.text)
    if not geometry or text[:geometry[0][0]].strip() or text[geometry[-1][1]:].strip():
        return [whole]
    positive = [b[2].bbox[0] - a[2].bbox[2] for a, b in zip(geometry, geometry[1:])
                if 0 < b[2].bbox[0] - a[2].bbox[2] < unit * .65]
    gap = max(unit*.72, 3 * median(positive) if positive else 0)
    result, begin = [], 0
    for i, (a, b) in enumerate(zip(geometry, geometry[1:]), 1):
        # Spaces already within adjacent spans can be geometric (PDF) or inferred (OCR).
        space = text[a[1]:b[0]]
        if space.strip():
            continue
        left, right = text[geometry[begin][0]:a[1]].strip(), text[b[0]:].strip()
        term = bool(_CREDIT_HEAD.fullmatch(left) and _TERM.match(right.split(' ', 1)[0]))
        number = (_CREDIT.fullmatch(left) and (begin > 0 or bool(_CELLCODE.match(right)) or bool(line.spans)))
        trailing = (i == len(geometry)-1 and _CREDIT.fullmatch(right) and _CELLCODE.match(left)
                    and b[2].bbox[0] - a[2].bbox[2] > unit*.28)
        if b[2].bbox[0] - a[2].bbox[2] > gap or space and (term or number or trailing):
            offset = geometry[begin][0] if begin else 0
            result.append(_Part(idx, offset, text[offset:a[1]],
                                _box(item[2].bbox for item in geometry[begin:i])))
            begin = i
    if not result:
        return [whole]
    offset = geometry[begin][0]
    result.append(_Part(idx, offset, text[offset:], _box(item[2].bbox for item in geometry[begin:])))
    return result


def _deskew_for_rows(page, indices):
    """Put OCR word baselines in a common frame when many lines agree on a tilt."""
    slopes = []
    for i in indices:
        line = page.lines[i]
        if line.size is not None or len(line.words) < 6:
            continue
        left, right = line.words[:3], line.words[-3:]
        dx = median(w.bbox[0] for w in right) - median(w.bbox[0] for w in left)
        if dx >= .28*page.width:
            slopes.append((median(w.bbox[3] for w in right) - median(w.bbox[3] for w in left))/dx)
    if len(slopes) < 4:
        return page
    tilt = median(slopes)
    if not .004 <= abs(tilt) <= .04 or median(abs(s-tilt) for s in slopes) > .007:
        return page

    def shift(box):
        x0, y0, x1, y1 = box
        dy = ((x0+x1)/2-page.width/2)*tilt
        return x0, y0-dy, x1, y1-dy

    # Retain the caller's physical boxes. Only the temporary ordering frame shifts.
    return replace(page, lines=[replace(l, bbox=shift(l.bbox),
                                       words=tuple(replace(w, bbox=shift(w.bbox)) for w in l.words))
                                if l.size is None else l for l in page.lines])


def _visual_rows(page, indices, unit):
    # Bottom of baseline boxes is stable for native superscripts; OCR bottoms
    # are also more stable than tops for lines containing a mix of capitals.
    rows = []
    by_block = defaultdict(list)
    for i in indices:
        if page.lines[i].block is not None:
            by_block[page.lines[i].block].append(i)
    baseline = {i: page.lines[i].bbox[3] for i in indices}
    for i in indices:
        line = page.lines[i]
        if (line.block is None or _height(line) > .87*unit
                or not re.fullmatch(r'\d{1,2}|[*†‡]+', line.text.strip())):
            continue
        mates = [page.lines[j] for j in by_block[line.block] if j != i
                 and 0 < page.lines[j].bbox[0]-line.bbox[2] < 3*unit
                 and abs(page.lines[j].bbox[1]-line.bbox[1]) <= .45*unit
                 and page.lines[j].text.strip() and page.lines[j].text.strip()[0].isalpha()]
        if mates:
            baseline[i] = min(mates, key=lambda l: abs(l.bbox[1]-line.bbox[1])).bbox[3]
    for i in sorted(indices, key=lambda idx: (baseline[idx], page.lines[idx].bbox[0], idx)):
        y = baseline[i]
        if not rows or y-rows[-1][0] > .43*unit:
            rows.append((y, []))
        rows[-1][1].append(i)
    return [sorted(row, key=lambda i: page.lines[i].bbox[0]) for _, row in rows]


def _role(text):
    if _SECTION.fullmatch(text):
        return 'section'
    if _COLLEGE.search(text) and len(text.split()) <= 11 and not _LINK.search(text):
        return 'college'
    if _SCHOOL.match(text) and len(text.split()) <= 12:
        return 'school'
    if not (_LOCAL.search(text) or re.match(r'(?:first|second|junior|senior) year\b', text, re.I)) and (
            _PROGRAM.search(text) or _AWARD.search(text)):
        return 'program'
    return ''


def _heading(line, text, body, isolated):
    if (not 1 <= len(text.split()) <= 29 or len(text) > 230 or _CELLCODE.match(text) or _NOTE.match(text)
            or _DIRECTORY.search(text) or _LINK.search(text) or _CREDIT.fullmatch(text) or _YEAR.fullmatch(text)
            or _TERM.fullmatch(text) or _TOTAL.fullmatch(text) or _RULE.match(text)
            or not any(c.isalpha() for c in text)):
        return False
    ratio = _size(line)/body
    numbered = _NUMBERED.match(text)
    if text[-1] in '.!?;' and not (ratio >= 1.16 and line.bold):
        return False
    role = _role(text)
    prominence = 1.20 if line.size else 1.28 if role or len(text.split()) <= 9 else 1.58
    if ratio >= prominence or ratio >= 1.11 and line.bold:
        return True
    if not isolated or not (line.bold or not line.size):
        return False
    return bool((line.bold and len(text.split()) <= 8 and not text.endswith(','))
                or (numbered and numbered[2] and ratio >= .9)
                or (role and ratio >= .97 and (line.bold or len(text.split()) <= 14)))


def _level(line, text, body):
    role = _role(text)
    ratio = _size(line)/body
    if role == 'section':
        return 10
    if role == 'college':
        return 20
    if role == 'school':
        return 30
    if num := _NUMBERED.match(text):
        if num[2] or '.' in num[1]:
            return 10 + 10*num[1].count('.')
    if role == 'program':
        # Catalogs often use the same display font for a family of awards and
        # for the following award pages. Only explicit lists open a family.
        if re.search(r'[—–]', text) and len(set(_AWARD.findall(text))) >= 2 and ',' in text:
            return 35
        return 50 if ratio < 1.43 and (line.size or '(' in text) else 40
    if ratio >= 2.25:
        return 10
    if ratio >= 1.95:
        return 20
    if ratio >= 1.58:
        return 40
    if ratio >= 1.31:
        return 50
    if ratio >= 1.12:
        return 60
    return 70


@dataclass(slots=True)
class _Band:
    indices: list[int]
    parts: list[_Part]
    y: float
    bottom: float
    kind: str
    anchors: tuple[tuple[str, float], ...]


def _band(page, indices, body, unit, isolated):
    lines = [page.lines[i] for i in indices]
    parts = sorted((part for i in indices for part in _parts(i, page.lines[i], unit)), key=lambda p: p.bbox[0])
    texts = [p.clean for p in parts]
    y = min(l.bbox[1] for l in lines)
    bottom = max(l.bbox[3] for l in lines)
    codes = [p for p in parts if _CELLCODE.match(p.clean)]
    credits = [p for p in parts if _CREDIT.fullmatch(p.clean)]
    terms = [p for p in parts if _TERM.fullmatch(p.clean)]
    credit_heads = [p for p in parts if _CREDIT_HEAD.fullmatch(p.clean)]
    code_head = any(_CODE_HEAD.fullmatch(t) for t in texts)
    title_head = any(_TITLE_HEAD.fullmatch(t) for t in texts)
    header = credit_heads and (terms or code_head or title_head) or code_head and title_head
    total = _TOTAL.fullmatch(texts[0])
    anchors = tuple([('credit', p.bbox[2]) for p in credits] + [('code', p.bbox[0]) for p in codes])
    # A superscript or separated ordinal and a prose sentence form a footnote, not a credit column.
    prefixed_note = bool(len(texts) == 2 and credits and parts[0] is credits[0]
                         and (lines[0].block is not None and len(lines) == 2 and lines[0].block == lines[-1].block
                              or _size(lines[0]) < .85*body)
                         and parts[-1].bbox[0]-parts[0].bbox[2] < 3*unit and not codes)
    if _NOTE.match(texts[0]) or prefixed_note:
        kind = 'note'
    elif any(any(p.match(l.text) for p in HEADS) for l in lines):
        kind = 'plain'
    elif header:
        kind = 'header'
    elif total:
        kind = 'total'
    elif _YEAR.fullmatch(texts[0]) and len(texts) == 1:
        kind = 'group'
    elif len(parts) > 1 and codes and (credits or any(CENSUS.fullmatch(p.clean) for p in codes)
                                      and any(p not in codes and re.search(r'[^\W\d_]', p.clean) for p in parts)):
        kind = 'data'
    elif len(parts) > len(credits) > 0 and (credits[-1] is parts[-1] or len(parts) >= 3) and all(
            len(t.split()) <= 18 for t in texts):
        kind = 'credit'
    elif len(lines) == 1 and _heading(lines[0], lines[0].text.strip(), body, isolated):
        # Bold body-sized section labels can be the internal heading of a table.
        local_group = _LOCAL.search(texts[0]) and _size(lines[0])/body <= 1.4
        kind = 'heading' if not local_group and (_role(texts[0]) or _size(lines[0])/body >= 1.11) else 'group'
    elif (len(texts) == 1 and (_RULE.match(texts[0]) or lines[0].bold or len(texts[0].split()) <= 7)
          or all(re.match(r'^\*?group\s+[A-Z0-9]\b', t, re.I) for t in texts)):
        kind = 'group'
    elif len(parts) == len(credits):
        kind = 'group'
    else:
        kind = 'plain'
    return _Band(indices, parts, y, bottom, kind, anchors)


def _agree(left, right, tolerance):
    return any(k == other and abs(x-pos) <= tolerance for k, x in left for other, pos in right)


def _wrapped(band, prior, page, unit):
    """A short baseline inside a source table row is a cell continuation, not a new row."""
    if band.kind not in {'plain', 'group'} or not prior or prior.kind not in {'data', 'credit'}:
        return False
    if band.bottom-prior.bottom > 1.22*unit or len(band.parts) > 2:
        return False
    if any(_CELLCODE.match(p.clean) or _CREDIT.fullmatch(p.clean) or _YEAR.fullmatch(p.clean)
           or page.lines[p.line].bold for p in band.parts):
        return False
    return all(any(page.lines[p.line].block is not None and page.lines[p.line].block == page.lines[q.line].block
                   and abs(p.bbox[0]-q.bbox[0]) <= .75*unit for q in prior.parts) for p in band.parts)


def _table_regions(page, bands, unit):
    """Find contiguous regions with a printed header or repeated code/credit alignment."""
    chunks, chunk, wraps = [], [], {}
    for i, band in enumerate(bands):
        prior = bands[i-1] if i else None
        if chunk and _wrapped(band, bands[chunk[-1]], page, unit):
            wraps[i] = chunk[-1]
            continue
        if (band.kind in {'heading', 'note', 'plain'} or prior and band.y-prior.bottom > 1.45*unit):
            if chunk:
                chunks.append(chunk)
                chunk = []
        if band.kind not in {'heading', 'note', 'plain'}:
            chunk.append(i)
        if band.kind == 'total' and chunk:
            chunks.append(chunk)
            chunk = []
    if chunk:
        chunks.append(chunk)
    for chunk in chunks:
        header = [i for i in chunk if bands[i].kind == 'header']
        data = [i for i in chunk if bands[i].kind == 'data']
        credits = [i for i in chunk if bands[i].kind == 'credit']
        if not (header and (data or credits) or len(data) and any(
                _agree(bands[i].anchors, bands[j].anchors, .65*unit)
                for i in data for j in data + credits if i != j)):
            continue
        active = header + data + credits
        first, last = min(active), max(active)
        # Leading table section labels and trailing totals carry group/credit evidence.
        while first-1 in chunk and bands[first-1].kind == 'group':
            group = bands[first-1]
            if (group.parts[0].bbox[0] <= bands[first].parts[0].bbox[0]+.35*unit
                    and (any(page.lines[i].bold for i in group.indices)
                         or all(_YEAR.fullmatch(p.clean) for p in group.parts))):
                first -= 1
            else:
                break
        if last+1 in chunk and bands[last+1].kind == 'total':
            last += 1
        yield [i for i in chunk if first <= i <= last], wraps


@dataclass(slots=True)
class LayoutState:
    """Optional carry across adjacent pages, used only for table continuity."""
    page: int = 0
    table: str = ''
    anchors: tuple[tuple[str, float], ...] = ()


def _layout_table(page, bands, region, wraps, table, unit):
    for k in region:
        band = bands[k]
        texts = [[p.text] for p in band.parts]
        for i, parent in wraps.items():
            if k != parent:
                continue
            for piece in bands[i].parts:
                index = min(range(len(band.parts)), key=lambda j: abs(band.parts[j].bbox[0]-piece.bbox[0]))
                texts[index].append(piece.text)
        row = f'p{page.page:04d}:r{band.indices[0]}'
        for p, text in zip(band.parts, texts):
            yield Atom(f'p{page.page:04d}:l{p.line}' + (f'.c{p.start}' if p.start else ''),
                       '\n'.join(text), p.bbox[1], p.bbox[0], kind='cell', table=table, row=row)


def _isolated(page, index, unit, indices):
    line = page.lines[index]
    return (all(other == index or not (line.bbox[1]-.37*unit < page.lines[other].bbox[3] < line.bbox[1]+.38*unit)
                or page.lines[other].bbox[2] <= line.bbox[0] or page.lines[other].bbox[0] >= line.bbox[2]
                for other in indices))


def _gutter(page, indices, unit):
    """Only reorder when there are sustained, nonoverlapping prose columns."""
    lines = [page.lines[i] for i in indices]
    width = page.width
    candidates = Counter(round(l.bbox[0] / unit) for l in lines
                         if .46*width < l.bbox[0] < .67*width and l.bbox[2]-l.bbox[0] > .18*width)
    if not candidates:
        return None
    gutter, count = candidates.most_common(1)[0]
    boundary = (gutter-.7)*unit
    left = [l for l in lines if l.bbox[0] < .25*width and l.bbox[2] <= boundary
            and l.bbox[2]-l.bbox[0] > .16*width]
    right = [l for l in lines if l.bbox[0] >= boundary and l.bbox[2]-l.bbox[0] > .16*width]
    crossing = [l for l in lines if l.bbox[0] < boundary < l.bbox[2]]
    if (count >= 3 and len(left) >= 3 and len(crossing)*2 < min(len(left), len(right))
            and min(l.bbox[1] for l in left) < max(l.bbox[3] for l in right)
            and min(l.bbox[1] for l in right) < max(l.bbox[3] for l in left)):
        return boundary
    return None


def _ordered(page, units, gutter):
    """Units with table rows or spanning text separate left/right column runs."""
    if gutter is None:
        yield from units
        return
    left, right = [], []
    for idx, values in units:
        if idx is None or page.lines[idx].bbox[0] < gutter < page.lines[idx].bbox[2]:
            yield from left
            yield from right
            yield idx, values
            left, right = [], []
        elif page.lines[idx].bbox[0] < gutter:
            left.append((idx, values))
        else:
            right.append((idx, values))
    yield from left
    yield from right


def _ordinary(page, units, body, unit, heads):
    lines = page.lines
    stage = []
    kind = 'text'

    def flush():
        i, line = stage[0]
        text = '\n'.join(l.text for _, l in stage)
        chosen = 'course' if kind == 'text' and any(p.match(text) for p in HEADS) else kind
        level = _level(line, ' '.join(text.split()), body) if chosen == 'heading' else 0
        return Atom(f'p{page.page:04d}:l{i}', text, line.bbox[1], line.bbox[0], level, chosen)

    for i, values in units:
        if i is None:
            if stage:
                yield flush()
                stage = []
            yield from values
            continue
        line = lines[i]
        text = line.text.strip()
        guess = 'heading' if i in heads else 'note' if _NOTE.match(text) else 'text'
        if stage:
            prior = stage[-1][1]
            dy = line.bbox[1]-prior.bbox[3]
            same_block = prior.block == line.block if line.block is not None or prior.block is not None else True
            heading_wrap = (kind == 'heading' and guess == 'heading' and line.block is not None and same_block
                            and abs(_size(prior)-_size(line)) <= (.05 if line.size else .20)*body and len(stage) < 3
                            and (not _role(text) or prior.text.rstrip().endswith((',', '—', '–', ':')))
                            and not _NUMBERED.match(text))
            if (not same_block or not -.64*unit <= dy <= .58*unit
                    or abs(line.bbox[0]-prior.bbox[0]) > 2.3*unit
                    or guess == 'note' or _CELLCODE.match(text) or text.startswith(('•', '◦'))
                    or not (heading_wrap or kind != 'heading' and guess != 'heading')):
                yield flush()
                stage = []
        if not stage:
            kind = guess
        stage.append((i, line))
    if stage:
        yield flush()


def layout_atoms(page, running, *, state=None):
    """Infer existing Atom records; table/row IDs and block IDs cite source locations.

    Pass the same LayoutState across successive physical pages to recognize a
    continued table. Omit it for page-independent processing. OCR sizes may be
    omitted (box height is used instead); bbox coordinates are in page units.
    """
    physical_lines = page.lines
    active = [i for i, l in enumerate(physical_lines) if l.text.strip() and (page.page, i) not in running]
    page = _deskew_for_rows(page, active)
    lines = page.lines
    basis = [lines[i] for i in active]
    body = _mode(basis, sizes=True)
    unit = _mode(basis)
    visual = _visual_rows(page, active, unit)
    # Isolation only matters for body-sized headings; inspect nearby baselines.
    parts = [_band(page, row, body, unit, _isolated(page, row[0], unit,
                   [i for near in visual[max(0, k-2):k+1] for i in near])) for k, row in enumerate(visual)]
    tables, skip, end_table = {}, set(), None
    for region, wraps in _table_regions(page, parts, unit):
        first, last = parts[region[0]], parts[region[-1]]
        anchors = tuple({(kind, round(x/unit, 1)*unit) for k in region for kind, x in parts[k].anchors})
        table = f'p{page.page:04d}:t{first.indices[0]}'
        if (state and page.page == state.page+1 and state.table and first.y < page.height*.16
                and region[0] <= 1 and _agree(state.anchors, anchors, .6*unit)):
            table = state.table
        tables[region[0]] = list(_layout_table(page, parts, region, wraps, table, unit))
        skip.update(region)
        skip.update(i for i, parent in wraps.items() if parent in region)
        if last.kind != 'total' and last.bottom > page.height*.84 and region[-1] >= len(parts)-3:
            end_table = table, anchors
    if state:
        state.page = page.page
        state.table, state.anchors = end_table or ('', ())
    units = []
    heads = set()
    for k, band in enumerate(parts):
        if k in tables:
            units.append((None, tables[k]))
        if k in skip:
            continue
        if band.kind == 'note':
            note = [lines[i] for i in band.indices]
            if len(note) > 1:
                # The mark and paragraph can be physically separate native lines.
                # Append only the aligned continuation from that same source block.
                for j in range(k+1, len(parts)):
                    other = parts[j]
                    if j in skip or other.kind == 'note' or len(other.indices) != 1:
                        break
                    line = lines[other.indices[0]]
                    prior = note[-1]
                    if (line.block is None or line.block != prior.block or _CELLCODE.match(line.text)
                            or abs(line.bbox[0]-prior.bbox[0]) > .45*unit
                            or line.bbox[1]-prior.bbox[3] > .65*unit):
                        break
                    note.append(line)
                    skip.add(j)
                units.append((None, [Atom(f'p{page.page:04d}:l{band.indices[0]}', '\n'.join(l.text for l in note),
                                          band.y, min(l.bbox[0] for l in note), kind='note')]))
                continue
        nearby = [i for row in visual[max(0, k-2):k+1] for i in row]
        for i in band.indices:
            if (band.kind not in {'header', 'note', 'total'}
                    and _heading(lines[i], lines[i].text.strip(), body, _isolated(page, i, unit, nearby))):
                heads.add(i)
            units.append((i, []))
    gutter = _gutter(page, [i for i, _ in units if i is not None and i not in heads], unit)
    content = _ordinary(page, _ordered(page, units, gutter), body, unit, heads)
    marks = sorted((i for i, l in enumerate(lines) if l.text.strip() and (page.page, i) in running),
                   key=lambda i: (lines[i].bbox[1], lines[i].bbox[0]))
    for i in marks:
        l = physical_lines[i]
        if l.bbox[1] < page.height/2:
            yield Atom(f'p{page.page:04d}:l{i}', l.text, l.bbox[1], l.bbox[0], kind='artifact')
    yield from content
    for i in marks:
        l = physical_lines[i]
        if l.bbox[1] >= page.height/2:
            yield Atom(f'p{page.page:04d}:l{i}', l.text, l.bbox[1], l.bbox[0], kind='artifact')

