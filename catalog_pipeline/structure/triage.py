"""Route a page using PDF content, never the filename or creator metadata."""
from dataclasses import asdict, dataclass
import re
import unicodedata

CID = re.compile(r'\(cid:\s*\d+\)', re.I)
ROUTES = ('auto', 'tags', 'layout', 'ocr')


@dataclass(frozen=True, slots=True)
class Signals:
    characters: int
    image_share: float
    replacements: int
    cid_tokens: int
    private_use: int
    page_tags: bool

    @property
    def garbled_share(self):
        return (self.replacements + self.cid_tokens + self.private_use) / max(self.characters, 1)


def signals(text, image_share, page_tags):
    text, cid_tokens = CID.subn('', text)
    return Signals(sum(not ch.isspace() for ch in text) + cid_tokens, image_share,
                   text.count('\ufffd'), cid_tokens,
                   sum(unicodedata.category(ch) == 'Co' for ch in text), page_tags)


def route(s, force='auto'):
    if force not in ROUTES:
        raise ValueError(f'Unknown structure route: {force}')
    if force != 'auto':
        return force, 'forced'
    if not s.characters:
        return 'ocr', 'no_text'
    if s.garbled_share >= .15:
        return 'ocr', 'garbled_text'
    if s.image_share >= .65 and s.characters < 40:
        return 'ocr', 'image_with_sparse_text'
    if s.page_tags:
        return 'tags', 'usable_tagged_text'
    return 'layout', 'usable_untagged_text'


def image_coverage(page_box, boxes):
    """Union of clipped image rectangles; overlapping tiles count only once."""
    left, top, right, bottom = page_box
    if right <= left or bottom <= top:
        return 0.
    clipped = [(max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)) for x0, y0, x1, y1 in boxes]
    clipped = [(x0, y0, x1, y1) for x0, y0, x1, y1 in clipped if x0 < x1 and y0 < y1]
    edges = sorted({x for x0, _, x1, _ in clipped for x in (x0, x1)})
    area = 0.
    for a, b in zip(edges, edges[1:]):
        end = top
        for lo, hi in sorted((y0, y1) for x0, y0, x1, y1 in clipped if x0 < b and x1 > a):
            area += (b-a) * max(0., hi-max(lo, end))
            end = max(end, hi)
    return area / ((right-left)*(bottom-top))


def page_record(page, tagged, force):
    import pymupdf

    flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
    text = page.get_text('text', flags=flags)
    box = page.rect * page.derotation_matrix
    s = signals(text, image_coverage(box, (i['bbox'] for i in page.get_image_info())), tagged)
    selected, reason = route(s, force)
    return dict(page=page.number+1, route=selected, reason=reason,
                **asdict(s), garbled_share=s.garbled_share)
