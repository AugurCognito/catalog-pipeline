from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ('01_university_year', '02_program_year', '03_course_year',
          '04_program_course_requirement_year')


@dataclass(frozen=True, slots=True)
class Block:
    page: int
    id: str
    text: str
    kind: str = 'text'
    path: tuple[str, ...] = ()
    # Structure identity is independent of the rendered heading text.
    scope: tuple[str, ...] = ()
    group: tuple[str, ...] = ()
    table: str = ''
    row: str = ''

    def span(self, start=0, end=None):
        return Span(self, start, len(self.text) if end is None else end)


@dataclass(frozen=True, slots=True)
class Span:
    block: Block
    start: int
    end: int

    @property
    def text(self):
        return self.block.text[self.start:self.end]


@dataclass(slots=True)
class Row:
    id: str
    values: dict = field(default_factory=dict)
    evidence: dict[str, list[Span]] = field(default_factory=dict)

    def put(self, key, value, *sources):
        if value is not None and value != '':
            self.values[key] = value
            if sources:
                self.evidence[key] = list(dict.fromkeys(sources))

    def raw(self, key, *sources, sep='\n\n'):
        spans = list(dict.fromkeys(s for s in sources if s.text.strip()))
        self.put(key, sep.join(s.text for s in spans), *spans)

    def append(self, key, span):
        self.raw(key, *self.evidence.get(key, ()), span)

    def inherit(self, other, *keys):
        for key in keys:
            self.put(key, other.values.get(key), *other.evidence.get(key, ()))


def page_spans(spans):
    return list(dict.fromkeys(s.block.page for s in spans))


def matches(pattern, spans):
    """Regex matches in a logical passage, mapped back to original blocks."""
    text = '\n'.join(s.text for s in spans)
    for m in pattern.finditer(text):
        yield m, slice_spans(spans, m.start(), m.end())


def slice_spans(spans, lo, hi):
    result = []
    pos = 0
    for span in spans:
        length = span.end - span.start
        start, end = max(lo - pos, 0), min(hi - pos, length)
        if start < end:
            result.append(Span(span.block, span.start + start, span.start + end))
        pos += length + 1
    return result
PY