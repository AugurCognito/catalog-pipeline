from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Node:
    id: str
    name: str
    page: int
    y: float
    parents: tuple[str, ...]

    @property
    def scope(self):
        return self.parents + (self.id,)


def bookmarks(doc):
    stack, result = [], []
    for i, (level, name, page, dest) in enumerate(doc.get_toc(simple=False)):
        stack = stack[:level-1]
        point = dest.get('to')
        node = Node(f'o{i+1}', name.strip(), page, float(point.y) if point else 0., tuple(stack))
        stack.append(node.id)
        if page > 0:
            result.append(node)
    return result


def parse_pages(spec, count):
    if not spec:
        return range(1, count+1)
    result = set()
    for part in spec.split(','):
        first, _, last = part.partition('-')
        lo, hi = int(first), int(last or first)
        if not 1 <= lo <= hi <= count:
            raise ValueError(f'invalid page range {part!r}; PDF has {count} pages')
        result.update(range(lo, hi+1))
    return sorted(result)
