"""Resolve course references in program-owned curriculum rows and lists."""
from collections import Counter, defaultdict
from itertools import groupby
import re

from ..courses import COURSE_CODE, normalize_code
from ..model import Row, page_spans
from ..programs import TOTAL, set_totals

NUMBER = re.compile(r'^\s*(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*$')
TOTAL_START = re.compile(r'^\s*(?:Total(?: Required)? (?:Hours|Credits)|Credit Hours(?: Required)?|Total)\s*:?\s*$', re.I)
RULE = re.compile(r'^\s*(?:select|choose|complete|take|at least|minimum|up to|either|one of|any)\b', re.I)
FOOTNOTE = re.compile(r'^\s*(?:\d+\n|\d+\s+|[*†‡]+\s*)\D')
YEAR = re.compile(r'^(?:Freshman|Sophomore|Junior|Senior|[A-Za-z]+ Year|Year [1-9])$', re.I)
TERM = re.compile(r'^(?:Fall|Spring|Summer|Winter)(?: (?:Semester|Term))?$', re.I)
HEAD = re.compile(r'^(?:Code|Title|Credits?|Hours?|Course(?: Code| Title)?|Units)$', re.I)
LIST = re.compile(r'^\s*(?:[•*\-]\s*)?'+COURSE_CODE.pattern)
ALTERNATIVE = re.compile(r'\b(?:or|either)\b|\s/\s', re.I)
SHORTHAND = re.compile(r'\b(?:or|and)\s+(\d{3,4}[A-Z]?)\b', re.I)


def split_plan(cells, terms):
    """A marked row can contain several terms, including empty term cells."""
    if len(terms) <= 1 or TOTAL.search('\n'.join(b.text for b in cells)):
        return [(None, cells)]
    groups = defaultdict(list)
    for cell in cells:
        term = next((t for t in reversed(terms) if cell.x >= t.x-.5), terms[0])
        groups[term].append(cell)
    return list(groups.items())


def links(program, courses):
    p = program
    row = program.row
    order = Counter()
    previous = defaultdict(dict)
    rows, all_items, totals, footnotes = [], [], [], []
    # Keep separate printed paths/bundles even when a course appears twice.
    for _, iterator in groupby(p.direct, key=lambda b: (b.page, b.row) if b.kind == 'cell' and b.row else (b.page, b.id)):
        cells = list(iterator)
        a = cells[0]
        if a.kind in {'heading', 'artifact', 'course'}:
            continue
        table = a.table
        state = previous[table]
        texts = [b.text.strip() for b in cells]
        if not any(texts):
            continue
        if table and len(cells) == 1 and YEAR.fullmatch(texts[0]):
            state['year'] = a
            state.pop('terms', None)
            continue
        if table and (terms := [b for b in cells if TERM.fullmatch(b.text.strip())]):
            state['terms'] = terms
            continue
        if table and all(HEAD.fullmatch(t) for t in texts):
            continue
        if table and len(texts) == 1 and not (COURSE_CODE.search(texts[0]) or NUMBER.fullmatch(texts[0])
                                               or RULE.match(texts[0]) or TOTAL.search(texts[0])
                                               or FOOTNOTE.match(texts[0])):
            state['heading'] = a
            continue
        if not table and not (LIST.match(a.text) or TOTAL.search(a.text) or RULE.match(a.text)
                              or a.kind == 'note' or FOOTNOTE.match(a.text)):
            continue
        terms = state.get('terms', [])
        for term, items in split_plan(cells, terms):
            itemtext = '\n'.join(b.text for b in items)
            if not itemtext.strip() or all(NUMBER.fullmatch(b.text) for b in items):
                continue
            refs = [(normalize_code(m[0]), b.span(*m.span())) for b in items
                    for m in COURSE_CODE.finditer(b.text)]
            existing = {code for code, _ in refs}
            if len(existing) == 1:
                first = refs[0][0].split()[0]
                for b in items:
                    for m in SHORTHAND.finditer(b.text):
                        code = f'{first} {m[1]}'
                        if code in courses and code not in existing:
                            refs.append((code, b.span(*m.span(1))))
                            existing.add(code)
            rule = RULE.match(itemtext) is not None
            footnote = (a.kind == 'note' or not table and FOOTNOTE.match(a.text) and not refs
                        or table and len(items) == 2 and re.fullmatch(r'\d{1,2}|[*†‡]+', items[0].text.strip())
                        and not NUMBER.fullmatch(items[1].text))
            if footnote:
                footnotes.extend(b.span() for b in items)
            spans = [b.span() for b in items]
            all_items.extend(spans)
            if TOTAL.search(itemtext):
                # A synthetic numeric search tape only; emitted evidence uses physical cell offsets.
                totals.append((items, itemtext))
            if not (refs or footnote or table or rule):
                continue
            hblocks = [p.title]
            if state.get('heading'):
                hblocks.append(state['heading'])
            if state.get('year'):
                hblocks.append(state['year'])
            if term:
                hblocks.append(term)
            # Untagged course lists use the real local heading id when available.
            if not table and a.scope and a.scope != p.scope:
                nested = next((b for b in p.direct if b.kind == 'heading' and b.scope == a.scope), None)
                if nested:
                    hblocks.append(nested)
            group = ':'.join([table or 'list'] + [b.id for b in hblocks])
            gid = f'{row.id}:group:{group}'
            item_id = f'{gid}:{items[0].id}'
            order[gid] += 1
            credit = NUMBER.fullmatch(items[-1].text) if len(items) > 1 else None
            for j, (code, source) in enumerate(refs or [('', None)], 1):
                child = Row(f'{item_id}:{j}')
                child.inherit(row, 'school_year_id', 'degree_year_id', 'degree_id')
                child.put('link_row_type', 'course_membership' if code else 'requirement_only', *spans)
                child.put('requirement_item_id', item_id)
                child.put('requirement_group_year_id', gid)
                child.put('requirement_group_id', group)
                child.put('requirement_item_order', order[gid], *spans)
                child.put('requirement_group_path_raw', [b.text for b in hblocks], *(b.span() for b in hblocks))
                child.raw('requirement_heading_raw', hblocks[-1].span())
                child.raw('requirement_group_name', hblocks[-1].span())
                child.raw('requirement_item_raw', *spans, sep='\t')
                child.put('requirement_pdf_pages', page_spans(spans), *spans)
                child.put('requirement_source_block_ids', [s.block.id for s in spans], *spans)
                basis = ('course_list_or_rule' if not table else
                         'tagged_curriculum_row' if a.structure_route in ('tags', '') else 'inferred_curriculum_row')
                child.put('group_link_basis', basis, *spans)
                if code:
                    child.put('course_reference_pdf_pages', [source.block.page], source)
                    child.put('course_reference_source_block_ids', [source.block.id], source)
                    if code in courses:
                        child.put('course_year_id', courses[code].id, source)
                        child.put('course_id', courses[code].values['course_id'], source)
                        child.put('group_link_resolution_status', 'resolved', source)
                    else:
                        child.put('group_link_resolution_status', 'course_not_extracted', source)
                    if credit and len(existing) == 1 and not rule:
                        child.put('course_requirement_credits_min', credit[1], items[-1].span(*credit.span(1)))
                        k = 2 if credit[2] else 1
                        child.put('course_requirement_credits_max', credit[k], items[-1].span(*credit.span(k)))
                        if k == 1:
                            child.put('group_course_credits_counted', credit[1], items[-1].span(*credit.span(1)))
                if rule or not refs and not footnote:
                    child.raw('requirement_rule_raw', *spans, sep='\t')
                if footnote:
                    child.raw('requirement_footnote_raw', *spans)
                if len(existing) > 1 and ALTERNATIVE.search(itemtext):
                    child.raw('alternative_path_rule_raw', *spans, sep='\t')
                if term:
                    child.raw('recommended_term_label', term.span())
                if 'year' in state:
                    y = state['year']
                    number = {'freshman': 1, 'sophomore': 2, 'junior': 3, 'senior': 4}.get(y.text.strip().lower())
                    child.put('recommended_academic_year', number, y.span())
                rows.append(child)
    if all_items:
        row.raw('program_requirements_raw', *all_items, sep='\n')
    if footnotes:
        row.raw('program_requirements_footnotes_raw', *footnotes)
    printed = []
    for items, text in totals:
        if m := TOTAL.search(text):
            # Locate each amount in its original cell, not a synthetic span.
            offsets = []
            n = 0
            for b in items:
                offsets.append((n, n+len(b.text), b))
                n += len(b.text)+1
            values = []
            for j in (1, 2 if m[2] else 1):
                a, z = m.span(j)
                values.append(next((m[j], b.span(a-lo, z-lo)) for lo, hi, b in offsets if lo <= a < z <= hi))
            printed.append(values)
    if printed:
        lo, ls = min((v[0] for v in printed), key=lambda v: float(v[0]))
        hi, hs = max((v[1] for v in printed), key=lambda v: float(v[0]))
        row.put('total_required_credits_min', lo, ls)
        row.put('total_required_credits_max', hi, hs)
    else:
        prose = [s.block for key in ('program_curriculum_structure_raw', 'program_graduation_requirements_raw')
                 for s in row.evidence.get(key, ())]
        set_totals(row, (), prose)
    return rows
