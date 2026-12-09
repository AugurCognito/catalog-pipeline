"""Deterministic course entries and a deliberately broader candidate-head census."""
import re
from collections import Counter

from ..model import Row, page_spans, slice_spans

CODE = r'[A-Z]{2,5}[ \t\n]+(?:\d{3,4}[A-Z]?|\d[A-Z]{1,2}\d{1,2})'
COURSE_CODE = re.compile(rf'(?<![\w-]){CODE}\b')
CENSUS = re.compile(rf'^\s*(?P<code>{CODE})\b(?=\s|[.:]|$)', re.M)
NUM = r'(?:\d+(?:\.\d+)?|\.\d+)'
BOUNDS = rf'(?P<low>{NUM})(?:\s*[-–—]\s*(?P<high>{NUM}))?'
HEADS = tuple(re.compile(p) for p in (
    rf'^\s*(?P<code>{CODE})\s+(?P<title>[^\n]{{2,210}}?(?:\n[^\n]{{1,110}}?)?)\s*\(\s*{BOUNDS}\s*\)(?=\s|\.|$)',
    rf'^\s*(?P<code>{CODE})\.\s*(?P<title>[^\n]+?)\.\s*{BOUNDS}\s+(?:[Cc]redits?|[Hh]ours?)\b\.?',
    rf'^\s*(?P<code>{CODE}):\s*(?P<title>[^\n]+?)\s*\n\s*(?:Semester Hours|Credits?|Credit Hours):\s*{BOUNDS}\b\.?',
))
CONTACT = re.compile(rf'(?P<kind>LEC|LAB|SEM|STU|CLN|FLD|PRA|INT|IND|DSL|LLB|ACT|RSC|AAB(?:/IND)?)\.\s*(?:(?P<value>{NUM})\.)?\s*')
CONTACT_FIELDS = dict(LEC='lecture_contact_hours', LAB='lab_contact_hours', SEM='seminar_contact_hours',
                      STU='studio_contact_hours', CLN='clinical_contact_hours', FLD='fieldwork_contact_hours',
                      PRA='practicum_contact_hours', INT='internship_contact_hours', IND='independent_study_hours')
REQUISITE = re.compile(r'(?:Pr\.,?|Prerequisites?:|Co-?requisites?:|Co-?req\.|Cr\.)(?=\s|\()', re.I)
GRADING = re.compile(r'SU\.(?=\s|$)')
RESTRICTION = re.compile(r'(?i)(?:Departmental approval|Instructor(?:’s|\'s)? permission|Permission of instructor)\.(?=\s|$)')
SENTENCE = re.compile(r'(?<!\d)\.(?=\s|$)|(?<=\d)\.(?=\s+(?:[A-Z][a-z]|\()|\s*$)')
REPEAT = re.compile(r'\b(?:may be repeated|repeatable|can be repeated|may repeat)\b', re.I)
REPEAT_MAX = re.compile(rf'\bmaximum of ({NUM}) (?:credit )?hours\b', re.I)


def normalize_code(value):
    return ' '.join(value.split())


def parse_entry(spans, school_id, patterns=HEADS):
    text = '\n'.join(s.text for s in spans)
    m = next((match for p in patterns if (match := p.match(text))), None)
    if not m:
        return None
    code = normalize_code(m['code'])
    row = Row(f'{school_id}:course:{code.replace(" ", "-")}')
    row.put('course_year_id', row.id)
    row.put('course_id', code.replace(' ', '-'), *slice_spans(spans, *m.span('code')))
    row.put('course_id_origin', 'local_code')
    row.put('school_year_id', school_id)
    row.put('course_code_raw', m['code'], *slice_spans(spans, *m.span('code')))
    row.put('subject_prefix', code.split()[0], *slice_spans(spans, *m.span('code')))
    row.put('course_number', code.split()[1], *slice_spans(spans, *m.span('code')))
    row.put('course_title_raw', m['title'], *slice_spans(spans, *m.span('title')))
    row.put('credits_min', m['low'], *slice_spans(spans, *m.span('low')))
    bound = 'high' if m['high'] else 'low'
    row.put('credits_max', m[bound], *slice_spans(spans, *m.span(bound)))
    row.raw('course_entry_raw', *spans, sep='\n')
    row.put('course_pdf_pages', page_spans(spans), *spans)
    row.put('course_source_block_ids', list(dict.fromkeys(s.block.id for s in spans)), *spans)
    pos = re.compile(r'[.\s]*').match(text, m.end()).end()
    formats = []
    while c := CONTACT.match(text, pos):
        formats.extend(slice_spans(spans, c.start(), c.end('kind')+1))
        field = CONTACT_FIELDS.get(c['kind'])
        if field and c['value'] is not None:
            row.put(field, c['value'], *slice_spans(spans, *c.span('value')))
        pos = c.end()
    row.raw('course_format_raw', *formats, sep=' ')
    if g := GRADING.match(text, pos):
        row.raw('grading_basis_raw', *slice_spans(spans, *g.span()))
        pos = re.compile(r'\s*').match(text, g.end()).end()
    while r := REQUISITE.match(text, pos):
        # Auburn rules are period-terminated; avoid splitting familiar abbreviations.
        finish = len(text)
        balance = 0
        for i, char in enumerate(text[r.end():], r.end()):
            balance += (char == '(') - (char == ')')
            if char == '.' and balance <= 0 and (i + 1 == len(text) or text[i+1].isspace()):
                if not re.search(r'\b(?:e\.g|i\.e|min|Dr|St)\Z', text[max(0, i-5):i], re.I):
                    finish = i + 1
                    break
        field = 'corequisites_raw' if r[0].lower().startswith(('co', 'cr')) else 'prerequisites_raw'
        row.raw(field, *row.evidence.get(field, ()), *slice_spans(spans, r.start(), finish), sep='\n')
        pos = re.compile(r'\s*').match(text, finish).end()
    if r := RESTRICTION.match(text, pos):
        row.raw('restrictions_raw', *slice_spans(spans, *r.span()))
        pos = re.compile(r'\s*').match(text, r.end()).end()
    tail = text[pos:]
    if tail.strip():
        row.raw('course_description_raw', *slice_spans(spans, pos, len(text.rstrip())), sep='\n')
    if r := REPEAT.search(tail):
        start = tail.rfind('. ', 0, r.start()) + 2 if '. ' in tail[:r.start()] else 0
        end = SENTENCE.search(tail, r.end())
        end = end.end() if end else len(tail)
        row.raw('repeatability_raw', *slice_spans(spans, pos + start, pos + end), sep='\n')
        row.put('repeatable_flag', True, *row.evidence.get('repeatability_raw', ()))
        if limit := REPEAT_MAX.search(tail, r.start(), end):
            row.put('maximum_repeat_credits', limit[1], *slice_spans(spans, pos+limit.start(1), pos+limit.end(1)))
    return row


def parse_courses(blocks, school_id, patterns=HEADS):
    entries = {}
    census, successes, central, central_success = Counter(), Counter(), Counter(), Counter()
    unmatched = []
    buffer = []

    def official_section(block):
        return any('courses of instruction' in p.casefold() or p.casefold() == 'course descriptions'
                   for p in block.path)

    def count(span, code):
        official = official_section(span.block)
        census[code] += 1
        if official:
            central[code] += 1
        return official

    def miss(span, code):
        unmatched.append({'code': code, 'page': span.block.page, 'block_id': span.block.id})

    def flush():
        if not buffer:
            return
        text = buffer[0].text
        code = normalize_code(CENSUS.match(text)['code'])
        official = count(buffer[0], code)
        row = parse_entry(buffer, school_id, patterns)
        if row:
            successes[code] += 1
            if official:
                central_success[code] += 1
            rank = (official, len(row.values.get('course_description_raw', '')))
            if code not in entries or rank > entries[code][0]:
                entries[code] = rank, row
        else:
            miss(buffer[0], code)
        buffer.clear()

    for b in blocks:
        if b.kind in {'heading', 'cell', 'artifact'}:
            flush()
            continue
        found = []
        for hit in CENSUS.finditer(b.text):
            if hit.start() and not any(p.match(b.text[hit.start():]) for p in patterns):
                # A course-code reference wrapped to the start of a visual line
                # belongs to its existing paragraph, not a new course entry.
                span = b.span(*hit.span('code'))
                code = normalize_code(hit['code'])
                count(span, code)
                miss(span, code)
            else:
                found.append(hit)
        if not found:
            if buffer and b.kind == 'text' and b.scope == buffer[0].block.scope:
                first, last = buffer[0].block, buffer[-1].block
                if b.page - last.page <= 1 and official_section(first):
                    buffer.append(b.span())
                    continue
                if b.page == last.page:
                    partial = parse_entry(buffer, school_id, patterns)
                    if not partial or 'course_description_raw' not in partial.values:
                        # A later credits line, wrapped head, or the first description paragraph.
                        buffer.append(b.span())
                        continue
            flush()
            continue
        if found[0].start() and buffer:
            buffer.append(b.span(0, found[0].start()))
        for i, hit in enumerate(found):
            flush()
            buffer.append(b.span(hit.start(), found[i + 1].start() if i+1 < len(found) else len(b.text)))
    flush()
    report = dict(candidate_heads=sum(census.values()), parsed_heads=sum(successes.values()),
                  candidate_distinct=len(census), parsed_distinct=len(entries),
                  official_heads=sum(central.values()), official_parsed_heads=sum(central_success.values()),
                  official_distinct=len(central), official_parsed_distinct=len(central_success),
                  unmatched=unmatched)
    return {code: x[1] for code, x in sorted(entries.items())}, report
