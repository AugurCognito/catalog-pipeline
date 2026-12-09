"""Find credential scopes, then materialize classified narrative without rewriting it."""
from collections import defaultdict
from dataclasses import dataclass
import re

from ..classify.labels import DESCRIPTIONS, FIELDS
from ..courses import COURSE_CODE
from ..model import Block, Row, page_spans
from ..structure import norm

COLLEGE = re.compile(r'\b(?:College of|School of)\b', re.I)
SECTION = re.compile(r'^(?:undergraduate|graduate(?: school)?|academic programs|degree programs|programs of study)$', re.I)
DIRECTORY = re.compile(r'\(p\.\s*(\d+)\)', re.I)
CREDENTIAL = re.compile(r'\b(?:Graduate Certificates?|Undergraduate Certificate|Grad Cert|Certificate|Ph\.?D\.?|EdD|EdS|DNP|DVM|PharmD|'
                        r'MAcc|MAg|MAq|MAM|MAT|MBA|MBC|MCE|MCD|MCS|MEd|MEM|MFA|MID|MISE|MLA|MNR|MPA|MPH|MSN|MSW|MSEd|'
                        r'MA|MS|MSIS|AuD|BBSE|BFA|BA|BS|BSBA|BDes|BLA|BArch|BMus|BSE|BSN|BIS|ABM|Minor|Major)\b')
EXPLICIT = re.compile(r'\b(?:minor|(?:graduate )?certificate|option|concentration|track|major)\b|'
                      r'^(?:curriculum\b|bachelor of|master of|doctor of)', re.I)
STOP = re.compile(r'^(?:majors?|(?:graduate )?minor(?:s| programs)?|(?:graduate |undergraduate )?certificates?|'
                  r'program degree|graduate programs|departments|curriculum|curriculum model|programs?|academics|'
                  r'courses|requirements|college core|admissions?)[:\s]*$', re.I)
NOT_PROGRAM = re.compile(r'\b(?:requirements|policies|advising|transfer|courses|electives|prerequisites|admissions|registration)\b', re.I)
ABM = re.compile(r'\(ABM\) Programs', re.I)
GRADUATE_PROGRAMS = re.compile(r'graduate programs', re.I)
DIRECTORY_HEADING = re.compile(r'^(?:majors|(?:undergraduate |graduate )?minors|graduate programs|departments)$', re.I)
TOTAL = re.compile(r'(?im)\bTotal(?: Required)? (?:Hours|Credits)[:\s]+(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\b')
PROSE_TOTAL = re.compile(r'(?i)\b(?:requires? (?:a minimum of )?|minimum of |total of )(\d+(?:\.\d+)?)'
                         r'(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s+(?:semester |credit )?(?:hours|credits)\b')
YEARS = re.compile(r'(?i)\b(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)'
                   r'(?:\s*[-–]\s*(\d+(?:\.\d+)?))?[- ]years?\b')
WORD_NUMBERS = dict(zip('one two three four five six seven eight nine ten'.split(), range(1, 11)))


@dataclass(slots=True)
class Program:
    row: Row
    title: Block
    scope: tuple[str, ...]
    award: str
    direct: list[Block]
    shared: list[tuple[Block, str]]


def awards(text):
    # Avoid accidental interior matches ("MA" is also a state abbreviation).
    if re.search(r'\bminor\b', text, re.I):
        return ['Minor']
    return list(dict.fromkeys('Graduate Certificate' if x in ('Graduate Certificates', 'Grad Cert') else x
                              for x in CREDENTIAL.findall(text) if x != 'Major'))


def program_section(block):
    return any(SECTION.fullmatch(x.strip()) or ABM.search(x) for x in block.path[:3])


def program_kind(title, award):
    if award == 'Minor' or re.search(r'\bminor\b', title, re.I):
        return 'minor'
    if 'certificate' in (title+' '+award).casefold():
        return 'certificate'
    if re.search(r'\b(?:option|concentration|track)\b', title, re.I):
        return 'concentration'
    return 'degree'


def discover(blocks, school_id, courseleaf=False):
    heads = {b.scope: b for b in blocks if b.kind == 'heading' and b.scope}
    refs = defaultdict(set)
    for b in blocks:
        # Program-index evidence points to the printed catalog page. For other layouts,
        # page labels may differ from the PDF page numbers; explicit headings still work.
        if any(('major' in x.casefold() or 'minor' in x.casefold()) for x in b.path) and not program_section(b):
            for m in DIRECTORY.finditer(b.text):
                line = b.text[:m.start()]
                ref = norm(re.sub(r'^\s*[^\w]+', '', line))
                if ref:
                    refs[int(m[1])].add(ref)
    candidates = {}
    by_scope = defaultdict(list)
    for b in blocks:
        by_scope[b.scope].append(b)
    has_cells = {b.scope for b in blocks if b.kind == 'cell' and COURSE_CODE.search(b.text)}
    for scope, b in heads.items():
        title = ' '.join(b.text.split())
        raw = norm(re.sub(r'^(?:curriculum (?:in|for)|major in)\s+', '', title, flags=re.I))
        referenced = any(raw == name or raw == name+' minor' or raw == name+' major'
                         for name in refs[b.page])
        if ((courseleaf and not program_section(b)) or STOP.fullmatch(title) or COLLEGE.fullmatch(title)
                or len(title) > 230 or DIRECTORY.search(title) or re.search(r'https?\s*:', title, re.I)):
            continue
        if courseleaf and b.path[0] == 'Graduate School' and 'Graduate Programs' not in b.path[1:-1]:
            continue
        if courseleaf and b.path[0] == 'Undergraduate' and any(
                re.fullmatch(r'Graduate Programs', x, re.I) for x in b.path[1:-1]):
            continue
        if not courseleaf and any(re.search(r'\b(?:course descriptions|courses of instruction|index|table of contents)\b', x, re.I) for x in b.path):
            continue
        degree_tokens = awards(title)
        explicit = EXPLICIT.search(title) or degree_tokens
        if NOT_PROGRAM.search(title) and not (referenced or (degree_tokens and '—' in title)):
            continue
        strong = referenced or explicit
        curriculum_leaf = (scope in has_cells and len(scope) >= 3 and not COLLEGE.search(title)
                           and not any(p[:len(scope)] == scope and len(p) > len(scope) for p in has_cells))
        if courseleaf and not scope[-1].startswith('o') and not referenced:
            # Local subheadings describe sections of an indexed program more often
            # than separate awards. Require a curriculum when no outline node exists.
            if not curriculum_leaf or any(DIRECTORY_HEADING.fullmatch(x) for x in b.path[2:-1]):
                continue
            if any(sc in candidates for sc in (scope[:i] for i in range(1, len(scope)))):
                continue
        if strong or curriculum_leaf:
            candidates[scope] = (b, degree_tokens or [''])
    result = []
    for scope, (heading, tokens) in candidates.items():
        title = ' '.join(heading.text.split())
        # A graduate overview listing several awards is a parent, not a combined award.
        child_tokens = {a for child, (_, aa) in candidates.items() if child[:len(scope)] == scope
                        and child != scope for a in aa}
        if len(tokens) > 1 and ',' in title and child_tokens:
            tokens = [a for a in tokens if a not in child_tokens]
            if tokens == ['Graduate Certificate'] and any('Certificate' in a for a in child_tokens):
                tokens = []
        elif tokens == [''] and child_tokens and scope not in has_cells:
            continue
        for i, award in enumerate(tokens, 1):
            degree_id = f'{scope[-1]}-{i}'
            row = Row(f'{school_id}:program:{degree_id}')
            row.put('degree_year_id', row.id)
            row.put('degree_id', degree_id)
            row.put('degree_id_origin', 'local_heading')
            row.put('school_year_id', school_id)
            row.raw('degree_title_raw', heading.span())
            row.put('program_record_type', program_kind(title, award), heading.span())
            if award:
                row.put('award_abbreviation' if award not in ('Minor', 'Certificate', 'Graduate Certificate') else 'award_name',
                        award, heading.span())
                row.put('award_source_pdf_pages', [heading.page], heading.span())
                row.put('award_source_block_ids', [heading.id], heading.span())
            raw_title = heading.text
            preface = re.match(r'\s*(?:curriculum\s+(?:in|for)\s+|major\s+in\s+)?', raw_title, re.I)
            lo, hi = preface.end(), len(raw_title.rstrip())
            if split := re.search(r'\s+[—–]\s+', raw_title[lo:]):
                if raw_title[lo:lo+split.start()].strip() in tokens:
                    lo += split.end()
                else:
                    hi = lo+split.start()
            if suffix := re.search(r'\s+(?:Minor|Major|Graduate\s+Certificate|Certificate)$', raw_title[lo:hi], re.I):
                hi = lo+suffix.start()
            option = re.search(r'(?:\(|\s+[—–]\s+)([^()]+(?:Option|Track|Concentration))\)?(?:\s+—\s+[A-Z][A-Za-z.]+)?$',
                               raw_title, re.I)
            if option:
                row.raw('concentration_name_raw', heading.span(*option.span(1)))
                hi = min(hi, len(raw_title[:option.start()].rstrip()))
            if hi > lo and raw_title[lo:hi] not in tokens:
                row.raw('major_name_raw', heading.span(lo, hi))
            col = next((heads[scope[:j]] for j in range(1, len(scope))
                        if scope[:j] in heads and COLLEGE.search(heads[scope[:j]].text)), None)
            if col:
                row.put('degree_college_names', [col.text], col.span())
            if 'Graduate School' in heading.path or any(p.casefold() == 'graduate' for p in heading.path[:-1]):
                row.put('degree_level', 'graduate', heads.get(scope[:1], heading).span())
            if 'Undergraduate' in heading.path[:-1]:
                row.put('degree_level', 'undergraduate', heads.get(scope[:1], heading).span())
            result.append(Program(row, heading, scope, award, [], []))
    direct = defaultdict(list)
    for p in result:
        direct[p.scope].append(p)
    ancestors = defaultdict(list)
    for b in blocks:
        owner = next((b.scope[:i] for i in range(len(b.scope), 0, -1) if b.scope[:i] in direct), ())
        if owner:
            for p in direct[owner]:
                p.direct.append(b)
        else:
            for i in range(1, len(b.scope)+1):
                ancestors[b.scope[:i]].append(b)
    # Outline levels without a heading block on the page (a department bookmark, say)
    # still name their scope through each block's path.
    names = dict((s, h.text) for s, h in heads.items())
    for b in blocks:
        for i in range(min(len(b.scope), len(b.path))):
            names.setdefault(b.scope[:i+1], b.path[i])
    branches = {p.scope[:i] for p in result for i in range(1, len(p.scope)+1)}
    for p in result:
        source_scope = p.scope
        if p.award == 'ABM':
            family = norm(p.row.values.get('major_name_raw', ''))
            counterparts = [s for s, b in heads.items() if family and norm(b.text) == family
                            and b.path[0] == 'Undergraduate' and s not in direct]
            if len(counterparts) == 1:
                s = counterparts[0]
                for b in ancestors[s]:
                    if b.scope == s and b.kind == 'text':
                        p.shared.append((b, 'department'))
                source_scope = s
        levels = {}
        for depth in range(1, len(source_scope)):
            name = names.get(source_scope[:depth], '')
            if not name or SECTION.fullmatch(name) or GRADUATE_PROGRAMS.fullmatch(name.strip()):
                continue
            kind = 'college' if COLLEGE.search(name) else 'department'
            # Aside from college-wide material, only inherit from the immediate family.
            if kind == 'college' or depth >= len(source_scope)-2:
                levels[depth] = kind
        for depth, kind in levels.items():
            scope = source_scope[:depth]
            for b in (*ancestors[scope], *(direct[scope][0].direct if scope in direct else ())):
                if b.kind != 'text' or b.scope[:depth] != scope:
                    continue
                # Text under a sibling branch that leads to other programs belongs to them.
                branch = b.scope[:depth+1]
                if len(b.scope) > depth and branch != source_scope[:depth+1] and branch in branches:
                    continue
                # Text further down this program's own line is inherited at its own level.
                if any(len(b.scope) >= d and b.scope[:d] == source_scope[:d] for d in levels if d > depth):
                    continue
                if b.scope != scope and b.scope in heads and any(
                        exclusive.lower() in b.path[-1].lower() for exclusive in ('courses', 'minor', 'certificate', 'curriculum')):
                    continue
                p.shared.append((b, kind))
        p.shared = list(dict.fromkeys(p.shared))
    return result


def eligible(block):
    return (block.kind in {'text', 'note'} and len(block.text.split()) >= 4
            and not DIRECTORY.search(block.text) and not block.table
            and not any(x.lower() in {'courses', 'courses of instruction'} or x.lower().endswith(' courses')
                        for x in block.path))


def set_totals(row, totals, prose):
    matches = [(m, b) for b in totals for m in TOTAL.finditer(b.text)]
    from_prose = not matches
    if from_prose:
        # Only use a prose total when there is no ambiguous second amount.
        matches = [(m, b) for b in prose for m in PROSE_TOTAL.finditer(b.text)]
        if len({(m[1], m[2]) for m, _ in matches}) > 1:
            return
    if not matches:
        return
    lo, lb = min(matches, key=lambda x: float(x[0][1]))
    hi, hb = max(matches, key=lambda x: float(x[0][2] or x[0][1]))
    row.put('total_required_credits_min', lo[1], lb.span(*lo.span(1)))
    ix = 2 if hi[2] else 1
    if hi[2] or not from_prose or 'minimum' not in hi[0].casefold():
        row.put('total_required_credits_max', hi[ix], hb.span(*hi.span(ix)))


def materialize(program, labels, by_id):
    p, row = program, program.row
    direct = set(b.id for b in p.direct)
    descriptions, fields = defaultdict(list), defaultdict(list)
    for b, scope in [(b, 'program') for b in p.direct] + p.shared:
        for label in sorted(labels.get(b.id, ())):
            if label in DESCRIPTIONS:
                if scope in {'department', 'college'}:
                    # The outline decides college or department; an overview of the whole
                    # major is the one narrower level that inherited text can describe.
                    actual = 'major' if label == 'major_description' and scope == 'department' else scope
                else:
                    actual = ('concentration' if row.values['program_record_type'] == 'concentration' else 'program')
                descriptions[actual].append(b.span())
                if actual != 'program':
                    fields[f'{actual}_description_raw'].append(b.span())
                if actual == 'program' and label == 'major_description':
                    fields['major_description_raw'].append(b.span())
            elif label in FIELDS:
                if b.id not in direct:
                    if scope == 'college' and label not in {'accreditation', 'pedagogy', 'admission_requirements',
                                                            'graduation_requirements'}:
                        continue
                    explicit = awards(b.path[-1]) if b.path else []
                    parent_awards = set(awards(' '.join(b.text.split()[:12])))
                    if p.award and ((len(explicit) == 1 and p.award not in explicit)
                                    or (not explicit and len(parent_awards) == 1 and p.award not in parent_awards)):
                        continue
                for f in FIELDS[label]:
                    fields[f].append(b.span())
                if label == 'experiential_learning' and re.search(r'\b(?:required|must|shall)\b', b.text, re.I):
                    fields['stated_experiential_requirement_raw'].append(b.span())
    for f, spans in fields.items():
        row.raw(f, *spans)
    for scope in ('concentration', 'program', 'department', 'college'):
        if spans := descriptions[scope]:
            row.raw('degree_description_raw', *spans)
            row.put('description_scope', scope, *spans)
            headings = [by_id.get(s.block.scope[-1]) for s in spans if s.block.scope]
            if h := next((h for h in headings if h), None):
                row.raw('description_source_heading_raw', h.span())
            break
    for s in fields.get('stated_duration_raw', ()):
        if m := YEARS.search(s.text):
            lo = WORD_NUMBERS.get(m[1].casefold(), m[1])
            lead = s.text[max(0, m.start()-28):m.start()].casefold().rstrip()
            if not lead.endswith(('within', 'up to', 'at most', 'maximum of', 'no more than')):
                row.put('program_duration_years_min', lo, s.block.span(*m.span(1)))
            if m[2] or not lead.endswith(('at least', 'minimum of', 'no less than')):
                row.put('program_duration_years_max', m[2] or lo, s.block.span(*m.span(2 if m[2] else 1)))
            break
    spans = [p.title.span()] + [b.span() for b in p.direct if b.kind not in {'artifact', 'course'}]
    row.put('degree_pdf_pages', page_spans(spans), *spans)
    row.put('degree_source_block_ids', list(dict.fromkeys(s.block.id for s in spans)), *spans)
    if 'degree_description_raw' in row.values:
        row.put('degree_description_observed', True, *row.evidence['degree_description_raw'])
    if 'program_learning_outcomes_raw' in row.values:
        row.put('degree_learning_outcomes_available', True, *row.evidence['program_learning_outcomes_raw'])
