"""Institution metadata and front-matter labels."""
import re

from ..classify.labels import UNIVERSITY
from ..model import Row
from ..programs import program_section, eligible

YEAR = re.compile(r'\b(20\d{2})\s*[-–—/]\s*(20\d{2})\b')
NAME = re.compile(r'\b([A-Z][\w&.\'-]*(?:\s+[A-Z][\w&.\'-]*){0,5}\s+(?:University|College|Institute))\b')
PUBLICATION = re.compile(r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) 20\d{2}\b')
SLUG = re.compile(r'[^a-z0-9]+')
SEMESTER = re.compile(r'\bsemester(?: credit)? hours?\b', re.I)
FRONT = re.compile(r'\b(?:catalog home|vision and mission|general information|academic calendar|policies|'
                   r'academic regulations|graduation requirements|general education|core curriculum)\b', re.I)
EXCLUDE = re.compile(r'\b(?:undergraduate majors|undergraduate minors|course descriptions|courses of instruction|index)\b', re.I)


def is_front(b, courseleaf):
    if program_section(b) or any(EXCLUDE.search(p) for p in b.path):
        return False
    if b.path:
        return any(FRONT.search(p) for p in b.path) or (not courseleaf and b.page <= 30)
    return not courseleaf and b.page <= 30


def identity(blocks, metadata, document_id):
    front = [b for b in blocks if b.kind != 'artifact' and b.text and b.page <= 180]
    title = metadata.get('title', '').strip()
    institution = next(((b, m) for b in front if title and re.fullmatch(r'.*(University|College|Institute).*', title)
                        if (m := re.search(r'(?<!\w)'+re.escape(title)+r'(?!\w)', b.text))), None)
    institution = institution or next(((b, m) for b in front if (m := NAME.search(b.text))), None)
    year = next(((b, m) for b in front if 'calendar' in b.text.casefold() and (m := YEAR.search(b.text))), None)
    year = year or next(((b, m) for b in front[:100] if (m := YEAR.search(b.text))), None)
    name = institution[1][0] if institution else ''
    school_id = SLUG.sub('-', name.lower()).strip('-') if name else f'local-{document_id[:12]}'
    years = f'{year[1][1]}-{year[1][2]}' if year else ''
    r = Row(f'{school_id}:{years or document_id[:12]}')
    r.put('school_year_id', r.id)
    r.put('school_id', school_id)
    r.put('school_id_origin', 'local')
    r.put('source_document_id', document_id)
    if institution:
        b, m = institution
        r.raw('school_name_raw', b.span(*m.span()))
    if year:
        b, m = year
        r.put('catalog_year', years, b.span(*m.span()))
        r.put('catalog_start_year', m[1], b.span(*m.span(1)))
        r.put('catalog_end_year', m[2], b.span(*m.span(2)))
        r.put('catalog_edition_verified', True, b.span(*m.span()))
    for b in front:
        if (m := re.search(r'(?im)^.*(?:Catalog|Bulletin)\s*(?:[–—-]\s*Volume \d+.*)?$', b.text)) and ('Catalog Home' in b.path or b.page <= 2):
            r.raw('catalog_title_raw', b.span(*m.span()))
            if d := PUBLICATION.search(m[0]):
                r.raw('catalog_publication_date', b.span(m.start()+d.start(), m.start()+d.end()))
            break
    for b in front:
        if m := SEMESTER.search(b.text):
            r.put('academic_calendar_system', 'semester', b.span(*m.span()))
            r.put('catalog_credit_unit', 'semester credit', b.span(*m.span()))
            break
    return r


def candidates(blocks, courseleaf):
    return [b for b in blocks if is_front(b, courseleaf) and eligible(b)]


ANCHORS = {
    'credit_hour_policy_raw': {'credit hour policy', 'definition of a credit hour'},
    'course_numbering_policy_raw': {'course numbering system', 'course numbering'},
    'catalog_rights_policy_raw': {'curriculum model change', 'graduate curriculum model change', 'catalog rights'},
    'university_core_requirements_raw': {'core curriculum and general education outcomes', 'core curriculum requirements'},
    'university_graduation_requirements_raw': {"bachelor's degree requirements", 'graduation requirements'},
}


def materialize(row, blocks, labels):
    by_field = {}
    for b in blocks:
        if b.kind == 'artifact':
            continue
        fields = set(labels.get(b.id, ()))
        paths = {x.casefold().strip() for x in b.path}
        # Exact heading is stronger scope evidence than a model classification.
        if 'mission' in paths and 'vision and mission' in paths and b.kind == 'text':
            fields.add('university_mission_raw')
        for field, headings in ANCHORS.items():
            if paths & headings:
                fields.add(field)
        if ('course numbering' in paths and b.kind == 'text'
                and re.search(r'\b(?:denote|represent)\b.{0,75}\bsemester credit\b', b.text, re.I | re.S)):
            fields.add('credit_hour_policy_raw')
        for f in fields & (UNIVERSITY.keys() - {'other'}):
            by_field.setdefault(f, []).append(b.span())
    for key, spans in by_field.items():
        row.raw(key, *spans)
