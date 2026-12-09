import pytest

from . import parse_courses, parse_entry
from ..model import Block


@pytest.mark.parametrize('text,title,lo,hi', [
    ('AERO 2200 AEROSPACE FUNDAMENTALS (2) LEC. 1. LAB. 3. Pr. MATH 1610. Introductory topics.',
     'AEROSPACE FUNDAMENTALS', '2', '2'),
    ('CS 101. Intro. 3 Credits. Computing basics.', 'Intro', '3', '3'),
    ('AH 109: Clinical Foundations\nSemester Hours: 3\nFoundations.', 'Clinical Foundations', '3', '3'),
    ('UNIV 4900 GENERIC EXTERNAL TRANSFER CREDIT (.67-13.34) LEC. 2.',
     'GENERIC EXTERNAL TRANSFER CREDIT', '.67', '13.34'),
])
def test_heads(text, title, lo, hi):
    block = Block(1, 'b1', text)
    row = parse_entry([block.span()], 'university')
    assert row.values['course_title_raw'] == title
    assert (row.values['credits_min'], row.values['credits_max']) == (lo, hi)
    assert row.values['course_entry_raw'] == text
    assert row.evidence['course_title_raw'][0].text == title


def test_verbatim_rules_contact_credits_and_census():
    blocks = [Block(7, 'p7:a', 'HDFS 4950 ADVANCED SEMINAR (3) LEC. 1. LAB. 2. Pr., Departmental approval. '
                    'Corequisite: HDFS 4930. A description. Course may be repeated for a maximum of 6 credit hours.',
                    path=('Courses of Instruction',)),
              Block(7, 'p7:b', 'HDFS 4930 another source reference, not a course header.',
                    path=('Courses of Instruction',))]
    courses, counts = parse_courses(blocks, 'school:2026')
    entry = courses['HDFS 4950']
    assert entry.values['prerequisites_raw'] == 'Pr., Departmental approval.'
    assert entry.values['corequisites_raw'] == 'Corequisite: HDFS 4930.'
    assert entry.values['lecture_contact_hours'] == '1'
    assert entry.values['lab_contact_hours'] == '2'
    assert entry.values['maximum_repeat_credits'] == '6'
    assert counts['official_heads'] == 2 and counts['official_parsed_heads'] == 1
    assert counts['unmatched'] == [{'code': 'HDFS 4930', 'page': 7, 'block_id': 'p7:b'}]


def test_multiblock_later_credits():
    entries, _ = parse_courses([Block(1, 'a', 'AH 109: Title'),
                                Block(1, 'b', 'Semester Hours: 3'),
                                Block(1, 'c', 'Clinical foundations in context.')], 'school')
    row = entries['AH 109']
    assert row.values['credits_min'] == '3'
    assert row.evidence['credits_min'][0].block.id == 'b'
    assert row.values['course_description_raw'] == 'Clinical foundations in context.'
    assert row.evidence['course_description_raw'][0].block.id == 'c'


def test_wrapped_reference_is_counted_but_not_a_boundary():
    blocks = [Block(1, 'a', 'AERO 2200 TITLE (2) Pr. MATH 1610 or\nMATH 1617. A description.')]
    entries, stats = parse_courses(blocks, 'school')
    assert stats['candidate_heads'] == 2 and stats['parsed_heads'] == 1
    assert entries['AERO 2200'].values['prerequisites_raw'] == 'Pr. MATH 1610 or\nMATH 1617.'
