from collections import defaultdict

import pymupdf

from .layout import LayoutState, Line, PageLines, Word, layout_atoms, lines_from_dict, running_matter


def line(text, y, x=40, width=160, height=12, *, size=10, bold=False, block=None, words=()):
    return Line(text, (x, y, x+width, y+height), size=size, bold=bold, block=block, words=words)


def page(number, *lines):
    return PageLines(number, 600, 800, list(lines))


def rows(atoms):
    by_row = defaultdict(list)
    for a in atoms:
        if a.kind == 'cell':
            by_row[a.row].append(a.text)
    return list(by_row.values())


def test_preserves_native_text_and_word_boxes():
    with pymupdf.open() as doc:
        p = doc.new_page()
        p.insert_text((40, 62), 'Data Science Minor', fontsize=18, fontname='hebo')
        p.insert_text((40, 100), 'Courses are open to all students.', fontsize=10)
        d = p.get_text('dict')
        lines = lines_from_dict(d, p.get_text('words'))
        assert lines[0].bold and lines[0].size == 18
        assert [w.text for w in lines[0].words] == ['Data', 'Science', 'Minor']
        assert lines[0].words[0].bbox[0] == lines[0].bbox[0]
        assert ''.join(s.text for s in lines[0].spans) == lines[0].text
        atoms = list(layout_atoms(PageLines(1, d['width'], d['height'], lines), set()))
    assert [(a.kind, a.text) for a in atoms] == [
        ('heading', 'Data Science Minor'), ('text', 'Courses are open to all students.')]
    assert [a.id for a in atoms] == ['p0001:l0', 'p0001:l1']


def test_numbered_and_semantic_heading_levels_and_wrapping():
    p = page(1,
             line('1. Academic Programs', 50, size=20, bold=True),
             line('1.1 Computing', 90, size=16, bold=True),
             line('Data Science — BS,', 130, size=18, bold=True, height=21, block=4),
             line('MS', 149, size=18, bold=True, height=21, block=4),
             line('Students learn applied statistics and computer science in this program.', 185, width=500),
             line('Department of Chemistry', 230, size=18, bold=True),
             line('Chemistry — BS', 270, size=18, bold=True),
             line('Core Requirements', 305, size=12, bold=True),
             line('Students complete labs and take advanced chemistry courses.', 345, width=500))
    heads = [(a.text, a.level) for a in layout_atoms(p, set()) if a.kind == 'heading']
    assert [name for name, _ in heads] == ['1. Academic Programs', '1.1 Computing', 'Data Science — BS,\nMS',
                                           'Department of Chemistry', 'Chemistry — BS', 'Core Requirements']
    assert heads[0][1] < heads[1][1] < heads[2][1]
    assert heads[3][1] < heads[4][1] < heads[5][1]


def test_running_marks_are_marginal_and_variable_title_shares_a_page_counter_band():
    pages = [page(n, line(str(n), 32, width=14, height=10, size=8),
                  line(title, 32, x=85, height=10, size=8),
                  line('Annual Catalog', 120, bold=True, size=18),
                  line('This prose has enough text to provide a body font mode.', 170, width=450),
                  line(f'Annual Catalog — Page {n}', 770, x=410, height=10, size=8))
             for n, title in [(12, 'Computing'), (13, 'Annual Catalog'), (14, 'Mathematics')]]
    marks = running_matter(iter(pages))
    assert marks == {(p.page, i) for p in pages for i in (0, 1, 4)}
    assert [a.kind for a in layout_atoms(pages[0], marks)] == ['artifact', 'artifact', 'heading', 'text', 'artifact']


def test_table_membership_groups_rules_credits_and_wrapped_title():
    p = page(1, line('Mathematics — BS', 70, bold=True, size=18),
             line('Code', 115, width=30), line('Title', 115, x=175, width=40), line('Credits', 115, x=510, width=42),
             line('Required Courses', 130, bold=True),
             line('MATH 201', 145, width=51, block=4),
             line('Foundations of Calculus', 145, x=175, width=108, block=4),
             line('3', 145, x=544, width=8, block=4),
             line('and Analytic Geometry', 157, x=175, width=105, block=4),
             line('MATH 202', 173, width=51), line('Calculus II', 173, x=175, width=60), line('4', 173, x=544, width=8),
             line('Select one course from:', 190),
             line('MATH 203', 205, width=51), line('Linear Algebra', 205, x=175, width=90), line('3', 205, x=544, width=8),
             line('Total Credits', 220, bold=True), line('10', 220, x=536, width=16, bold=True),
             line('* A grade of C or higher is required.', 245))
    atoms = list(layout_atoms(p, set()))
    assert rows(atoms) == [['Code', 'Title', 'Credits'], ['Required Courses'],
                           ['MATH 201', 'Foundations of Calculus\nand Analytic Geometry', '3'],
                           ['MATH 202', 'Calculus II', '4'], ['Select one course from:'],
                           ['MATH 203', 'Linear Algebra', '3'], ['Total Credits', '10']]
    assert len({a.table for a in atoms if a.kind == 'cell'}) == 1
    assert atoms[-1].kind == 'note'
    assert len({a.id for a in atoms}) == len(atoms)


def test_ocr_words_disentangle_adjacent_term_and_credit_columns():
    def fused(text, y, fields):
        words = tuple(Word(w, (x, y, x+width, y+10)) for w, x, width in fields)
        return line(text, y, x=words[0].bbox[0], width=words[-1].bbox[2]-words[0].bbox[0],
                    height=10, size=None, words=words)

    p = page(9, line('Computing — BS', 72, size=None, height=19),
             line('Students take the following required classes.', 100, size=None, height=10),
             line('First Year', 126, size=None, height=10),
             line('Fall', 144, width=18, size=None, height=10),
             fused('Hours Spring', 144, [('Hours', 285, 23), ('Spring', 313, 28)]),
             line('Hours', 144, x=520, width=22, size=None, height=10),
             fused('CS 101 Intro 3 CS 102 Systems 4', 161,
                   [('CS', 40, 10), ('101', 53, 14), ('Intro', 70, 21), ('3', 303, 5),
                    ('CS', 313, 10), ('102', 326, 14), ('Systems', 342, 39), ('4', 537, 5)]))
    atoms = list(layout_atoms(p, set()))
    assert atoms[0].kind == 'heading'
    assert rows(atoms) == [['First Year'], ['Fall', 'Hours', 'Spring', 'Hours'],
                           ['CS 101 Intro', '3', 'CS 102 Systems', '4']]
    pieces = [a for a in atoms if a.text in ('CS 102 Systems', '4')]
    assert [(a.x, a.id) for a in pieces] == [(313, 'p0009:l6.c15'), (537, 'p0009:l6.c30')]


def test_table_continuity_requires_adjacent_physical_pages():
    def course_rows(y):
        return [line(t, y+j*16, x=x, width=w) for j in range(2)
                for t, x, w in ((f'ENG 20{j}', 40, 50), ('Writing Workshop', 170, 95), ('3', 540, 8))]

    first = page(2, line('Writing — Minor', 77, bold=True, size=18), *course_rows(700))
    second = page(3, *course_rows(82))
    gap = page(5, *course_rows(82))
    state = LayoutState()
    ids = [{a.table for a in layout_atoms(p, set(), state=state) if a.table} for p in (first, second, gap)]
    assert len(ids[0]) == 1 and ids[0] == ids[1]
    assert len(ids[2]) == 1 and ids[0].isdisjoint(ids[2])


def test_fallback_keeps_lists_and_reads_parallel_course_columns():
    p = page(1, line('Course Descriptions', 70, size=18, bold=True, width=330),
             *[line(f'{subject} {100+i}. {title}. 3 Credits.', 120+30*i, x=x, width=205, block=1+x+i)
               for i in range(3) for subject, title, x in [('CS', 'Computing Foundations', 40),
                                                         ('EE', 'Electrical Foundations', 321)]],
             line('Course Lists', 260, size=16, bold=True, width=330),
             line('• CS 129 Independent Study', 318),
             line('• EE 229 Electrical Research', 335))
    atoms = list(layout_atoms(p, set()))
    assert not rows(atoms)
    assert [a.text.split('.', 1)[0] for a in atoms if a.kind == 'course'] == [
        'CS 100', 'CS 101', 'CS 102', 'EE 100', 'EE 101', 'EE 102']
    assert [a.text for a in atoms if a.kind == 'text'] == ['• CS 129 Independent Study', '• EE 229 Electrical Research']


def test_small_native_footnote_marker_keeps_its_paragraph():
    p = page(4, line('1', 230, width=4, size=7, height=9, block=10),
             line('A core course must also fulfill the writing requirement.', 233, x=67, width=248, block=10),
             line('See the program adviser for exceptions.', 247, x=67, width=218, block=10),
             line('2', 265, width=4, size=7, height=9, block=10),
             line('Students may apply transfer credits.', 268, x=67, width=218, block=10))
    assert [(a.kind, a.text) for a in layout_atoms(p, set())] == [
        ('note', '1\nA core course must also fulfill the writing requirement.\nSee the program adviser for exceptions.'),
        ('note', '2\nStudents may apply transfer credits.')]


def test_ocr_baseline_skew_does_not_break_table_rows():
    def tilted(t, x, y, w):
        y += .024*(x+w/2-300)
        return line(t, y, x=x, width=w, height=10, size=None)

    prose = []
    for y in range(110, 165, 14):
        words = [tilted(t, x, y, len(t)*4) for x, t in zip(range(40, 560, 57),
                 'Students complete the coursework and choose electives carefully'.split(), strict=False)]
        box = (words[0].bbox[0], min(w.bbox[1] for w in words), words[-1].bbox[2], max(w.bbox[3] for w in words))
        prose.append(Line(' '.join(w.text for w in words), box, words=tuple(Word(w.text, w.bbox) for w in words)))
    cells = [tilted(t, x, y, w) for y, values in [(205, [('Code', 40, 26), ('Title', 175, 24), ('Hours', 530, 24)]),
                                                    (220, [('CS 201', 40, 50), ('Systems', 175, 50), ('3', 546, 8)]),
                                                    (235, [('CS 202', 40, 50), ('Networks', 175, 50), ('3', 546, 8)])]
             for t, x, w in values]
    p = page(1, *prose, *cells)
    assert rows(layout_atoms(p, set())) == [['Code', 'Title', 'Hours'], ['CS 201', 'Systems', '3'],
                                            ['CS 202', 'Networks', '3']]
