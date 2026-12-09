from . import links
from ..model import Block, Row
from ..programs import Program


def test_groups_alternatives_footnotes_and_printed_credits():
    title = Block(3, 'h', 'Curriculum in Chemistry')
    p = Program(Row('degree:1', {'degree_year_id': 'degree:1'}), title, (), '', [], [])

    def cell(text, row, item, x=0):
        return Block(3, f'{row}.{item}', text, 'cell', table='t1', row=f'r{row}', x=x)

    p.direct = [title, cell('Freshman', 1, 0), cell('Fall', 2, 0), cell('Spring', 2, 1, 200),
                cell('CHEM 101 Introduction', 3, 0), cell('3', 3, 1, 170),
                cell('CHEM 101 or 102', 3, 2, 203), cell('4', 3, 3, 370),
                cell('Select 3 credits in the following:', 4, 0), cell('3', 4, 1, 170),
                cell('Total Hours', 5, 0), cell('7', 5, 1, 370),
                cell('1', 6, 0), cell('Or an equivalent course with permission.', 6, 1, 20)]
    known = {code: Row(code, {'course_id': code}) for code in ('CHEM 101', 'CHEM 102')}
    rows = links(p, known)
    course = [r for r in rows if r.values.get('course_id') == 'CHEM 101']
    assert len(course) == 2 and course[0].values['course_requirement_credits_min'] == '3'
    assert course[0].values['requirement_group_id'] != course[1].values['requirement_group_id']
    assert course[1].values['alternative_path_rule_raw'] == 'CHEM 101 or 102\t4'
    assert 'course_requirement_credits_min' not in course[1].values
    assert any(r.values.get('course_id') == 'CHEM 102' for r in rows)
    assert any(r.values.get('requirement_rule_raw','').startswith('Select 3') for r in rows)
    assert 'equivalent course' in p.row.values['program_requirements_footnotes_raw']
    assert p.row.values['total_required_credits_min'] == '7'
    assert p.row.evidence['total_required_credits_min'][0].block.id == '5.1'
