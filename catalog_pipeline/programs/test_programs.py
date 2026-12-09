from . import discover, materialize
from ..model import Block


def test_parent_passages_inherited_without_blurring_scope():
    col = Block(1, 'a', 'College of Science', 'heading', ('College of Science',), ('a',))
    parent = Block(1, 'b', 'Faculty in the college study thermodynamics.', path=col.path, scope=col.scope)
    titles = [Block(2, i, t, 'heading', (*col.path, t), (*col.scope, i))
              for i, t in [('c', 'Curriculum in Chemistry — BS'), ('d', 'Physics Minor')]]
    description = Block(2, 'e', 'Chemistry students investigate reactions in laboratories.',
                        path=titles[0].path, scope=titles[0].scope)
    blocks = [col, parent, titles[0], description, titles[1]]
    chemistry, physics = discover(blocks, 'school')
    model = {parent.id: {'college_description'}, description.id: {'program_description'}}
    by_scope = {b.scope[-1]: b for b in blocks if b.kind == 'heading'}
    for p in (chemistry, physics):
        materialize(p, model, {}, by_scope)
        assert p.row.values['college_description_raw'] == parent.text
        assert p.row.evidence['college_description_raw'][0].block.page == 1
    assert chemistry.row.values['degree_description_raw'] == description.text
    assert physics.row.values['description_scope'] == 'college'
    assert 'major_description_raw' not in physics.row.values
    assert chemistry.row.values['program_record_type'] == 'degree'
    assert physics.row.values['program_record_type'] == 'minor'
