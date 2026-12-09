from . import identity, materialize
from ..model import Block


def test_institution_year_and_mission_evidence():
    title = Block(1, 'h', 'Example University Catalog 2024–2025')
    mission = Block(3, 'm', 'We educate students through scholarship and service.',
                    path=('Vision and Mission', 'Mission'))
    row = identity([title, mission], {'title': 'Example University'}, 'abcd')
    materialize(row, [mission], {})
    assert row.values['school_name_raw'] == 'Example University'
    assert row.values['catalog_year'] == '2024-2025'
    assert row.evidence['catalog_start_year'][0].text == '2024'
    assert row.values['university_mission_raw'] == mission.text
    assert row.evidence['university_mission_raw'][0].block.page == 3
    assert 'catalog_credit_unit' not in row.values
