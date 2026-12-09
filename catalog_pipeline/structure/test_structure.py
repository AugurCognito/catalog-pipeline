import pymupdf
import pytest

from . import extract, parse_pages


def test_page_range_is_physical_sorted_unique():
    assert parse_pages('3,1-2,2', 3) == [1, 2, 3]
    with pytest.raises(ValueError):
        parse_pages('4', 3)


def test_font_fallback_on_untagged_pdf(tmp_path):
    path = tmp_path/'synthetic.pdf'
    with pymupdf.open() as pdf:
        p = pdf.new_page()
        p.insert_text((50, 60), 'Computer Science Minor', fontname='hebo', fontsize=18)
        p.insert_text((50, 95), 'Students take two programming courses and an elective.', fontsize=10)
        pdf.save(path)
    blocks, nodes, _, stats = extract(path)
    assert not stats['tags'] and not stats['outline_headings']
    assert blocks[0].kind == 'heading'
    assert blocks[1].scope == blocks[0].scope
    assert blocks[1].path == ('Computer Science Minor',)
