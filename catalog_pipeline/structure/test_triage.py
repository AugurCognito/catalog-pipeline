import pytest

from .triage import image_coverage, route, signals


@pytest.mark.parametrize('text, share, tags, expected', [
    ('A short heading', 0, True, 'tags'),
    ('A short heading', 0, False, 'layout'),
    ('', 1, True, 'ocr'),
    ('', 0, False, 'ocr'),
    ('123', .95, True, 'ocr'),
    ('Enough searchable text on top of a full-page image. ' * 5, 1, False, 'layout'),
    ('(cid:23) \ufffd\ue023 \U000f1000 A', 0, True, 'ocr'),
    ('Good words with a small error in the middle: \ufffd.', 0, False, 'layout'),
])
def test_content_triage(text, share, tags, expected):
    s = signals(text, share, tags)
    assert route(s)[0] == expected
    for forced in ('tags', 'layout', 'ocr'):
        assert route(s, forced) == (forced, 'forced')


def test_counts_and_image_union():
    s = signals('(cid:23) \ufffd\ue023 \U000f1000 A', 0, False)
    assert (s.characters, s.cid_tokens, s.replacements, s.private_use) == (5, 1, 1, 2)
    assert image_coverage((0, 0, 100, 100), [(-10, 0, 60, 100), (40, 0, 70, 100)]) == .7
