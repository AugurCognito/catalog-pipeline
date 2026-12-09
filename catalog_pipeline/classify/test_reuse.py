import json
from types import SimpleNamespace

import pytest

from ..model import TABLES
from .reuse import load_text_only_labels


def test_only_reuses_identical_unambiguous_inputs(tmp_path):
    model = SimpleNamespace(revision=('model', 'sha', 'laya', 'torch'), input_format='text-only')
    cfg = dict(name='laya', input_format='text-only', revision=list(model.revision), threshold=.2,
               front_blocks=1, program_blocks=4)
    (tmp_path/'report.json').write_text(json.dumps({'classifier': cfg}))
    (tmp_path/f'{TABLES[0]}.csv').write_text('source_document_id\nthis-pdf\n')
    tape = [('The mission', ['university_mission_raw']), ('A generic paragraph', ['other']),
            ('Requirements', ['admission_requirements']), ('Conflicting', ['program_description']),
            ('Conflicting', ['career_outcomes'])]
    (tmp_path/'blocks.jsonl').write_text(''.join(json.dumps(dict(text=t, labels=labels))+'\n' for t, labels in tape))
    got = load_text_only_labels(tmp_path, 'this-pdf', model, .2)
    assert got == {'front': {'The mission': {'university_mission_raw'}},
                   'program': {'A generic paragraph': {'other'}, 'Requirements': {'admission_requirements'}}}
    with pytest.raises(ValueError, match='same source PDF'):
        load_text_only_labels(tmp_path, 'different PDF', model, .2)
    with pytest.raises(ValueError, match='same model'):
        load_text_only_labels(tmp_path, 'this-pdf', model, .35)
