from io import BytesIO
import json

import pytest

from . import ClefReplay, select
from .clef import Clef, body_for, key_for
from .labels import PROGRAM
from ..evaluate import read_json, score_windows
from ..model import ROOT, Block


def test_clef_rest_wire_contract_with_recorded_response():
    research = ROOT / 'data/research'
    unit = read_json(research/'units.json')[0]
    recorded = (research/'run_clef-flash'/f'{key_for(unit["program"], 0)}.json').read_bytes()
    blocks = [Block(b['page'], b['id'], b['text']) for b in unit['blocks'][:40]]

    def fake_transport(request, timeout):
        payload = json.loads(request.data)
        assert request.full_url.endswith('/accounts/test/ai/run/@cf/cloudflare/clef-flash')
        assert request.method == 'POST' and timeout > 0
        assert payload['questions']['b1']['criteria'] == dict.fromkeys(PROGRAM)
        return BytesIO(recorded)

    model = Clef('test', 'fixture-token', transport=fake_transport)
    probs = model.predict(blocks, PROGRAM)
    replay = ClefReplay()
    assert len(probs) == 40
    assert probs[0] == replay.by_unit[unit['program'], blocks[0].id]
    assert replay.predict([Block(99999, 'unknown', 'not in fixtures')], PROGRAM) == [{}]
    assert replay.missing == 1
    with pytest.raises(ValueError):
        body_for(['body']*65, PROGRAM)


def test_replay_reproduces_recorded_baseline():
    model = ClefReplay()
    units = read_json(ROOT/'data/research/units.json')
    pred = {key: select(result, .2) for key, result in model.by_unit.items()}
    held_out = score_windows([u for u in units if u['split'] == 'held_out'], pred)
    assert (held_out['lenient'], held_out['strict'], held_out['positives']) == (35, 22, 55)
