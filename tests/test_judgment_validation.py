from importlib.util import find_spec

import pytest

if find_spec("memlib") is not None:
    from memlib.judgment_validation import ValidationError, validate
else:
    from ceyx.judgment_validation import ValidationError, validate


def test_reply_judge_checks_literal_evidence():
    turns = [dict(turn_id="turn-1", reply_text="Use the west dome.",
                  cards=[dict(card_id="scene-1", text="Use the west dome.")])]
    row = dict(turn_id="turn-1", card_id="scene-1", label="used_unique",
               misled=False, evidence="west dome")
    card, = validate(turns, [row])[0]["cards"]
    assert card["label"] == "used_unique"
    assert card["evidence"] == "west dome"
    with pytest.raises(ValidationError, match="bad_result"):
        validate(turns, [dict(row, evidence="east dome")])
