import json

from ceyx.pipeline import recall_scenes
from ceyx.eval.exam import grade, run
from ceyx.examples.synthetic import NOW, OWNER, QUERY, seed
from ceyx.integrations.relay import Relay, select_sources


def test_write_recall_deliver_and_cooldown(tmp_path):
    scenes, expected = seed(tmp_path / "scenes.sqlite3")
    result = recall_scenes(scenes, OWNER, QUERY, NOW)
    sidecar = tmp_path / "delivery.jsonl"
    relay = Relay()
    text, items = relay.deliver(result.items, sidecar=sidecar)
    assert [item["id"] for item in items] == [expected]
    assert "Observatory telescope calibration" in text
    assert "calibrated in the west dome." in text
    assert QUERY not in sidecar.read_text()
    assert json.loads(sidecar.read_text())["delivered_ids"] == [expected]
    assert relay.deliver(result.items) == ("", [])
    assert select_sources("both", text, "Archive") == "Archive\n\n" + text
    assert select_sources("archive", text, "Archive") == "Archive"


def test_gating_and_owner_scope(tmp_path):
    scenes, _ = seed(tmp_path / "scenes.sqlite3")
    assert recall_scenes(scenes, OWNER, "ok", NOW).items == []
    assert recall_scenes(scenes, "another-owner", QUERY, NOW).items == []


def test_grade_requires_gold_id_and_answer_text():
    assert grade("target", ["target"], ["other"], answer="west dome", block="west dome") == {
        "first": True, "final": False, "delivered_without_answer": False, "passed": False,
    }
    missing = grade("target", ["target"], ["target"], answer="west dome", block="Observatory")
    assert missing["final"] and missing["delivered_without_answer"] and not missing["passed"]
    assert grade("target", ["target"], ["target"], answer="west dome", block="West Dome")["passed"]
    assert grade(None, ["other"], [])["passed"]


def test_exam_supports_custom_corpus_labels():
    scenes = [json.dumps(dict(id="pump", day="2030-05-01", title="Pump inspection",
                              body="The pump is beneath the atrium."))]
    exam = [json.dumps(dict(id="q1", query="Where is the pump?", expected="pump", answer="atrium"))]
    result, = run(exam, scenes)
    assert result["passed"]


def test_attaches_recent_card_to_older_slice(tmp_path):
    from pathlib import Path

    from ceyx.integrations.attached_cards import attached_cards

    root = Path(__file__).resolve().parents[1]
    scenes, expected = seed(tmp_path / "scenes.sqlite3")
    result = recall_scenes(scenes, OWNER, QUERY, NOW)
    cards = attached_cards(result.items, result.pack.debug,
                           aliases_path=root / "deploy/card-aliases.json.example",
                           threads_dir=root / "src/ceyx/examples")
    text, items = Relay().deliver(result.items, cards=cards)
    assert "Check the focus motor" in text
    assert items[0]["attached_card"]["card"] == "observatory.md"


def test_reply_judge_checks_literal_evidence():
    import pytest

    from ceyx.eval.usage import JudgeValidationError, validate

    turns = [{"turn_id": "turn-1", "reply_text": "Use the west dome.",
              "cards": [{"card_id": "scene-1", "text": "Use the west dome."}]}]
    row = {"turn_id": "turn-1", "card_id": "scene-1", "label": "used_unique",
           "misled": False, "evidence": "west dome"}
    assert validate(turns, [row])[0]["cards"][0]["label"] == "used_unique"
    with pytest.raises(JudgeValidationError, match="evidence_absent_from_reply"):
        validate(turns, [dict(row, evidence="east dome")])


def test_verified_quote_delivery_and_judgment(tmp_path):
    from ceyx.eval.usage import quote_turn, validate
    from ceyx.integrations.mcp_tools import CeyxTools, ExistingCeyxStore

    scenes, ident = seed(tmp_path / "scenes.sqlite3")
    section = scenes.read(ident, owner_id=OWNER)["sections"][0]["section_id"]
    tools = CeyxTools(ExistingCeyxStore(scenes.path), tmp_path, lambda ids: None, owner_id=OWNER)
    tools.ceyx_bind_evidence(ident, ["sample-message"], section)
    message = {
        "text": "The telescope is ready.", "timestamp": "2030-05-01T09:00:00+00:00",
        "speaker": "Observer", "health_flag": True,
    }
    resolve = {(OWNER, "sample-message"): message}
    result = recall_scenes(scenes, OWNER, QUERY, NOW,
                           resolve_quote=lambda owner, mid: resolve.get((owner, mid)))
    evidence = []
    block, _ = Relay().deliver(result.items, evidence=evidence, today=NOW.date())
    assert "05-01" in block and "旧事" in block and message["text"] in block
    turn = quote_turn({"turn_id": "sample-turn", "reply_text": "It was ready."}, block, evidence)
    card, = turn["cards"]
    assert card["source_date"] == "2030-05-01"
    assert validate([turn], [dict(turn_id="sample-turn", card_id=card["card_id"],
                                  evidence="was ready", label="used_unique", misled=False)])

    from ceyx.integrations.relay import format_recall

    large = [dict(item, id=str(i), summary="z" * 900) for i, item in enumerate(result.items * 3)]
    evidence.clear()
    block, _ = format_recall(large, [None] * len(large), today=NOW.date(), evidence=evidence)
    assert len(block) <= 900
    assert block.count(message["text"]) == sum(len(row.get("bound_quotes", [])) for row in evidence)


def test_recall_dates_come_from_current_input(tmp_path):
    scenes, ident = seed(tmp_path / "scenes.sqlite3")
    history = ("2030-04-01",)
    assert [item["id"] for item in recall_scenes(scenes, OWNER, QUERY, NOW, previous=history).items] == [ident]
    assert not recall_scenes(scenes, OWNER, f"{QUERY} 2030-04-01", NOW).items


def test_attachment_privacy_requires_boolean_authorization():
    card = {"card": "sample.md", "summary": "fictional-private-cue", "next": "Observe.", "updated_at": "2030-05-01"}
    for authorization in (None, False, "true", 1):
        _, delivered = Relay().deliver(
            [{"id": "scene", "text": "Observe."}], cards={"scene": card}, today=NOW.date(),
            intimate_memory_authorized=authorization,
        )
        assert delivered[0]["attached_card"] is None
    _, delivered = Relay().deliver(
        [{"id": "scene", "text": "Observe."}], cards={"scene": card}, today=NOW.date(),
        intimate_memory_authorized=True,
    )
    assert delivered[0]["attached_card"] == card



def test_attachment_date_is_required_and_accepts_iso_datetime():
    from ceyx.integrations.attached_cards import attachment_visible

    item = {"id": "sample", "text": "Inspection."}
    card = {"card": "sample.md", "summary": "Calibrated.", "next": "Observe."}
    assert not attachment_visible(card, NOW)
    card["updated_at"] = "2030-05-05T09:00:00Z"
    assert attachment_visible(card, NOW)
    assert not attachment_visible(card, "2030-05-04")
    block, delivered = Relay().deliver([item], cards=[card], today=NOW.date())
    assert delivered[0]["attached_card"] == card
    assert "-" not in block.splitlines()
