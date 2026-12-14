"""Synthetic regression tests for the P276 relay changes."""
import asyncio
import json
from datetime import datetime

from mcp.server.fastmcp import FastMCP
import pytest

from importlib.util import find_spec

if find_spec("backend") is not None:
    from backend.ceyx.mcp_tools import CeyxTools, ExistingCeyxStore
    from backend.ceyx.store import CeyxStore
else:
    from ceyx.write.mcp_tools import CeyxTools, ExistingCeyxStore
    from ceyx.write.store import CeyxStore


@pytest.fixture
def ceyx(tmp_path):
    path = tmp_path / "test.db"
    store = CeyxStore(path)
    store.initialize()
    (tmp_path / "sample.md").write_text('---\nname:"sample"\n---\n', encoding="utf-8")
    server = FastMCP()
    CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None, owner="fixture-owner").register(server)

    def call(name, **kwargs):
        result = asyncio.run(server.call_tool("ceyx_" + name, kwargs))
        return json.loads(result[0].text)

    scene = call("write_scene", content="Lead\n\n## One\nOriginal\n## Two\nOther", cues=[],
                 title="Original title", date="2030-01-01")
    return store, call, scene


def test_explicit_revision_has_no_write_token_and_mutators_check_revision(ceyx):
    _, call, scene = ceyx
    identifier = scene["id"]
    explicit = call("read", id=identifier, revision=1)
    assert explicit["is_historical"] is True
    assert "updated_at" not in explicit
    assert datetime.fromisoformat(explicit["recorded_at"]) == datetime.fromisoformat(scene["updated_at"])
    assert call("edit_scene", id=identifier, title="Rejected",
                expected_updated_at=explicit["recorded_at"], expected_revision=1)["error"] == "revision_conflict"

    current = call("edit_scene", id=identifier, title="New", expected_updated_at=scene["updated_at"],
                   expected_revision=1)
    history = call("read", id=identifier, revision=1)
    assert history["revision"] == explicit["revision"]
    assert history["body_md"] == explicit["body_md"]
    assert datetime.fromisoformat(history["recorded_at"]) == datetime.fromisoformat(explicit["recorded_at"])
    assert call("read", id=identifier)["is_historical"] is False
    lead = scene["sections"][0]["section_id"]
    for tool, fields in (
        ("edit_scene", {"content": history["body_md"]}),
        ("set_lead_summary", {"summaries": {lead: "Short"}}),
        ("set_section_domain", {"domains": {lead: "sample"}}),
    ):
        assert call(tool, id=identifier, expected_updated_at=current["updated_at"],
                    expected_revision=history["revision"], **fields)["error"] == "revision_conflict"
        assert call(tool, id=identifier, expected_updated_at=history["recorded_at"],
                    **fields)["error"] == "revision_conflict"
    assert call("read", id=identifier)["revision"] == 2


@pytest.mark.parametrize("tool,args,table", [
    ("bind_evidence", {"message_ids": [13]}, "evidence"),
    ("link_card", {"card_name": "sample"}, "card_links"),
    ("skip_card", {"reason": "uncertain", "detail": "Sample"}, "card_link_skips"),
])
def test_delayed_writes_guard_revision_and_body(ceyx, tool, args, table):
    store, call, scene = ceyx
    identifier = scene["id"]
    section_id = scene["sections"][1]["section_id"]
    original = call("read", id=identifier)
    old_hash = original["section_body_sha256"][section_id]
    title_edit = call("edit_scene", id=identifier, title="Updated title",
                      expected_updated_at=scene["updated_at"])
    keys = dict(id=identifier, section_id=section_id, **args)
    assert "需要重审" in call(tool, **keys, expected_revision=1)["error"]
    assert call(tool, **keys, expected_section_body_sha256=old_hash)["revision"] == 2

    edit = call("edit_scene", id=identifier, expected_updated_at=title_edit["updated_at"],
                content=original["body_md"].replace("Original", "Corrected"))
    assert edit["sections"][1]["section_id"] == section_id
    assert "需要重审" in call(tool, **keys, expected_section_body_sha256=old_hash)["error"]
    with store.transaction() as db:
        assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1
    assert call(tool, **keys, expected_revision=3)["revision"] == 3


def test_section_evidence_inherits_only_when_section_and_visibility_match(ceyx):
    _, call, scene = ceyx
    identifier = scene["id"]
    _, first, second = scene["sections"]

    def evidence(revision=None):
        return {row["message_id"]: row["section_revision"] for row in
                call("read", id=identifier, revision=revision, with_evidence=True)["evidence"]}

    for section, message in ((first, 1), (second, 2)):
        call("bind_evidence", id=identifier, section_id=section["section_id"], message_ids=[message])
    call("bind_evidence", id=identifier, message_ids=[3])
    title = call("edit_scene", id=identifier, expected_updated_at=scene["updated_at"], title="Retitled")
    assert evidence() == {"1": 2, "2": 2, "3": None}
    assert evidence(1) == {"1": 1, "2": 1, "3": None}

    original = call("read", id=identifier)["body_md"]
    edit = call("edit_scene", id=identifier, expected_updated_at=title["updated_at"],
                content=original.replace("Original", "Different"))
    assert evidence() == {"2": 3, "3": None}
    renamed = call("edit_scene", id=identifier, expected_updated_at=edit["updated_at"],
                   content=original.replace("## Two", "## Renamed"))
    assert evidence() == {"3": None}
    call("bind_evidence", id=identifier, section_id=renamed["sections"][1]["section_id"], message_ids=[4])
    call("set_status", id=identifier, expected_updated_at=renamed["updated_at"], status="archived")
    assert evidence() == {"3": None}


def test_card_judgments_follow_unchanged_sections_and_edit_keeps_metadata(ceyx):
    store, call, scene = ceyx
    identifier = scene["id"]
    _, first, second = scene["sections"]
    first_id, second_id = first["section_id"], second["section_id"]
    metadata = {"import": {"source": "synthetic"}}
    with store.transaction(write=True) as db:
        db.execute("UPDATE impression_revisions SET metadata_json=? WHERE impression_id=?",
                   (json.dumps(metadata), identifier))

    assert call("link_card", id=identifier, section_id=first_id,
                card_name="sample", reason="Inactive")["revision"] == 1
    with store.transaction(write=True) as db:
        db.execute("UPDATE card_links SET active=0 WHERE reason='Inactive'")
    for section_id in (first_id, second_id):
        assert call("link_card", id=identifier, section_id=section_id,
                    card_name="sample")["revision"] == 1
        assert call("skip_card", id=identifier, section_id=section_id,
                    reason="uncertain", detail="Review later")["revision"] == 1

    retitled = call("edit_scene", id=identifier, title="Retitled",
                    expected_updated_at=scene["updated_at"])
    body = call("read", id=identifier)["body_md"]
    edited = call("edit_scene", id=identifier, content=body.replace("Original", "Changed"),
                  expected_updated_at=retitled["updated_at"])
    assert call("set_status", id=identifier, expected_updated_at=edited["updated_at"],
                status="archived")["revision"] == 4

    with store.transaction() as db:
        for table in ("card_links", "card_link_skips"):
            rows = db.execute(f"SELECT * FROM {table} ORDER BY section_revision").fetchall()
            assert len({row["id"] for row in rows}) == len(rows)
            by_revision = {revision: [row for row in rows if row["section_revision"] == revision]
                           for revision in range(1, 5)}
            assert len(by_revision[1]) == (3 if table == "card_links" else 2)
            assert {row["section_id"] for row in by_revision[2]} == {first_id, second_id}
            assert len(by_revision[2]) == 2
            assert [row["section_id"] for row in by_revision[3]] == [second_id]
            assert by_revision[4] == []
            for row in by_revision[2] + by_revision[3]:
                original = next(old for old in by_revision[1]
                                if old["section_id"] == row["section_id"]
                                and (table != "card_links" or old["active"]))
                for column in row.keys():
                    if column not in ("id", "section_revision"):
                        assert row[column] == original[column]
    assert store.read(identifier, owner_id="fixture-owner", revision=3)["revision"]["metadata"] == metadata


def test_bind_normalizes_ids_and_deleted_scene_rejects_attachments(ceyx):
    store, call, scene = ceyx
    identifier = scene["id"]
    section_id = scene["sections"][1]["section_id"]
    assert call("bind_evidence", id=identifier, section_id=section_id,
                message_ids=[12, "12"])["revision"] == 1
    assert call("set_status", id=identifier, expected_updated_at=scene["updated_at"],
                status="deleted")["revision"] == 2
    for tool, fields in (
        ("bind_evidence", {"message_ids": [13]}),
        ("link_card", {"card_name": "sample"}),
        ("skip_card", {"reason": "uncertain", "detail": "Review later"}),
    ):
        assert "日印象已删除" in call(tool, id=identifier, section_id=section_id, **fields)["error"]
    with store.transaction() as db:
        assert [row[0] for row in db.execute("SELECT message_id FROM evidence")] == ["12"]
        assert db.execute("SELECT count(*) FROM card_links").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM card_link_skips").fetchone()[0] == 0
