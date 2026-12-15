import json
import sqlite3

import pytest
from importlib.resources import files

from importlib.util import find_spec

if find_spec("backend") is not None:
    from backend.ceyx.mcp_tools import CeyxTools, ExistingCeyxStore
    from backend.ceyx.store import CeyxStore
else:
    from ceyx.write.mcp_tools import CeyxTools, ExistingCeyxStore
    from ceyx.write.store import CeyxStore


def call(method, **kwargs):
    return json.loads(method(**kwargs)[0].text)


def test_section_labels_follow_revision_and_section_id(tmp_path):
    path = tmp_path / "fixture.db"
    store = CeyxStore(path)
    store.initialize()
    tools = CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None, owner="fixture-owner")
    content = "Lead\n## Garden\nBasil\n## Reading\nBook"
    write = dict(content=content, cues=[], date="2030-12-13")
    assert "error" in call(tools.ceyx_write_scene, **write, section_domains={"Absent": "intimacy"})
    assert "error" in call(tools.ceyx_write_scene, **(write | {"content": "## Same\nA\n## Same\nB"}),
                           section_domains={"Same": "intimacy"})
    first = call(tools.ceyx_write_scene, **write, section_domains={"Reading": "intimacy"})
    lead, garden, reading = call(tools.ceyx_read, id=first["id"])["sections"]
    assert [lead["domain"], garden["domain"], reading["domain"]] == ["general", "general", "intimacy"]

    args = dict(id=first["id"], expected_updated_at=first["updated_at"])
    edited = call(tools.ceyx_edit_scene, **args,
                  content="Lead\n## Reading\nNew book\n## Garden\nBasil\n## Walk\nPark",
                  section_domains={"Walk": "intimacy"})
    _, moved, ordinary, new = edited["sections"]
    assert (moved, ordinary, new["domain"]) == (reading, garden, "intimacy")
    assert call(tools.ceyx_set_section_domain, **args,
                domains={reading["section_id"]: None})["error"] == "revision_conflict"

    args["expected_updated_at"] = edited["updated_at"]
    assert "error" in call(tools.ceyx_set_section_domain, **args,
                           domains={reading["section_id"]: None, "missing": "intimacy"})
    before = call(tools.ceyx_read, id=first["id"])
    changed = call(tools.ceyx_set_section_domain, **args,
                   domains={reading["section_id"]: None, garden["section_id"]: "intimacy"})
    after = call(tools.ceyx_read, id=first["id"])
    assert [section["domain"] for section in changed["sections"]] == [
        "general", "general", "intimacy", "intimacy",
    ]
    assert [section["section_id"] for section in after["sections"]] == [
        section["section_id"] for section in before["sections"]
    ]
    assert after["body_md"] == before["body_md"]
    assert call(tools.ceyx_read, id=first["id"], revision=1)["sections"][-1] == reading
    summarized = call(tools.ceyx_set_lead_summary, id=first["id"],
                      expected_updated_at=changed["updated_at"], summaries={lead["section_id"]: "Start"})
    assert summarized["sections"][1:] == changed["sections"][1:]


def test_old_database_migrates_on_write_idempotently(tmp_path):
    path = tmp_path / "legacy.db"
    schema = files(CeyxStore.__module__.rpartition(".")[0]).joinpath("schema.sql").read_text(encoding="utf-8")
    with sqlite3.connect(path) as db:
        db.executescript(schema.replace("    domain TEXT,\n    PRIMARY KEY (impression_id, revision, ordinal)",
                                     "    PRIMARY KEY (impression_id, revision, ordinal)"))
        db.execute("INSERT INTO impressions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   ("legacy", "fixture-owner", "2030-12-13", None, "general", "active", None, 1,
                    "2030-12-13T00:00:00+00:00", "2030-12-13T00:00:00+00:00", None))
        db.execute("INSERT INTO impression_revisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   ("legacy", 1, "2030-12-13", None, "general", "Sample", "hash", "[]",
                    "active", "{}", None, "2030-12-13T00:00:00+00:00"))
        db.execute("INSERT INTO sections VALUES (?,?,?,?,?,?,?)",
                   ("legacy", 1, 0, "original", None, None, "Sample"))
    store = CeyxStore(path)
    original = store.read("legacy", owner_id="fixture-owner")
    assert original["sections"][0]["domain"] == "general"
    for _ in range(2):
        with store.transaction(write=True):
            pass
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT section_id, domain, body_md FROM sections").fetchone() == (
            "original", None, "Sample",
        )
    assert store.read("legacy", owner_id="fixture-owner") == original



def test_renamed_section_inherits_domain(tmp_path):
    path = tmp_path / "fixture.db"
    CeyxStore(path).initialize()
    tools = CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None, owner="fixture-owner")
    first = call(tools.ceyx_write_scene, content="## Reading\nA book", cues=[],
                 date="2030-12-13", section_domains={"Reading": "intimacy"})
    edited = call(tools.ceyx_edit_scene, id=first["id"], expected_updated_at=first["updated_at"],
                  content="## Library\nA  book")
    assert edited["sections"][0]["domain"] == "intimacy"


@pytest.mark.parametrize("private_ordinal", [0, 1])
@pytest.mark.parametrize("walk", ["A walk", "A walk in the park"])
def test_renamed_duplicate_heading_inherits_domain(tmp_path, private_ordinal, walk):
    path = tmp_path / "fixture.db"
    CeyxStore(path).initialize()
    tools = CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None, owner="fixture-owner")
    public_section = "## Notes\nA walk"
    private_section = "## Notes\nA book"
    sections = [public_section]
    sections.insert(private_ordinal, private_section)
    first = call(tools.ceyx_write_scene, content="\n".join(sections),
                 cues=[], date="2030-12-13")
    labeled = call(tools.ceyx_set_section_domain, id=first["id"],
                   expected_updated_at=first["updated_at"],
                   domains={first["sections"][private_ordinal]["section_id"]: "intimacy"})
    edited = call(tools.ceyx_edit_scene, id=first["id"],
                  expected_updated_at=labeled["updated_at"],
                  content=f"## PrivateSection\nA book\n## Notes\n{walk}")
    assert [section["domain"] for section in edited["sections"]] == ["intimacy", "general"]
    assert edited["sections"][1]["section_id"] == first["sections"][1 - private_ordinal]["section_id"]


def test_edited_duplicate_heading_requires_domain_confirmation(tmp_path):
    path = tmp_path / "fixture.db"
    CeyxStore(path).initialize()
    tools = CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None, owner="fixture-owner")
    first = call(tools.ceyx_write_scene, content="## Notes\nA book\n## Notes\nA walk",
                 cues=[], date="2030-12-13")
    labeled = call(tools.ceyx_set_section_domain, id=first["id"],
                   expected_updated_at=first["updated_at"],
                   domains={first["sections"][0]["section_id"]: "intimacy"})
    edit = dict(id=first["id"], expected_updated_at=labeled["updated_at"],
                content="## PrivateSection\nA new book\n## Notes\nA longer walk")
    rejected = call(tools.ceyx_edit_scene, **edit)
    assert "section_domains" in str(rejected["error"])
    confirmed = call(tools.ceyx_edit_scene, **edit,
                     section_domains={"PrivateSection": "intimacy", "Notes": "general"})
    assert [section["domain"] for section in confirmed["sections"]] == ["intimacy", "general"]
