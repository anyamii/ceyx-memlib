import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from importlib.util import find_spec

if find_spec("backend") is not None:
    from backend.ceyx import CeyxStore, OperationConflict, RevisionConflict
else:
    from ceyx.write import CeyxStore, OperationConflict, RevisionConflict


@pytest.fixture
def store(tmp_path):
    store = CeyxStore(tmp_path / "ceyx.db")
    store.initialize()
    return store


def create(store, **overrides):
    return store.write(**(dict(owner_id="fixture-owner", day="2030-11-24", cues=["记住"],
                              body_md="## 晨\n> 摘要：见面\n原样  \n") | overrides))


def test_write_read_and_retry(store):
    row = create(store, operation_id="create")
    assert create(store, operation_id="create") == row
    with pytest.raises(OperationConflict):
        create(store, operation_id="create", body_md="不同")
    assert create(store, owner_id="other", operation_id="create")["id"] != row["id"]
    read = store.read(row["id"], owner_id="fixture-owner")
    assert read["revision"]["body_md"] == "## 晨\n> 摘要：见面\n原样  \n"
    assert read["revision"]["cues"] == ["记住"]
    assert read["sections"][0]["summary"] == "见面"
    assert "evidence" not in read
    with pytest.raises(KeyError):
        store.read(row["id"], owner_id="other")


def test_edit_history_sections_and_evidence(store):
    row = create(store)
    key = row["id"]
    section = store.read(key, owner_id="fixture-owner")["sections"][0]["section_id"]
    with store.transaction(write=True) as db:
        db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?,?,?)",
                   ("e", key, 1, section, "m", "pinned", "manual", 1, row["created_at"], "{}"))
        db.execute("INSERT INTO legacy_ids VALUES (?,?,?,?,?,?,?,?)",
                   ("fixture-source", "scene", "old", key, row["day"], 1, "active", "{}"))
    args = dict(owner_id="fixture-owner", expected_updated_at=row["updated_at"], operation_id="edit",
                body_md="` `\n```\n## code\n```\n## 晨\n> 摘要: 新摘要\n改\n")
    edited = store.edit("old", **args)
    assert edited["current_revision"] == 2
    assert store.edit("old", **args) == edited
    with pytest.raises(RevisionConflict) as conflict:
        store.edit(key, owner_id="fixture-owner", expected_updated_at=row["updated_at"], title="陈旧")
    assert conflict.value.current == edited
    old = store.read(key, owner_id="fixture-owner", revision=1, with_evidence=True)
    new = store.read(key, owner_id="fixture-owner", with_evidence=True)
    assert old["evidence"][0]["message_id"] == "m"
    assert new["evidence"] == []
    assert [part["heading"] for part in new["sections"]] == [None, "晨"]
    assert new["sections"][1]["section_id"] == section
    assert new["sections"][1]["summary"] == "新摘要"
    assert new["revision"]["cues"] == old["revision"]["cues"]


def test_status_date_and_monotonic_changes(store):
    first = create(store)
    second = create(store)
    assert len(store.list_by_date(owner_id="fixture-owner", start=first["day"])) == 2
    key = first["id"]
    archived = store.set_status(key, owner_id="fixture-owner", expected_updated_at=first["updated_at"],
                                status="archived")
    args = dict(owner_id="fixture-owner", expected_updated_at=archived["updated_at"], status="deleted",
                operation_id="delete")
    deleted = store.set_status(key, **args)
    assert store.set_status(key, **args) == deleted
    assert deleted["deleted_at"] == deleted["updated_at"]
    assert store.list_by_date(owner_id="fixture-owner", start=first["day"]) == [second]
    assert store.list_by_date(owner_id="fixture-owner", start="2030-11-23", end=first["day"],
                              status="deleted") == [deleted]
    restored = store.set_status(key, owner_id="fixture-owner", expected_updated_at=deleted["updated_at"],
                                status="active", restore_surface=True)
    assert restored["deleted_at"] is None
    assert restored["manual_surface"] == 1
    with store.transaction() as db:
        assert [tuple(row) for row in db.execute("SELECT seq,op FROM change_log ORDER BY seq")] == [
            (1, "upsert"), (2, "upsert"), (3, "upsert"), (4, "tombstone"), (5, "upsert")]
    assert len(store.list_by_date(owner_id="fixture-owner", start=first["day"], status=None)) == 2


def test_concurrent_edits_and_rollback(store):
    row = create(store)

    def edit(title):
        try:
            return store.edit(row["id"], owner_id="fixture-owner", expected_updated_at=row["updated_at"],
                              title=title)
        except RevisionConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(result is not None for result in pool.map(edit, ["A", "B"])) == 1
    with store.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER fail_log BEFORE INSERT ON change_log
                      BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        create(store, operation_id="rolled-back")
    with store.transaction(write=True) as db:
        assert db.execute("SELECT count(*) FROM impressions").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM mutation_receipts").fetchone()[0] == 0
        db.execute("DROP TRIGGER fail_log")
    assert create(store, operation_id="rolled-back")["current_revision"] == 1


def test_set_untitled_summaries_keeps_body_history_and_logs_change(store):
    body = "开头  \r\n\r\n## 晨\r\n> 摘要：见面\r\n正文\r\n"
    row = create(store, body_md=body)
    key = row["id"]
    with store.transaction(write=True) as db:
        db.execute("UPDATE impressions SET day=? WHERE id=?", ("2030-11-23", key))
    old = store.read(key, owner_id="fixture-owner")
    first, titled = old["sections"]
    args = dict(owner_id="fixture-owner", expected_updated_at=row["updated_at"])
    with pytest.raises(ValueError, match="missing untitled section or existing summary"):
        store.set_untitled_summaries(
            key, summaries={first["section_id"]: "开头摘要", titled["section_id"]: "覆盖"}, **args
        )
    assert store.read(key, owner_id="fixture-owner") == old

    args.update(operation_id="summary", actor="backfill", summaries={first["section_id"]: "开头摘要"})
    changed = store.set_untitled_summaries(key, **args)
    assert store.set_untitled_summaries(key, **args) == changed
    assert changed["current_revision"] == 2
    assert changed["day"] == "2030-11-23"
    current = store.read(key, owner_id="fixture-owner")
    assert current["revision"]["body_md"] == body
    assert current["revision"]["body_sha256"] == old["revision"]["body_sha256"]
    assert current["revision"]["actor"] == "backfill"
    assert current["sections"] == [
        dict(first, revision=2, summary="开头摘要"), dict(titled, revision=2)
    ]
    assert store.read(key, owner_id="fixture-owner", revision=1)["sections"] == old["sections"]
    with store.transaction() as db:
        assert [tuple(r) for r in db.execute(
            "SELECT revision, op FROM change_log WHERE impression_id=? ORDER BY seq", (key,)
        )] == [(1, "upsert"), (2, "upsert")]

    with pytest.raises(RevisionConflict):
        store.set_untitled_summaries(key, owner_id="fixture-owner", expected_updated_at=row["updated_at"],
                                    summaries={first["section_id"]: "旧修订"})
    with pytest.raises(ValueError, match="existing summary"):
        store.set_untitled_summaries(key, owner_id="fixture-owner", expected_updated_at=changed["updated_at"],
                                    summaries={first["section_id"]: "覆盖"})

    later = store.edit(key, owner_id="fixture-owner", expected_updated_at=changed["updated_at"], title="新篇名")
    assert store.read(key, owner_id="fixture-owner")["sections"][0]["summary"] == "开头摘要"
    store.edit(key, owner_id="fixture-owner", expected_updated_at=later["updated_at"],
               body_md=body.replace("开头", "新正文"))
    assert store.read(key, owner_id="fixture-owner")["sections"][0]["summary"] is None
