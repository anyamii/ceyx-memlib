import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from mcp.server.fastmcp import FastMCP
import pytest

from ceyx.integrations.mcp_tools import CeyxTools, ExistingCeyxStore
from ceyx.scene_store import CeyxStore


@pytest.fixture
def ceyx(tmp_path):
    path = tmp_path / "test.db"
    server = FastMCP()
    (tmp_path / "different-stem.md").write_text('---\nname:"sample"\n---\n# Card')
    tools = CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None)
    tools.register(server)

    def call(name, **kwargs):
        result = asyncio.run(server.call_tool("ceyx_" + name, kwargs))
        return result[0].text

    return path, call


def test_uninitialized(ceyx):
    path, call = ceyx
    assert call("list", **{"from": "2030-05-24", "to": "2030-05-24"}) == "Ceyx 正本未初始化"
    assert not path.exists()


def test_tools(ceyx):
    path, call = ceyx
    store = CeyxStore(path)
    store.initialize()

    def invoke(name, **args):
        return json.loads(call(name, **args))

    scene = invoke("write_scene", content="## One\n> 摘要：Short\nBody", title="2030年5月24日 日印象", cues=["test"])
    assert scene["day"] == "2030-05-24"
    section, = scene["sections"]
    assert section["summary"] == "Short"
    ids = dict(id=scene["id"], section_id=section["section_id"])
    assert invoke("list", **{"from": scene["day"], "to": scene["day"]}) == [scene]
    with store.transaction(write=True) as db:
        db.execute("INSERT INTO legacy_ids VALUES ('legacy','scene','42',?,'2030-05-24',1,'active','{}')",
                   (scene["id"],))
    assert invoke("read", id=42)["body_md"].endswith("Body")
    assert invoke("bind_evidence", **ids, message_ids=[12, "12"]) == scene
    evidence, = invoke("read", id=scene["id"], with_evidence=True)["evidence"]
    assert (evidence["origin"], evidence["certainty"], evidence["message_id"]) == ("manual", "pinned", "12")
    assert invoke("link_card", **ids, card_name="sample", reason="reason") == scene
    assert invoke("link_card", **ids, card_name="missing", reason="reason") == {"error": "线卡不存在"}
    assert invoke("skip_card", **ids, reason="uncertain", detail="detail") == scene
    with store.transaction() as db:
        assert db.execute("SELECT judged_by FROM card_links").fetchone()[0] == "example-owner"
        assert db.execute("SELECT judged_by FROM card_link_skips").fetchone()[0] == "example-owner"
    with store.transaction(write=True) as db:
        db.execute("UPDATE impression_revisions SET metadata_json=? WHERE impression_id=? AND revision=1",
                   (json.dumps({"source": "fixture"}), scene["id"]))
    edit = invoke("edit_scene", id=scene["id"], expected_updated_at=scene["updated_at"], title="New")
    assert edit["revision"] == 2
    with store.transaction() as db:
        assert db.execute("SELECT section_revision FROM card_links ORDER BY section_revision").fetchall()[1][0] == 2
        assert db.execute("SELECT section_revision FROM card_link_skips ORDER BY section_revision").fetchall()[1][0] == 2
    assert store.read(scene["id"], owner_id="example-owner")["revision"]["metadata"] == {"source": "fixture"}
    assert invoke("read", id=scene["id"], revision=1)["title"] == scene["title"]
    conflict = invoke("set_status", id=scene["id"], expected_updated_at=scene["updated_at"], status="archived")
    assert conflict == dict(error="revision_conflict", id=scene["id"], revision=2, updated_at=edit["updated_at"])
    archived = invoke("set_status", id=scene["id"], expected_updated_at=edit["updated_at"], status="archived")
    assert archived["status"] == "archived"
    deleted = invoke("set_status", id=scene["id"], expected_updated_at=archived["updated_at"], status="deleted")
    assert deleted["status"] == "deleted"
    assert invoke("bind_evidence", **ids, message_ids=[13], expected_revision=deleted["revision"]) == {
        "error": "场景已删除",
    }


def test_concurrent_edit_and_operation_replay(ceyx):
    path, call = ceyx
    CeyxStore(path).initialize()
    scene = json.loads(call("write_scene", content="Original", cues=[]))

    def edit(content):
        return json.loads(call("edit_scene", id=scene["id"], expected_updated_at=scene["updated_at"], content=content))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(edit, ["First", "Second"]))
    assert sorted(result.get("error", "") for result in results) == ["", "revision_conflict"]
    assert {result["revision"] for result in results} == {2}

    tools = CeyxTools(ExistingCeyxStore(path), path.parent, lambda ids: None)
    ctx = SimpleNamespace(request_context=SimpleNamespace(meta=SimpleNamespace(toolUseId="stable-tool-use")))
    first = tools.ceyx_write_scene("Retry me", [], date="2030-05-24", ctx=ctx)
    assert tools.ceyx_write_scene("Retry me", [], date="2030-05-24", ctx=ctx) == first
    assert "operation_id already used" in tools.ceyx_write_scene("Changed", [], date="2030-05-24", ctx=ctx)[0].text
