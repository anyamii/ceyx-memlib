import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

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
    server = FastMCP()
    (tmp_path / "different-stem.md").write_text('---\nname:"sample"\n---\n# Card')
    (tmp_path / "plain.md").write_text("---\nname: sample plain # comment\n---\n")
    (tmp_path / "invalid.md").write_bytes(b"---\nname: invalid\n---\n\xff")
    tools = CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None, owner="fixture-owner")
    tools.register(server)

    def call(name, **kwargs):
        result = asyncio.run(server.call_tool("ceyx_" + name, kwargs))
        return result[0].text

    return path, call


def test_uninitialized(ceyx):
    path, call = ceyx
    assert call("list", **{"from": "2030-11-24", "to": "2030-11-24"}) == "Ceyx 正本未初始化"
    assert not path.exists()


def test_tools(ceyx):
    path, call = ceyx
    store = CeyxStore(path)
    store.initialize()

    def invoke(name, **args):
        return json.loads(call(name, **args))

    scene = invoke("write_scene", content="## One\n> 摘要：Short\nBody", title="2030年11月24日 日印象", cues=["test"])
    assert scene["day"] == "2030-11-24"
    section, = scene["sections"]
    assert section["summary"] == "Short"
    ids = dict(id=scene["id"], section_id=section["section_id"])
    assert invoke("list", **{"from": scene["day"], "to": scene["day"]}) == [scene]
    with store.transaction(write=True) as db:
        db.execute("INSERT INTO legacy_ids VALUES ('fixture-source','scene','42',?,'2030-11-24',1,'active','{}')",
                   (scene["id"],))
    assert invoke("read", id=42)["body_md"].endswith("Body")
    assert invoke("bind_evidence", **ids, message_ids=[12]) == scene
    evidence, = invoke("read", id=scene["id"], with_evidence=True)["evidence"]
    assert (evidence["origin"], evidence["certainty"], evidence["message_id"]) == ("manual", "pinned", "12")
    assert invoke("link_card", **ids, card_name="sample", reason="reason") == scene
    assert invoke("link_card", **ids, card_name="missing", reason="reason") == {"error": "线卡不存在"}
    assert invoke("skip_card", **ids, reason="uncertain", detail="detail") == scene
    with store.transaction() as db:
        assert db.execute("SELECT judged_by FROM card_links").fetchone()[0] == "fixture-owner"
        assert db.execute("SELECT judged_by FROM card_link_skips").fetchone()[0] == "fixture-owner"
    edit = invoke("edit_scene", id=scene["id"], expected_updated_at=scene["updated_at"], title="New")
    assert edit["revision"] == 2
    assert invoke("read", id=scene["id"], revision=1)["title"] == scene["title"]
    conflict = invoke("set_status", id=scene["id"], expected_updated_at=scene["updated_at"], status="archived")
    assert conflict == dict(error="revision_conflict", id=scene["id"], revision=2, updated_at=edit["updated_at"])
    assert invoke("set_status", id=scene["id"], expected_updated_at=edit["updated_at"], status="archived")["status"] == "archived"


def test_set_lead_summary(ceyx):
    path, call = ceyx
    store = CeyxStore(path)
    store.initialize()

    def invoke(name, **args):
        return json.loads(call(name, **args))

    body = "Opening paragraph.\n\n## Heading\nTitled section."
    scene = invoke("write_scene", content=body, cues=[])
    lead, titled = scene["sections"]
    assert lead["heading"] is None
    assert lead["summary"] is None
    assert titled["heading"] == "Heading"
    args = dict(id=scene["id"], expected_updated_at=scene["updated_at"])
    lead_id = lead["section_id"]
    summary = "Opening summary"

    assert invoke("set_lead_summary", **args, summaries={lead_id: ""}) == {
        "error": "expected nonempty untitled section summaries",
    }
    assert invoke("set_lead_summary", **args, summaries={titled["section_id"]: summary}) == {
        "error": f"missing untitled section or existing summary: {titled['section_id']}",
    }

    result = invoke("set_lead_summary", **args, summaries={lead_id: summary})
    assert result["revision"] == scene["revision"] + 1
    assert result["sections"] == [dict(lead, summary=summary), titled]
    current = invoke("read", id=scene["id"])
    assert current["body_md"] == body
    assert current["sections"] == result["sections"]
    assert invoke("read", id=scene["id"], revision=scene["revision"])["sections"] == scene["sections"]

    assert invoke("set_lead_summary", id=scene["id"], expected_updated_at=result["updated_at"],
                  summaries={lead_id: "Replacement"}) == {
        "error": f"missing untitled section or existing summary: {lead_id}",
    }
    assert invoke("read", id=scene["id"]) == current

    saved_lead = store.read(scene["id"], owner_id="fixture-owner")["sections"][0]
    assert saved_lead["summary"] == summary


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

    tools = CeyxTools(ExistingCeyxStore(path), path.parent, lambda ids: None, owner="fixture-owner")
    ctx = SimpleNamespace(request_context=SimpleNamespace(meta=SimpleNamespace(toolUseId="stable-tool-use")))
    first = tools.ceyx_write_scene("Retry me", [], date="2030-11-24", ctx=ctx)
    assert tools.ceyx_write_scene("Retry me", [], date="2030-11-24", ctx=ctx) == first
    assert "operation_id already used" in tools.ceyx_write_scene("Changed", [], date="2030-11-24", ctx=ctx)[0].text


def test_auto_card_link_preserves_source_and_is_idempotent(ceyx):
    path, call = ceyx
    store = CeyxStore(path)
    store.initialize()
    scene = json.loads(call("write_scene", content="Sample sentence.", cues=[]))
    args = dict(id=scene["id"], section_id=scene["sections"][0]["section_id"],
                card_name="sample", source="auto-p190", reason="Sample sentence.")
    tools = CeyxTools(ExistingCeyxStore(path), path.parent, lambda ids: None, owner="fixture-owner")
    stale = SimpleNamespace(request_context=SimpleNamespace(meta=SimpleNamespace(p190Revision=2)))
    assert "error" in json.loads(tools.ceyx_link_card(**args, ctx=stale)[0].text)
    assert json.loads(call("link_card", **args)) == scene
    assert json.loads(call("link_card", **dict(args, reason="Retry"))) == scene
    with store.transaction() as db:
        rows = db.execute("SELECT origin, judged_by, reason FROM card_links").fetchall()
        assert [tuple(row) for row in rows] == [("auto", "auto-p190", "Sample sentence.")]



def test_manual_attachments_are_idempotent(ceyx):
    path, call = ceyx
    store = CeyxStore(path)
    store.initialize()
    scene = json.loads(call("write_scene", content="Sample sentence.", cues=[]))
    ids = dict(id=scene["id"], section_id=scene["sections"][0]["section_id"])
    for _ in range(2):
        assert json.loads(call("link_card", **ids, card_name="sample plain", reason="Reference")) == scene
        assert json.loads(call("bind_evidence", **ids, message_ids=[12, 12])) == scene
        assert json.loads(call("bind_evidence", id=scene["id"], message_ids=[12])) == scene
    assert json.loads(call("link_card", **ids, card_name="invalid", reason="Reference")) == {
        "error": "线卡不存在",
    }
    with store.transaction() as db:
        assert db.execute("SELECT count(*) FROM card_links").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM evidence").fetchone()[0] == 2
