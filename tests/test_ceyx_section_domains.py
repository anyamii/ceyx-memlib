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


@pytest.mark.parametrize(
    ("old_public", "new_public"), [("TBD", "TBD"), ("Hello", "New public")],
    ids=["A-copy-public-body", "B-no-cross-title-stealing"],
)
def test_same_title_section_keeps_its_id_and_domain(tmp_path, old_public, new_public):
    store = CeyxStore(tmp_path / "scene.db")
    store.initialize()
    owner = {"owner_id": "fixture-owner"}
    first = store.write(**owner, day="2030-01-01", cues=[],
                        body_md=f"## Public\n{old_public}\n## Secret\nPrivate diary",
                        section_domains={"Secret": "intimacy"})
    original = store.read(first["id"], **owner)["sections"]
    store.edit(first["id"], **owner, expected_updated_at=first["updated_at"],
               body_md=f"## Public\n{new_public}\n## Secret\n{old_public}")
    revised = store.read(first["id"], **owner)["sections"]
    assert [(row["section_id"], row["domain"]) for row in revised] == [
        (row["section_id"], row["domain"]) for row in original
    ]


@pytest.fixture
def mixed_duplicate_scene(tmp_path):
    path = tmp_path / "scene.db"
    CeyxStore(path).initialize()
    tools = CeyxTools(ExistingCeyxStore(path), tmp_path, lambda ids: None, owner="fixture-owner")
    first = call(tools.ceyx_write_scene, date="2030-01-01", cues=[],
                 content="Lead\n## Notes\nDiary\n## Notes\nWalk\n## Unrelated\nAnother diary",
                 section_domains={"Unrelated": "intimacy"})
    labeled = call(tools.ceyx_set_section_domain, id=first["id"],
                   expected_updated_at=first["updated_at"],
                   domains={first["sections"][1]["section_id"]: "intimacy"})
    return tools, dict(id=first["id"], expected_updated_at=labeled["updated_at"])


def test_ambiguous_duplicates_have_a_working_confirmation_with_edited_lead(mixed_duplicate_scene):
    tools, args = mixed_duplicate_scene
    rejected = call(tools.ceyx_edit_scene, **args,
                    content="New lead\n## Notes\nNew diary\n## Notes\nNew walk\n## Unrelated\nAnother diary")
    assert "distinct titles" in str(rejected["error"])
    confirmed = call(tools.ceyx_edit_scene, **args,
                     content="New lead\n## Personal\nNew diary\n## Notes\nNew walk\n## Unrelated\nAnother diary",
                     section_domains={"Personal": "intimacy", "Notes": "general"})
    assert [row["domain"] for row in confirmed["sections"]] == [
        "general", "intimacy", "general", "intimacy",
    ]


def test_ambiguous_confirmation_cannot_relabel_unrelated_section(mixed_duplicate_scene):
    tools, args = mixed_duplicate_scene
    before = call(tools.ceyx_read, id=args["id"])
    content = "New lead\n## Personal\nNew diary\n## Notes\nNew walk\n## Unrelated\nChanged diary"
    rejected = call(tools.ceyx_edit_scene, **args, content=content,
                    section_domains={"Personal": "intimacy", "Notes": "general", "Unrelated": "general"})
    assert "use section_id" in str(rejected["error"])
    assert call(tools.ceyx_read, id=args["id"]) == before
    confirmed = call(tools.ceyx_edit_scene, **args, content=content,
                     section_domains={"Personal": "intimacy", "Notes": "general"})
    assert confirmed["sections"][-1] == before["sections"][-1]


def test_inherited_intimacy_requires_id_confirmation_before_scene_domain_change(tmp_path):
    store = CeyxStore(tmp_path / "scene.db")
    store.initialize()
    owner = {"owner_id": "fixture-owner"}
    first = store.write(**owner, day="2030-01-01", cues=[], body_md="Lead", domain="intimacy")
    original = store.read(first["id"], **owner)
    args = dict(**owner, expected_updated_at=first["updated_at"])
    lead = original["sections"][0]["section_id"]
    with pytest.raises(ValueError, match=lead):
        store.edit(first["id"], **args, domain="general")
    assert store.read(first["id"], **owner) == original
    confirmed = store.set_section_domains(first["id"], **args, domains={lead: "general"})
    store.edit(first["id"], **owner, expected_updated_at=confirmed["updated_at"], domain="general")
    assert store.read(first["id"], **owner)["sections"][0]["domain"] == "general"


def test_section_domain_properties(tmp_path):
    from random import Random

    random = Random(356)
    store = CeyxStore(tmp_path / "properties.db")
    store.initialize()
    owner = {"owner_id": "fixture-owner"}
    accepted = rejected = 0

    def markdown(parts):
        return "\n".join(body if title is None else f"## {title}\n{body}" for title, body in parts)

    for _ in range(2400):
        titles = random.choices(["Notes", "Walk", "Reading"], k=random.randint(2, 6))
        parts = [(title, random.choice(["TBD", "Book", "Basil", ""])) for title in titles]
        if random.getrandbits(1):
            parts.insert(0, (None, "Lead"))
        first = store.write(**owner, day="2030-01-01", cues=[], body_md=markdown(parts),
                            domain=random.choice(["general", "intimacy"]))
        rows = store.read(first["id"], **owner)["sections"]
        labels = {row["section_id"]: random.choice(["intimacy", "general", None]) for row in rows}
        labeled = store.set_section_domains(first["id"], **owner, domains=labels,
                                            expected_updated_at=first["updated_at"])
        before = store.read(first["id"], **owner)
        changed = parts.copy()
        for _ in range(random.randint(1, 5)):
            operation = random.choice(["rename", "edit", "swap", "delete", "add"])
            if operation == "add":
                changed.append((random.choice(["Notes", "Garden"]), random.choice(["TBD", "New"])))
            elif changed:
                index = random.randrange(len(changed))
                title, body = changed[index]
                if operation == "rename" and title is not None:
                    changed[index] = (random.choice(["Notes", "Workshop", "Walk"]), body)
                elif operation == "edit":
                    changed[index] = (title, random.choice(["TBD", "Replacement", "Book"]))
                elif operation == "swap":
                    other = random.randrange(len(changed))
                    other_title, other_body = changed[other]
                    changed[index], changed[other] = (title, other_body), (other_title, body)
                elif operation == "delete":
                    del changed[index]
        try:
            store.edit(first["id"], **owner, expected_updated_at=labeled["updated_at"],
                       body_md=markdown(changed), domain=random.choice(["general", "intimacy"]))
        except ValueError as error:
            assert "section_id" in str(error)
            assert store.read(first["id"], **owner) == before
            rejected += 1
            continue
        after = store.read(first["id"], **owner)
        private = [row for row in before["sections"] if row["domain"] == "intimacy"]
        current = {row["section_id"]: row for row in after["sections"]}
        assert len(private) <= sum(row["domain"] == "intimacy" for row in current.values())
        for row in private:
            if row["section_id"] in current:
                assert current[row["section_id"]]["domain"] == "intimacy"
            else:
                assert any(
                    candidate["domain"] == "intimacy" and candidate["heading"] != row["heading"]
                    and candidate["body_md"].split() == row["body_md"].split()
                    for candidate in current.values()
                )
        accepted += 1
    print(f"2400 revisions: {accepted} accepted, {rejected} rejected atomically")
    assert accepted and rejected


def test_private_body_cannot_move_into_existing_general_section(tmp_path):
    store = CeyxStore(tmp_path / "scene.db")
    store.initialize()
    owner = {"owner_id": "fixture-owner"}
    first = store.write(**owner, day="2030-01-01", cues=[],
                        body_md="## Public\nGarden\n## Private\nDiary",
                        section_domains={"Private": "intimacy"})
    args = dict(**owner, expected_updated_at=first["updated_at"])
    before = store.read(first["id"], **owner)
    with pytest.raises(ValueError, match="copy an intimacy body"):
        store.edit(first["id"], **args, body_md="## Public\nDiary\n## Private\nGarden")
    assert store.read(first["id"], **owner) == before
