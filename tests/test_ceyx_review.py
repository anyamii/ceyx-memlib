"""Regression coverage for external review cases using synthetic scenes."""
from datetime import datetime
import json

import pytest

from ceyx import CeyxStore, RevisionConflict
from ceyx.date_recall import date_ranges
from ceyx.pipeline import recall_scenes
from ceyx.semantic import Semantic
from eval import exam
from eval.usage import JudgeValidationError, validate
from integrations.attached_cards import attached_cards
from integrations.mcp_tools import CeyxTools, ExistingCeyxStore
from integrations.relay import Relay

OWNER = "review-synthetic"
NOW = datetime.fromisoformat("2030-05-05T12:00:00+00:00")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ("CEYX_EMBEDDER", "CEYX_RERANKER", "CEYX_VECTOR_CACHE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def db(tmp_path):
    store = CeyxStore(tmp_path / "review.sqlite3")
    store.initialize()
    return store


def add(db, title, body, day="2030-05-01", cues=()):
    return db.write(owner_id=OWNER, title=title, body_md=body, day=day, cues=list(cues))


def find(db, question, now=NOW, messages=None):
    def resolve(owner, mid):
        assert owner == OWNER
        return messages.get(mid)
    return recall_scenes(db, OWNER, question, now, semantic=Semantic(),
                         resolve_quote=resolve if messages is not None else None)


def ids(result):
    return [item["id"] for item in result.items]


def get(db, item):
    return db.read(item["id"], owner_id=OWNER, with_evidence=True)


def edit(db, item, **fields):
    return db.edit(item["id"], owner_id=OWNER,
                   expected_updated_at=item["updated_at"], **fields)


def message(text):
    return dict(text=text, timestamp="2030-05-01T09:00:00+00:00",
                speaker="User", safe=True, variant_active=1)


def mcp(db, messages=None):
    def verify(keys):
        if not messages or not all(k in messages for k in keys):
            raise ValueError("Unknown synthetic message")
    return CeyxTools(ExistingCeyxStore(db.path), db.path.parent, verify, owner_id=OWNER)


def unpack(response):
    return json.loads(response[0].text)


def test_control_known_fact_and_explicit_date(db):
    item = add(db, "Python migration", "Python environment ready.", "2030-05-03")
    assert ids(find(db, "还记得5月3日装的 Python 吗？")) == [item["id"]]
    assert not find(db, "还记得5月2日装的 Python 吗？").items


def test_control_stale_write_without_historical_read(db):
    item = add(db, "Plan", "The location is London.")
    edit(db, item, body_md="The location is Tokyo.")
    with pytest.raises(RevisionConflict):
        edit(db, item, body_md="An outdated note.")


def test_control_unchanged_item_cools_down(db):
    item = add(db, "Interview in London", "My interview is in London.")
    items = find(db, "Where is my interview?").items
    relay = Relay()
    assert relay.deliver(items)[1][0]["id"] == item["id"]
    assert not relay.deliver(items)[1]


def test_01_changed_date_survives_near_duplicate_filter(db):
    for index, day in enumerate((16, 18), 1):
        body = (f"The graduation interview for the internship has been scheduled for "
                f"the {day}th of May at noon in the west building.")
        latest = add(db, f"Internship interview on May {day}", body, f"2030-05-0{index}")
    result = find(db, "When is my internship interview?")
    assert latest["id"] in ids(result), [r["summary"] for r in result.items]


def test_02_corrected_fact_can_pass_cooldown(db):
    relay = Relay()
    item = add(db, "Interview in London", "My interview is in London.")
    q = "Where is my interview?"
    assert "London" in relay.deliver(find(db, q).items)[0]
    edit(db, item, title="Interview in Tokyo", body_md="My interview is in Tokyo.")
    revised = find(db, q).items
    assert any("Tokyo" in i["summary"] for i in revised)
    assert "Tokyo" in relay.deliver(revised)[0], "修正已进候选，同一 Relay 未递出新地点"


def test_03_historical_read_cannot_silently_overwrite_newer_body(db):
    item = add(db, "Plan", "Interview in London.")
    edit(db, item, body_md="Interview in Tokyo.")
    tools = mcp(db)
    history = unpack(tools.ceyx_read(item["id"], revision=1))
    assert history["body_md"] == "Interview in London."
    if history.get("updated_at"):
        unpack(tools.ceyx_edit_scene(item["id"], history["updated_at"],
                                     content=history["body_md"] + " Bring notes."))
    assert get(db, item)["revision"]["body_md"] == "Interview in Tokyo."


def test_04_delayed_binding_must_not_move_to_rewritten_section(db):
    messages = {"m1": message("My interview is in London.")}
    tools = mcp(db, messages)
    item = add(db, "Interview in London", "## Plan\nMy interview is in London.")
    previous_section = get(db, item)["sections"][0]["section_id"]
    edit(db, item, title="Interview in Tokyo", body_md="## Plan\nMy interview is in Tokyo.")
    # 模拟基于旧内容排队的任务。它只持有旧节 ID，没有读过新版。
    tools.ceyx_bind_evidence(item["id"], ["m1"], section_id=previous_section)
    bound = [r["message_id"] for r in get(db, item)["evidence"] if r["certainty"] == "pinned"]
    block, _ = Relay().deliver(find(db, "Where is my interview?", messages=messages).items)
    assert "m1" not in bound and "London" not in block, block


def test_05_no_podcast_quote_for_internship_question(db):
    texts = ["My internship interview is in Tokyo.", "The podcast interview is in London."]
    item = add(db, "Monday", f"## Internship\n{texts[0]}\n\n## Podcast\n{texts[1]}")
    messages = {f"m{i}": message(t) for i, t in enumerate(texts)}
    tools = mcp(db, messages)
    for mid, section in zip(messages, get(db, item)["sections"], strict=True):
        result = unpack(tools.ceyx_bind_evidence(item["id"], [mid], section_id=section["section_id"]))
        assert "error" not in result
    r = find(db, "Where is my internship interview?", messages=messages)
    text, _ = Relay().deliver(r.items)
    assert "Tokyo" in text and "London" not in text, text


def test_06_cosmetic_title_edit_keeps_verified_evidence(db):
    item = add(db, "Monday", "## Interview\nMy interview is in Tokyo.")
    tools = mcp(db, {"m1": message("My interview is in Tokyo.")})
    section = get(db, item)["sections"][0]["section_id"]
    tools.ceyx_bind_evidence(item["id"], ["m1"], section_id=section)
    before = get(db, item)
    assert [e["message_id"] for e in before["evidence"]] == ["m1"]
    edit(db, item, title="Monday recap")
    after = get(db, item)
    assert before["revision"]["body_sha256"] == after["revision"]["body_sha256"]
    assert [e["message_id"] for e in after["evidence"]] == ["m1"]


def test_07_python_version_does_not_force_march_12(db):
    item = add(db, "Python migration", "The environment uses Python 3.12 and pandas.",
               "2030-05-03")
    assert item["id"] in ids(find(db, "之前装的 Python 版本"))
    assert item["id"] in ids(find(db, "之前装的 Python 3.12"))


def test_08_no_artificial_utc_cutoff_for_day_records(db):
    item = add(db, "Python migration", "The environment uses Python.", "2030-05-03")
    # 这条记录在两次查询之前就已写入。此用例选择允许召回当日已可见的记录。
    early = datetime.fromisoformat("2030-05-03T07:59:59+08:00")
    late = datetime.fromisoformat("2030-05-03T08:00:01+08:00")
    assert item["id"] in ids(find(db, "Python", late))
    assert item["id"] in ids(find(db, "Python", early))


def test_09_rerank_cannot_change_first_pass_grade(db, monkeypatch):
    words = ("Orchard", "Forest", "Pond", "Moonlight", "Ocean", "Skyscraper")
    for n, word in enumerate(words, 1):
        last = add(db, word, f"Gallery exhibit {word}", f"2030-04-0{n}")
    seen = []

    class ReverseOrder(Semantic):
        def rerank(self, query, documents):
            seen.extend(documents)
            return list(reversed(range(len(documents))))

    def synthetic_seed(path):
        # 用六条不同正文替换考卷自带的两条，仍使用其题目标签映射。
        return db, last["id"]

    monkeypatch.setattr(exam, "seed", synthetic_seed)
    monkeypatch.setattr(exam, "OWNER", OWNER)
    monkeypatch.setattr(exam, "NOW", NOW)
    question = json.dumps(dict(id="rerank", query="Gallery exhibit", expected="observatory"))
    before, = exam.run([question])
    assert not before["first"]

    def with_reverse(scenes, owner, query, now, **kwargs):
        return recall_scenes(scenes, owner, query, now,
                             semantic=ReverseOrder(reranker="in-memory"), **kwargs)

    monkeypatch.setattr(exam, "recall_scenes", with_reverse)
    after, = exam.run([question])
    assert len(seen) == 6 and "Skyscraper" in seen[-1], seen
    assert after["final"], after
    assert not after["first"], (before, after)


def test_10_replay_cannot_see_future_thread_card(db, tmp_path):
    item = add(db, "Observatory", "The observatory is ready.")
    aliases = tmp_path / "example.json"
    aliases.write_text(json.dumps([dict(card="observatory.md", surface=["observatory"])]),
                       encoding="utf-8")
    (tmp_path / "observatory.md").write_text(
        '---\nname: "observatory"\nsummary: "Inspection passed"\n'
        'next: "Begin operation"\nupdated_at: "2030-05-05"\n---\n', encoding="utf-8")
    at = datetime.fromisoformat("2030-05-02T12:00:00+00:00")
    result = find(db, "Observatory", at)
    assert ids(result) == [item["id"]]
    cards = attached_cards(result.items, result.pack.debug, aliases_path=aliases,
                           threads_dir=tmp_path)
    block, _ = Relay().deliver(result.items, cards={item["id"]: cards[0]}, today=at.date())
    assert "Inspection passed" not in block, block


def test_11_judge_cannot_use_whitespace_as_evidence():
    turns = [dict(turn_id="t", reply_text="All good", cards=[dict(card_id="c", text="Tokyo")])]
    judgments = [dict(turn_id="t", card_id="c", label="used_unique", misled=True, evidence=" ")]
    try:
        result = validate(turns, judgments)
    except JudgeValidationError:
        return
    card = result[0]["cards"][0]
    assert card["label"] != "used_unique" and not card["misled"], card


def test_12_distinctive_title_and_cue_retrieve_the_scene(db):
    item = add(db, "Python migration", "The environment uses Python.", cues=["Mercury"])
    matched = {q: item["id"] in ids(find(db, q)) for q in ("Python", "migration", "Mercury")}
    assert all(matched.values()), matched


def test_13_short_ack_avoids_per_scene_reads(db, monkeypatch):
    for n in range(8):
        add(db, f"Log {n}", f"Synthetic entry {n}")
    reads = []
    original = db.read

    def track(*args, **kwargs):
        reads.append(args[0] if args else kwargs.get("identifier"))
        return original(*args, **kwargs)

    monkeypatch.setattr(db, "read", track)
    result = find(db, "ok")
    assert not result.items
    assert len(reads) == 0, f"短回执仍逐条读取了 {len(reads)} 个场景"


@pytest.mark.parametrize(("query", "expected_day"), [
    ("9.2", "2030-09-02"),
    ("8.3", "2030-08-03"),
    ("Python 3.12 装于 9.2", "2030-09-02"),
    ("GPT-6.2 版本 9.2", None),
    ("Python 2030.09.02", "2030-09-02"),
])
def test_version_prefix_preserves_other_calendar_dates(query, expected_day):
    today = NOW.date().replace(month=12)
    primary, _ = date_ranges(query, today)
    assert (primary[0].isoformat() if primary else None) == expected_day


def test_binding_guard_uses_read_revision(db):
    tools = mcp(db, {"m1": message("The meeting moved.")})
    item = add(db, "Plan", "## Meeting\nThe meeting is planned.")
    prior = unpack(tools.ceyx_read(item["id"]))
    updated = edit(db, item, title="Meeting notes")
    current = unpack(tools.ceyx_read(item["id"]))
    section_id = prior["sections"][0]["section_id"]
    assert current["sections"][0]["section_id"] == section_id
    stale = unpack(tools.ceyx_bind_evidence(
        item["id"], ["m1"], section_id=section_id, expected_revision=prior["revision"],
    ))
    assert stale["error"] == "revision_conflict"
    stale_edit = unpack(tools.ceyx_edit_scene(
        item["id"], updated["updated_at"], content="Outdated meeting notes.",
        expected_revision=prior["revision"],
    ))
    assert stale_edit["error"] == "revision_conflict"
    bound = unpack(tools.ceyx_bind_evidence(
        item["id"], ["m1"], section_id=section_id, expected_revision=current["revision"],
    ))
    assert bound["revision"] == current["revision"]
    assert [row["message_id"] for row in get(db, item)["evidence"]] == ["m1"]
