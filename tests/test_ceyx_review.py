"""Regression coverage for external review cases using synthetic scenes."""
from contextlib import closing
from datetime import date, datetime
import json

import pytest

from ceyx import CeyxStore, RevisionConflict
from ceyx import entity_gate
from ceyx.date_recall import date_ranges, fallback_excerpt, time_range
from ceyx.inject import filter_pool
from ceyx.raw_sentence_lane import RawSentenceLane
from ceyx.index import EnglishTokenizer
from ceyx.pipeline import recall_scenes
from ceyx.recall import Options, Recall
from ceyx.semantic import Semantic
from ceyx.store import Store
from ceyx.eval import exam
from ceyx.eval.usage import JudgeValidationError, validate
from ceyx.integrations.attached_cards import attached_cards, attachment_visible
from ceyx.integrations.mcp_tools import CeyxTools, ExistingCeyxStore
from ceyx.integrations.relay import Relay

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
    edit(db, item, body_md="The location is Edinburgh.")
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
    edit(db, item, title="Interview in Edinburgh", body_md="My interview is in Edinburgh.")
    revised = find(db, q).items
    assert any("Edinburgh" in i["summary"] for i in revised)
    assert "Edinburgh" in relay.deliver(revised)[0], "修正已进候选，同一 Relay 未递出新地点"


def test_03_historical_read_cannot_silently_overwrite_newer_body(db):
    item = add(db, "Plan", "Interview in London.")
    edit(db, item, body_md="Interview in Edinburgh.")
    tools = mcp(db)
    history = unpack(tools.ceyx_read(item["id"], revision=1))
    assert history["body_md"] == "Interview in London."
    assert "updated_at" not in history
    assert "updated_at" not in db.read(item["id"], owner_id=OWNER, revision=1)
    current = get(db, item)
    assert "updated_at" not in db.read(item["id"], owner_id=OWNER, revision=current["current_revision"])
    stale = unpack(tools.ceyx_set_status(
        item["id"], current["updated_at"], "archived", expected_revision=1,
    ))
    assert stale["error"] == "revision_conflict"
    assert get(db, item)["revision"]["body_md"] == "Interview in Edinburgh."


def test_04_delayed_binding_must_not_move_to_rewritten_section(db):
    messages = {"m1": message("My interview is in London.")}
    tools = mcp(db, messages)
    item = add(db, "Interview in London", "## Plan\nMy interview is in London.")
    previous_section = get(db, item)["sections"][0]["section_id"]
    edit(db, item, title="Interview in Edinburgh", body_md="## Plan\nMy interview is in Edinburgh.")
    # 模拟基于旧内容排队的任务。它只持有旧节 ID，没有读过新版。
    stale = unpack(tools.ceyx_bind_evidence(item["id"], ["m1"], section_id=previous_section))
    assert stale["error"] == "revision_conflict"
    bound = [r["message_id"] for r in get(db, item)["evidence"] if r["certainty"] == "pinned"]
    block, _ = Relay().deliver(find(db, "Where is my interview?", messages=messages).items)
    assert "m1" not in bound and "London" not in block, block


def test_05_no_podcast_quote_for_internship_question(db):
    texts = ["My internship interview is in Edinburgh.", "The podcast interview is in London."]
    item = add(db, "Monday", f"## Internship\n{texts[0]}\n\n## Podcast\n{texts[1]}")
    messages = {f"m{i}": message(t) for i, t in enumerate(texts)}
    tools = mcp(db, messages)
    for mid, section in zip(messages, get(db, item)["sections"], strict=True):
        result = unpack(tools.ceyx_bind_evidence(item["id"], [mid], section_id=section["section_id"]))
        assert "error" not in result
    r = find(db, "Where is my internship interview?", messages=messages)
    text, _ = Relay().deliver(r.items)
    assert "Edinburgh" in text and "London" not in text, text


def test_06_cosmetic_title_edit_keeps_verified_evidence(db):
    item = add(db, "Monday", "## Interview\nMy interview is in Edinburgh.")
    tools = mcp(db, {"m1": message("My interview is in Edinburgh.")})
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
    future = add(db, "Python update", "Python tooling updated.", "2030-05-04")
    negative_zone = datetime.fromisoformat("2030-05-03T20:00:00-08:00")
    assert ids(find(db, "Python", negative_zone)) == [item["id"]]
    assert future["id"] in ids(find(db, "Python", NOW))
    with closing(Store(":memory:", tokenizer=EnglishTokenizer())) as store:
        store.put_impression("future", "2030-05-04", "Python", "Python tooling updated.")
        assert Recall(store, {}).query("Python", Options(vector=False), at=None)["items"]


def test_09_rerank_cannot_change_first_pass_grade(db, monkeypatch):
    words = ("Orchard", "Forest", "Pond", "Moonlight", "Ocean", "Skyscraper")
    for n, word in enumerate(words, 1):
        last = add(db, word, f"Gallery exhibit {word}", f"2030-04-0{n}")
    seen = []

    class ReverseOrder(Semantic):
        def rerank(self, query, documents):
            seen.extend(documents)
            return list(reversed(range(len(documents))))

    def synthetic_seed(path, corpus):
        # 用六条不同正文替换考卷自带的两条，仍使用其题目标签映射。
        return db, {"observatory": last["id"]}

    monkeypatch.setattr(exam, "seed_exam", synthetic_seed)
    monkeypatch.setattr(exam, "OWNER", OWNER)
    monkeypatch.setattr(exam, "NOW", NOW)
    question = json.dumps(dict(id="rerank", query="Gallery exhibit", expected="observatory", answer="Skyscraper"))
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
    assert cards == [None]
    later = find(db, "Observatory", NOW)
    cards = attached_cards(later.items, later.pack.debug, aliases_path=aliases,
                           threads_dir=tmp_path)
    card, = cards
    assert card and attachment_visible(card, NOW)
    block, delivered = Relay().deliver(result.items, cards={item["id"]: card}, today=at.date())
    assert delivered[0]["attached_card"] is None
    assert "Inspection passed" not in block
    block, delivered = Relay().deliver(later.items, cards={item["id"]: card}, today=NOW.date())
    assert delivered[0]["attached_card"] == card
    assert "Inspection passed" in block


@pytest.mark.parametrize("whitespace", [" ", "\t", "\n", "\u3000", " \t\n"])
def test_11_judge_cannot_use_whitespace_as_evidence(whitespace):
    turns = [dict(turn_id="t", reply_text="All good", cards=[dict(card_id="c", text="Edinburgh")])]
    judgments = [dict(turn_id="t", card_id="c", label="used_unique", misled=True, evidence=whitespace)]
    with pytest.raises(JudgeValidationError) as failure:
        validate(turns, judgments)
    assert failure.value.code == "invalid_evidence"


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
    ("12.13", "2030-12-13"),
    ("SQLite 3.12日", "2030-03-12"),
    ("4/16", "2030-04-16"),
])
def test_version_prefix_preserves_other_calendar_dates(query, expected_day):
    today = NOW.date().replace(month=12, day=31)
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



@pytest.mark.parametrize(("first", "second", "count"), [
    ("十六号", "十八号", 2),
    ("can", "can’t", 2),
    ("can", "can't", 2),
    ("can", "can", 1),
])
def test_01_long_near_duplicates_respect_fact_markers(first, second, count):
    common = "The internship interview is scheduled for the morning in the west building. " * 3
    with closing(Store(":memory:", tokenizer=EnglishTokenizer())) as store:
        for ident, marker in (("first", first), ("second", second)):
            store.put_impression(ident, "2030-05-01", "Interview", common + marker)
        hits = Recall(store, {}).query("internship interview", Options(vector=False))["items"]
        assert len(hits) == count


@pytest.mark.parametrize("changes", [
    {"day": "2030-05-03"},
    {"body_md": "Interview in Edinburgh."},
])
def test_02_date_or_body_change_alone_can_pass_cooldown(db, changes):
    item = add(db, "Interview", "Interview in London.")
    relay = Relay()
    assert relay.deliver(find(db, "Interview").items, today=NOW.date())[1]
    edit(db, item, **changes)
    assert relay.deliver(find(db, "Interview").items, today=NOW.date())[1]
    assert not relay.deliver(find(db, "Interview").items, today=NOW.date())[1]


def test_02_unchanged_scene_stays_cooled_across_fragments(db):
    add(db, "LongScene", "Orchard inspection complete.\n\nHarbor inspection complete.")
    first, = find(db, "Orchard").items
    second, = find(db, "Harbor").items
    assert first["id"] == second["id"]
    assert first["fragment_id"] != second["fragment_id"]
    relay = Relay()
    assert relay.deliver([first], today=NOW.date())[1]
    assert relay.deliver([second], today=NOW.date()) == ("", [])


@pytest.mark.parametrize(("body", "question", "quotes", "expected"), [
    ("## Podcast\nInterview in London.\n\n## Internship\nInterview in Edinburgh near west station harbor.",
     "internship interview", ["Interview in London.", "Interview in Edinburgh."], ["Interview in Edinburgh."]),
    ("## Internship\n\nMy interview is in Edinburgh.",
     "internship", ["Internship interview is in Edinburgh."], ["Internship interview is in Edinburgh."]),
    ("## A\n> 摘要：same\n\n## B\nsame",
     "B same", ["B wrong section.", "B correct section."], ["B correct section."]),
    ("## Orchard\nInterview in London.\n## Harbor\nInterview in Edinburgh.",
     "interview", ["Interview in London.", "Interview in Edinburgh."], []),
    ("## Orchard\nFruit inspection.\n## Harbor\nBoat inspection.",
     "Mercury", ["Mercury in London.", "Mercury in Edinburgh."], []),
])
def test_05_and_12_quotes_follow_fragment_sections(db, body, question, quotes, expected):
    item = add(db, "Monday", body, cues=["Mercury"])
    messages = {f"m{i}": message(text) for i, text in enumerate(quotes)}
    tools = mcp(db, messages)
    for mid, section in zip(messages, get(db, item)["sections"], strict=True):
        result = unpack(tools.ceyx_bind_evidence(item["id"], [mid], section_id=section["section_id"]))
        assert "error" not in result
    recalled, = find(db, question, messages=messages).items
    assert [quote["text"] for quote in recalled["bound_quotes"]] == expected


def test_06_partial_edit_only_keeps_unchanged_section_evidence(db):
    item = add(db, "Monday", "## Orchard\nFruit inspection.\n\n## Harbor\nBoat inspection.")
    tools = mcp(db, {"m1": message("Fruit inspection."), "m2": message("Boat inspection.")})
    for mid, section in zip(("m1", "m2"), get(db, item)["sections"], strict=True):
        result = unpack(tools.ceyx_bind_evidence(item["id"], [mid], section_id=section["section_id"]))
        assert "error" not in result
    edit(db, item, body_md="## Orchard\nFruit inspection.\n\n## Harbor\nShip inspection.")
    assert [binding["message_id"] for binding in get(db, item)["evidence"]] == ["m1"]


@pytest.mark.parametrize(('query', 'expected'), [
    ('What happened on 9.2?', '2026-09-02'),
    ('remember 5.3', '2026-05-03'),
    ('date: 9.2', '2026-09-02'),
    ('date:9.2', '2026-09-02'),
    ('meeting 5.3', '2026-05-03'),
    ('at 12.13', '2026-12-13'),
    ('since 4.16', '2026-04-16'),
    ('上次 meeting 9.2 聊了什么', '2026-09-02'),
    ('Python 3.12.5', None),
    ('v3.12', None),
    ('customTool 3.12', None),
    ('tool2 3.12', None),
    ('custom_tool 3.12', None),
    ('版号 3.12', None),
    ('Python 3.12', None),
    ('Python - 3.12', None),
    ('gpt-6.2', None),
    ('PyTorch 2.5', None),
    ('Go 1.22', None),
    ('CUDA 12.4', None),
    ('SQLite 3.12', None),
    ('iOS 11.2', None),
    ('3.12.5', None),
    ('3.12.5号', None),
    ('Gemini 2.5, Claude 3.5, v1.2.3, 版本 9.2, P263.4', None),
    ('Python 3.12，9.2 那天', '2026-09-02'),
    ('gpt-6.2，8.3 那天', '2026-08-03'),
    ('9.2', '2026-09-02'),
    ('8.3', '2026-08-03'),
    ('12.13', '2026-12-13'),
    ('4/16', '2026-04-16'),
    ('Go 4/16', '2026-04-16'),
    ('Go 12月13号', '2026-12-13'),
    ('Go 12.13日', '2026-12-13'),
    ('Go 12.13号', '2026-12-13'),
    ('Go 9.2号', '2026-09-02'),
])
def test_07_dotted_dates_and_version_prefixes_in_either_parser(query, expected):
    today = datetime.fromisoformat("2026-12-13").date()
    target = datetime.fromisoformat(expected).date() if expected else None
    assert date_ranges(query, today) == ((target, target) if target else None, None)
    assert time_range(query, today.isoformat())[:2] == (expected, expected)


def test_02_cooldown_compares_with_last_delivered_quote(db):
    item = add(db, "Interview", "Interview in Edinburgh.")
    recalled, = find(db, "Interview").items
    first = dict(recalled, bound_quotes=[dict(
        message_id="m1", section_id="s1", date="2030-05-01",
        rel_time="earlier", speaker="User", text="Interview in Edinburgh.",
    )])
    changed = dict(first, bound_quotes=[dict(first["bound_quotes"][0], speaker="Assistant")])
    relay = Relay()
    assert relay.deliver([first], today=NOW.date())[1][0]["id"] == item["id"]
    assert "Assistant" in relay.deliver([changed], today=NOW.date())[0]
    assert "User" in relay.deliver([first], today=NOW.date())[0]
    assert relay.deliver([first], today=NOW.date()) == ("", [])


def test_chinese_scene_and_bound_quote(db):
    item = add(db, "天文台望远镜校准", "望远镜在西穹顶完成校准。", cues=["望远镜"])
    section, = get(db, item)["sections"]
    messages = {
        "verified": dict(message("望远镜是在西穹顶校准的。"), timestamp="2030-05-01T09:00:00Z"),
        "naive": dict(message("望远镜校准已经完成。"), timestamp="2030-05-01T09:00:00"),
        "invalid": dict(message("望远镜需要校准。"), timestamp="invalid"),
        "missing": {"text": "望远镜要校准。", "speaker": "用户"},
    }
    assert "error" not in unpack(mcp(db, messages).ceyx_bind_evidence(
        item["id"], list(messages), section_id=section["section_id"],
    ))
    query = "望远镜在哪里校准的？"
    result = find(db, query, messages=messages)
    assert ids(result) == [item["id"]]
    assert [q["message_id"] for q in result.items[0]["bound_quotes"]] == ["verified"]
    block, _ = Relay().deliver(result.items)
    assert "望远镜在西穹顶完成校准。" in block
    assert messages["verified"]["text"] in block
    assert not recall_scenes(db, OWNER, query, NOW, tokenizer=EnglishTokenizer(),
                             semantic=Semantic()).items


def test_vector_only_hit_after_empty_bm25(db):
    class PerfectEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    item = add(db, "Observatory telescope", "Calibration at the west dome.")
    query = "stargazing optics"
    assert not find(db, query).items
    result = recall_scenes(db, OWNER, query, NOW, semantic=Semantic(embedder=PerfectEmbedder()))
    assert ids(result) == [item["id"]]
    assert result.pack.debug["semantic"]["vector_used"]


@pytest.mark.parametrize(("title", "body"), [
    ("fictional-private-cue observatory", "Ordinary observatory log."),
    ("Observatory", "Ordinary log with ｆｉｃｔｉｏｎａｌ-ｐｒｉｖａｔｅ-ｃｕｅ."),
])
def test_general_scene_screened_before_indexing(db, title, body):
    add(db, title, body, cues=["observatory"])
    safe = add(db, "Ordinary observatory", "The lens was cleaned.")
    assert ids(find(db, "observatory")) == [safe["id"]]


@pytest.mark.parametrize(('query', 'today', 'low', 'high'), [
    ('2025年5月1日', '2026-05-05', '2025-05-01', '2025-05-01'),
    ('2025/5/1', '2026-05-05', '2025-05-01', '2025-05-01'),
    ('2025.5.1', '2026-05-05', '2025-05-01', '2025-05-01'),
    ('12.25', '2026-05-05', '2025-12-25', '2025-12-25'),
    ('国庆去哪玩了', '2026-05-05', '2025-10-01', '2025-10-07'),
    ('跑了 3.5 公里', '2026-12-13', None, None),
    ('大概 3-5 天', '2026-12-13', None, None),
    ('吃掉 1/2 个苹果', '2026-12-13', None, None),
    ('Linux 6.12 发布了', '2026-12-13', None, None),
    ('考了 15/20 分，昨天发生了什么', '2026-05-05', '2026-05-04', '2026-05-04'),
    ('on-2026.5.1', '2026-12-13', '2026-05-01', '2026-05-01'),
    ('2/30，后来 3/1', '2026-05-05', '2026-03-01', '2026-03-01'),
    ('2/29', '2026-05-05', '2024-02-29', '2024-02-29'),
    ('3.5km', '2026-12-13', None, None),
    ('3-5%', '2026-12-13', None, None),
])
def test_shared_date_regressions(query, today, low, high):
    expected = tuple(map(date.fromisoformat, (low, high))) if low else None
    assert date_ranges(query, date.fromisoformat(today)) == (expected, None)
    assert time_range(query, today) == (low, high, 'anchored' if low else 'absent')


@pytest.mark.parametrize(('field', 'value'), [
    ('domain', 'intimacy'),
    ('title', 'fictional-private-cue'),
    ('section_title', 'fictional-private-cue'),
    ('quote', 'ｆｉｃｔｉｏｎａｌ-ｐｒｉｖａｔｅ-ｃｕｅ'),
])
def test_low_level_pool_and_date_fallback_classify(field, value):
    day = date(2026, 5, 5)
    ordinary = dict(id='ordinary', date=str(day), lane='diary', quote='orchid', summary='garden', score=1.0)
    restricted = {**ordinary, 'id': 'restricted', field: value}
    pool, _ = filter_pool([restricted, ordinary], set(), [], entity_policy=False,
                          intimacy_proactive_off=False)
    assert pool == [ordinary]
    removed = {row['id']: 'common_only' for row in (restricted, ordinary)}
    assert fallback_excerpt([restricted, ordinary], (day, day), set(), [], removed, 300) == (
        ordinary, 'garden')


@pytest.mark.parametrize(('denied', 'text', 'context'), [
    ({'current'}, 'orchid', 'garden'),
    ({'previous'}, 'orchid', 'garden'),
    (set(), 'fictional-private-cue', 'garden'),
    (set(), 'orchid', 'fictional-private-cue'),
])
def test_raw_lane_privacy_without_audit(denied, text, context):
    lane = RawSentenceLane.__new__(RawSentenceLane)
    lane.rank = lambda *args: ({0: 0.2}, [0.8])
    lane.rows = [dict(message_id='current', previous_opposite_id='previous', text=text)]
    lane.context = {'previous': context}
    lane.privacy_denied = denied
    assert lane.search('query', [1], None, set(), audit=None) is None
    audit = {}
    assert lane.search('query', [1], None, set(), audit=audit) is None
    assert audit == {'status': 'privacy_discard'}


def test_builtin_entities_use_card_cleaning(monkeypatch):
    monkeypatch.setattr(entity_gate, 'BUILTIN', ('ＯＲＣＨＩＤ',))
    gate = entity_gate.EntityGate([], {}, [], max_df_ratio=1, score_floor=0)
    assert gate.turn('orchid', []).primary == {'orchid': ('orchid',)}


@pytest.mark.parametrize("query, expected", [
    ("5.1 天气怎么样", "2026-05-01"),
    ("5.1 个人总结", "2026-05-01"),
    ("5.1 分享给你的歌", "2026-05-01"),
    ("5.1 周末去哪玩了", "2026-05-01"),
    ("5.1 米兰游记", "2026-05-01"),
    ("5.1 次日出发", "2026-05-01"),
    ("3.5 公里", None),
    ("3-5 天", None),
    ("1/2 个苹果", None),
    ("3.5 美元", None),
    ("延迟 1.27 s", None),
    ("HTTP 1.1 协议", None),
])
def test_quantity_units_and_calendar_dates(query, expected):
    today = datetime.fromisoformat("2026-05-05").date()
    target = datetime.fromisoformat(expected).date() if expected else None
    assert date_ranges(query, today) == ((target, target) if target else None, None)
    assert time_range(query, today.isoformat()) == (
        expected, expected, "anchored" if expected else "absent",
    )
