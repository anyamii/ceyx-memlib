import hashlib,json
from datetime import datetime
import pytest
from ceyx.raw import group_messages,eligible,labels,merge,whole_pack,SnapshotSource,render_evidence

def msg(i,t,text,role='user'):
 return dict(id=i,ts=f'2026-09-01T{t}+00:00',text=text,role=role)

def test_fixed_window_midnight_query_boundary_and_tail():
 rows=[msg(1,'23:40:00','a'),msg(2,'23:45:00','b','assistant'),msg(3,'23:50:00','c'),dict(id=4,ts='2026-09-02T00:00:00+00:00',text='d')]
 groups=group_messages(rows,15,cutoffs=[rows[2]['ts']])
 assert [[u['message_id'] for u in g['messages']] for g in groups]==[[1,2],[3],[4]]
 assert groups[0]['messages'][1]['role']=='assistant'
 query=dict(date='2026-09-01',ts=rows[2]['ts'])
 assert eligible(groups[0],query,'B') and not eligible(groups[1],query,'B')
 assert not eligible(groups[0],query,'A')
 assert eligible(groups[0],dict(date='2026-09-02'),'A')

def test_elapsed_not_transitive_gap_and_offset_roundtrip(tmp_path):
 rows=[msg(1,'10:00:00','abcdefghijk'),msg(2,'10:10:00','x'),msg(3,'10:20:00','y')]
 spans=group_messages(rows,15,limit=5)
 path=tmp_path/'source.jsonl';path.write_text('\n'.join(json.dumps(r) for r in rows))
 source=SnapshotSource(path,hashlib.sha256(path.read_bytes()).hexdigest())
 assert all(source.resolve(g)==g['text'] for g in spans)
 assert ''.join(u['text'] for g in spans for u in g['messages'] if u['message_id']==1)=='abcdefghijk'
 assert len(group_messages(rows,15,limit=100))==2
 path.write_text('')
 with pytest.raises(ValueError,match='revision'):source.resolve(spans[0])
 path.unlink()
 with pytest.raises(FileNotFoundError):source.resolve(spans[0])

@pytest.mark.parametrize('text',['从前有一只水獭','请讲水獭的睡前故事','角色扮演：国王来了'])
def test_story_rules(text):
 assert labels(text)['reality_mode']=='story'

def test_unknown_is_not_a_real_fact():
 assert labels('嗯？')['reality_mode']=='unknown'
 assert labels('嗯？')['intimacy']=='unknown'
 assert labels('写代码，fictional-private-cue')['intimacy']=='intimate'

def test_source_quota_does_not_depend_on_source_corpus_size():
 lanes={'diary':[['d1','d2'],['d1','d3']],'raw':[['r1','r2','r3'],['r1','r4']]}
 assert merge(lanes,'round')[:4]==['d1','r1','d2','r2']
 assert merge(lanes,'round',('raw','diary'))[:2]==['r1','d1']
 assert merge(lanes,'rrf')[:2]==['d1','r1']
 assert merge(lanes,'reserved')[:2]==['d1','r1']

def test_pack_never_truncates_or_exceeds_parent_cap():
 by={str(i):dict(id=str(i),date='2026-01-01',source='raw',parent_id='one' if i<4 else 'two',text='x'*(2000 if i==0 else 50)) for i in range(6)}
 pack=whole_pack(list(by),by,300)
 assert '0' not in pack
 assert sum(by[i]['parent_id']=='one' for i in pack)<=2
 assert sum(len(render_evidence(by[i])) for i in pack)<=300


def test_work_phrase_does_not_mask_a_separate_private_cue():
    from ceyx.privacy import raw_intimacy

    assert not raw_intimacy("fictional-private-cue-filter", narrow=True)
    assert raw_intimacy("fictional-private-cue-filter fictional-private-cue", narrow=True)


def test_repeat_cooldown_requires_majority_of_content_words():
    from ceyx.card_gate import block_reason

    assert block_reason("turnip pebble", ["turnip"]) is None
    assert block_reason("turnip pebble", ["turnip", "pebble"]) == "recent_repeat"


def test_snapshot_dates_are_independent_of_retrieval_text():
    from datetime import date
    from types import SimpleNamespace

    import numpy as np

    from ceyx.index import BigramTokenizer
    from ceyx.snapshot import CachedRetrieval

    rows = [
        {"id": ident, "date": day, "source": "diary", "text": "telescope"}
        for ident, day in (("old", "2030-04-16"), ("new", "2030-05-01"))
    ]
    engine = SimpleNamespace(c=rows, by={row["id"]: row for row in rows},
                             ix={"old": 0, "new": 1}, tok=BigramTokenizer(),
                             v=np.ones((2, 1)), qv=np.ones((1, 1)))
    backend = CachedRetrieval(engine)
    query = {"text": "4/16 telescope", "date_query": "telescope", "date": "2030-05-02"}
    assert set(backend.run(query, ("diary",), "filter")["ranked"]) == {"old", "new"}
    query["date_query"] = query["text"]
    assert backend.run(query, ("diary",), "filter")["ranked"] == ["old"]
    query["date_interval"] = (date(2030, 5, 1), date(2030, 5, 1))
    assert backend.run(query, ("diary",), "filter")["ranked"] == ["new"]


def test_card_and_entity_gates_share_custom_dictionary(tmp_path, monkeypatch):
    from ceyx.card_gate import block_reason
    from ceyx.entity_gate import _noun_tokenizer, noun_terms

    dictionary = tmp_path / "dictionary.txt"
    dictionary.write_text("西穹顶 10000 n\n", encoding="utf-8")
    monkeypatch.setenv("CEYX_ENTITY_DICTIONARY", str(dictionary))
    _noun_tokenizer.cache_clear()
    try:
        assert list(noun_terms("西穹顶", "西穹顶")) == ["西穹顶"]
        assert block_reason("西穹顶", ["西穹顶"]) == "recent_repeat"
        assert list(noun_terms("西穹顶", "西穹顶")) == ["西穹顶"]
        assert _noun_tokenizer.cache_info().misses == 1
    finally:
        _noun_tokenizer.cache_clear()
