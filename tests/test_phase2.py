import time
from datetime import datetime, timezone
import pytest
from importlib.util import find_spec

if find_spec("memlib") is not None:
    from memlib.deadline import Deadline
    from memlib.index import JiebaTokenizer, EnglishTokenizer, rrf, FakeEmbedder
    from memlib.store import Store
    from memlib.adapters import Record
    from memlib.recall import Recall, Options
    from memlib.rank_funnel import duplicate
else:
    from ceyx.deadline import Deadline
    from ceyx.index import JiebaTokenizer, EnglishTokenizer, rrf, FakeEmbedder
    from ceyx.store import Store
    from ceyx.adapters import Record
    from ceyx.recall import Recall, Options
    from ceyx.rank_funnel import duplicate

def test_deadline_bounded_and_no_worker_flood():
    boundary=Deadline(); start=time.monotonic()
    with pytest.raises(TimeoutError): boundary.call(lambda: time.sleep(.3),start+.02)
    with pytest.raises(TimeoutError): boundary.call(lambda: 1,time.monotonic()+1)
    assert time.monotonic()-start < .15

@pytest.mark.parametrize('kind',['source','encoder'])
def test_real_deadlines_empty_pack(kind):
    class Adapter:
        def get_by_ids(self,ids): time.sleep(.3); return {}
    class Slow(FakeEmbedder):
        def encode(self,texts): time.sleep(.3); return super().encode(texts)
    store=Store(':memory:'); store.run_batch('b','x',[Record('x','1','2020-01-01T00:00:00+00:00','a','hello')],'1','1')
    if kind=='encoder': store.embedder=Slow()
    start=time.monotonic(); result=Recall(store,{'x':Adapter()}).query('hello',Options(timeout_seconds=.025))
    assert time.monotonic()-start < .15
    assert result['items']==[] and result['debug']['timed_out']
    store.close()

def test_duplicate_and_time_filter():
    class Adapter:
        def get_by_ids(self,ids): return {r.id:r for r in records if r.id in ids}
    records=[Record('x',str(i),date,'a',text) for i,date,text in [(1,'2020-01-01T00:00:00+00:00','hello there!'),(2,'2020-01-01T00:00:00+00:00','Hello there.'),(3,'2030-01-01T00:00:00+00:00','hello future')]]
    store=Store(':memory:'); assert store.run_batch('b','x',records,'1','3')
    result=Recall(store,{'x':Adapter()}).query('hello',at=datetime(2025,1,1,tzinfo=timezone.utc))
    assert len(result['items'])==1
    assert '3' not in [x['id'] for x in result['debug']['scores'].values()]
    store.close()

def test_tokenizers_and_zero_k():
    assert EnglishTokenizer().tokens('Hello, HELLO!')==['hello','hello']
    tokens=JiebaTokenizer().tokens('我在北京喝咖啡 Hello')
    assert '北京' in tokens and 'hello' in tokens
    assert rrf([[1],[1]],0)=={1:2}

@pytest.mark.parametrize('kind',['source','encoder'])
def test_batch_deadline_isolated_failure(kind):
    class Slow(FakeEmbedder):
        def encode(self,texts): time.sleep(.3); return super().encode(texts)
    def records():
        if kind=='source': time.sleep(.3)
        yield Record('x','1','2020-01-01T00:00:00+00:00','a','hello')
    store=Store(':memory:',embedder=Slow() if kind=='encoder' else None,operation_timeout=.02)
    start=time.monotonic()
    assert not store.run_batch('b','x',records(),'1','1')
    assert time.monotonic()-start < .15
    assert store.db.execute('SELECT status FROM batches').fetchone()[0]=='failed'
    assert store.db.execute('SELECT count(*) FROM items').fetchone()[0]==0
    store.close()


@pytest.mark.parametrize(("original", "edited", "expected"), [
    ("上限 15 万", "上限 90 万", 2),
    ("上限 15 万。", "上限15万！", 1),
    ("允许调整上限", "不允许调整上限", 2),
    ("截止 2026-12-13", "截止 2026-12-14", 2),
    ("截止 2026-12-13", "截止 2026/12/13", 1),
])
def test_correction_dedupe_in_injection_and_recall(original, edited, expected):
    # Keep the pair above Recall's 0.97 similarity threshold.
    prefix = "searchable " + "已确认的安排请按书面说明办理并保留这份记录。" * 4
    day = "2026-12-12T00:00:00+00:00"
    records = [Record("x", ident, day, "a", prefix + text)
               for ident, text in zip(("a", "b"), (original, edited))]

    class Adapter:
        def get_by_ids(self, ids):
            return {record.id: record for record in records if record.id in ids}

    corpus = {record.id: dict(text=record.text, date=day, parent_id="scene_shared")
              for record in records}
    assert duplicate({"id": "a"}, {"id": "b"}, corpus) == (expected == 1)
    for row in corpus.values():
        del row["parent_id"]
    assert duplicate({"id": "a"}, {"id": "b"}, corpus) == (expected == 1)
    store = Store(":memory:")
    try:
        assert store.run_batch("batch", "x", records, "a", "b")
        result = Recall(store, {"x": Adapter()}).query("searchable", Options(vector=False))
        assert len(result["items"]) == expected
    finally:
        store.close()
