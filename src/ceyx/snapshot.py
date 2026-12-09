"""Load a self-contained corpus and its row-aligned dense index."""
import json
import sqlite3
from collections import Counter, OrderedDict
from types import SimpleNamespace

from .index import BigramTokenizer

PRIVATE = "./ceyx-data"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_snapshot(directory):
    import numpy as np

    corpus = read_json(directory / "corpus.json")
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    by = {row["id"]: row for row in corpus}
    if len(by) != len(corpus) or vectors.shape != (len(corpus), 1024):
        raise ValueError("snapshot corpus IDs or vector shape invalid")
    engine = SimpleNamespace(c=corpus, v=vectors, by=by, tok=BigramTokenizer(),
                             ix={ident: i for i, ident in enumerate(by)})
    return (engine, read_json(directory / "summaries.json"),
            read_json(directory / "domains.json"), read_json(directory / "quota.json"))


class CachedRetrieval:
    """Preserve per-subset BM25 statistics and original dense/RRF tie ordering."""
    def __init__(self, engine):
        self.engine = engine
        self.tokens = [' '.join(engine.tok.tokens(r['text'])) for r in engine.c]
        self.cache = OrderedDict()

    def run(self, q, sources, method):
        import numpy as np
        import re
        from ceyx.date_recall import time_range
        from ceyx.raw import eligible
        e = self.engine
        if interval := q.get('date_interval'):
            low, high = (day.isoformat() for day in interval)
        elif q.get('ignore_inferred_dates'):
            low = high = None
        else:
            low, high, _ = time_range(q.get('date_query', q['text']), q['date'])
        lanes = {}
        expr = ' OR '.join('"'+t+'"' for t in dict.fromkeys(e.tok.tokens(q['text'])))
        for source in sources:
            key = (q['date'], low, high, source)
            if key not in self.cache:
                ids = [i for i, r in enumerate(e.c) if r.get('lane', r['source']) == source
                       and eligible(r, q, 'A') and (not low or low <= r['date'] <= high)]
                db = sqlite3.connect(':memory:')
                db.execute('CREATE VIRTUAL TABLE f USING fts5(t)')
                db.executemany('INSERT INTO f(rowid,t) VALUES(?,?)', [(i+1,self.tokens[i]) for i in ids])
                self.cache[key] = (db, ids)
                if len(self.cache) > 24:
                    self.cache.popitem(last=False)[1][0].close()
            db, ids = self.cache[key]
            self.cache.move_to_end(key)
            bm = [e.c[i-1]['id'] for i, in db.execute('SELECT rowid FROM f WHERE f MATCH ? ORDER BY bm25(f),rowid LIMIT 50', (expr,))] if expr else []
            sims = e.v[ids] @ e.qv[0] if ids else np.array([])
            lanes[source] = [bm, [e.c[ids[j]]['id'] for j in np.argsort(-sims, kind='stable')[:50]]]
        rr = Counter()
        for lists in lanes.values():
            for lane in lists:
                for j, ident in enumerate(lane, 1):
                    rr[ident] += 1/(10+j)
        ranked = sorted(rr, key=lambda i: (-rr[i], e.ix[i]))
        ranked = [i for i in ranked if e.by[i].get('reality_mode') != 'story' or re.search('故事|童话|角色扮演|从前', q['text'])]
        return {'ranked': ranked, 'lanes': lanes}

    def close(self):
        # SnapshotBackend closes after each turn; retain bounded indexes deliberately.
        pass

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def __setattr__(self, name, value):
        if name in ('engine', 'tokens', 'cache'):
            object.__setattr__(self, name, value)
        else:
            setattr(self.engine, name, value)


def clip(query, text, limit):
    if not limit:
        return text
    import math
    import re
    tok = BigramTokenizer()
    sp = list(re.finditer('[^。！？!?\\n]+[。！？!?\\n]*|[。！？!?\\n]+', text))
    if not sp:
        return text[:limit]
    docs = [tok.tokens(s.group()) for s in sp]
    terms = set(tok.tokens(query))
    avg = sum(map(len, docs)) / len(docs) or 1
    from collections import Counter
    df = Counter((t for d in docs for t in set(d)))

    def val(j):
        d = Counter(docs[j])
        n = len(docs[j])
        return sum((math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5)) * d[t] * 2.2 / (d[t] + 1.2 * (0.25 + 0.75 * n / avg)) for t in terms if d[t]))
    j = max(range(len(sp)), key=lambda k: (val(k), -k))
    a = sp[max(0, j - 1)].start()
    b = sp[min(len(sp) - 1, j + 1)].end()
    if b - a > limit:
        center = sp[j].start()
        a = max(a, min(center, b - limit))
        b = min(b, a + limit)
        if sp[j].end() - sp[j].start() > limit:
            windows = range(sp[j].start(), sp[j].end(), max(1, limit // 2))
            a = max(windows, key=lambda x: (len(terms & set(tok.tokens(text[x:min(x + limit, sp[j].end())]))), -x))
            b = min(a + limit, sp[j].end())
    return text[a:b]
