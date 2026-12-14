"""Cache identity and incremental FTS5 index reuse."""
from dataclasses import dataclass
from typing import Hashable


@dataclass(frozen=True)
class IndexScope:
    """Identity of the corpus and visibility policy supplied to retrieval."""

    snapshot_version: Hashable
    revision: Hashable
    visibility: Hashable


def match_fts(cache, key, ids, expression, tokens, corpus, connect, *, reuse):
    # FTS5 scores depend on the entire eligible subset and original row IDs.
    cached = cache.get(key) if reuse else None
    if cached is None:
        database = connect(":memory:")
        previous = frozenset()
    else:
        database, previous = cached
    retained = frozenset(ids)
    try:
        if cached is None:
            database.execute("CREATE VIRTUAL TABLE f USING fts5(t)")
        if retained != previous:
            with database:
                database.executemany("DELETE FROM f WHERE rowid = ?",
                                     ((i + 1,) for i in sorted(previous - retained)))
                database.executemany("INSERT INTO f(rowid,t) VALUES(?,?)",
                                     ((i + 1, tokens[i]) for i in sorted(retained - previous)))
        if reuse:
            cache[key] = (database, retained)
        return [corpus[i - 1]["id"] for i, in database.execute(
            "SELECT rowid FROM f WHERE f MATCH ? ORDER BY bm25(f),rowid LIMIT 50", (expression,)
        )]
    except BaseException:
        if reuse:
            cache.pop(key, None)
            database.close()
        raise
    finally:
        if not reuse:
            database.close()
