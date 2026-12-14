"""Rank the time-eligible rows in a snapshot with FTS and dense retrieval."""
from collections import Counter
from datetime import date, datetime, timezone
import re
import sqlite3

from .index_cache import IndexScope, match_fts
from .settings import TIMEZONE, load_settings

_STORY_REQUEST = re.compile(load_settings('delivery-privacy.json').get('story_request', r'(?!)'))


def stamp(value):
    result = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('explicit timezone required')
    return result.astimezone(timezone.utc)


CHAT = {"raw", "user", "assistant"}


def source(row):
    return row.get("lane", row["source"])


def temporal_metadata(row):
    if source(row) not in CHAT:
        return (date.fromisoformat(row["date"]) if row.get("date") else None, set())
    messages = row.get("messages", [])
    ids = {str(message["message_id"]) for message in messages}
    if row.get("context_message_id") is not None:
        ids.add(str(row["context_message_id"]))
    times = [stamp(message["timestamp"]) for message in messages if message.get("timestamp")]
    if row.get("available_at"):
        times.append(stamp(row["available_at"]))
    return (max(times) if times else None, ids)


class ReplayRetrieval:
    """Match CachedRetrieval ranking over the turn's eligible corpus."""
    supports_offline_funnel = True
    cache_scope = IndexScope("instance", None, None)
    reuse_fts = False
    cosine_floor = None

    def __init__(self, engine):
        self.engine = engine
        self.tokens = [" ".join(engine.tok.tokens(row["text"])) for row in engine.c]
        self.metadata = [temporal_metadata(row) for row in engine.c]
        self.lanes = [source(row) for row in engine.c]
        self.window = set()
        self.removed = 0
        self._fts_cache = {}

    def bm25_terms(self, text):
        return self.engine.tok.tokens(text)

    def __getattr__(self, name):
        return getattr(self.engine, name)

    @property
    def qv(self):
        return self.engine.qv

    @qv.setter
    def qv(self, value):
        self.engine.qv = value

    def close(self):
        pass  # The per-lane in-memory indexes are closed inside run().

    def sameday_choices(self, day, cutoff, window, candidate):
        from collections import defaultdict
        from .delivery_privacy import has_sensitive_text
        from . import runtime_sentence
        from .raw import labels

        if not hasattr(self, '_chat_days'):
            self._chat_days = defaultdict(list)
            for row in self.engine.c:
                if source(row) not in CHAT or row.get('access_denied') or row.get('reality_mode') == 'story':
                    continue
                for message in row.get('evidence_messages', row.get('messages', [])):
                    if message.get('role') not in ('user', 'assistant') or not message.get('timestamp'):
                        continue
                    ts = stamp(message['timestamp'])
                    key = ts.astimezone(TIMEZONE).date().isoformat()
                    self._chat_days[key].append((ts, row['id'], message))
            for messages in self._chat_days.values():
                messages.sort(key=lambda entry: (
                    entry[0], str(entry[2]['message_id']), entry[2].get('start', 0), entry[1]))

        seen = set()
        for ts, ident, message in self._chat_days.get(day, ()):
            if ts >= cutoff:
                break
            message_id = str(message['message_id'])
            if message_id in window:
                continue
            row = candidate(ident, 0)
            if row.get('domain') == 'intimacy' or row.get('summary', '').strip() == '\u4eb2\u5bc6内容':
                continue
            for sentence in runtime_sentence.sentences(message, include_tail=True):
                key = (message_id, sentence)
                if key in seen or labels(sentence)['intimacy'] == 'intimate' or has_sensitive_text(sentence):
                    continue
                seen.add(key)
                yield sentence, (ident, message)

    def sentence_neighbors(self, ident, message, window, candidate, exclude_sensitive):
        from .inject import is_intimate
        from .runtime_sentence import allowed

        if not hasattr(self, '_message_rows'):
            from collections import defaultdict

            self._message_rows = defaultdict(list)
            self._replies = defaultdict(list)
            self._sessions = defaultdict(dict)
            for row in self.engine.c:
                if source(row) not in CHAT:
                    continue
                row_id = row['id']
                for part in row.get('messages', []):
                    message_id = str(part['message_id'])
                    self._message_rows[message_id].append(row_id)
                    session = part.get('session_id') or row.get('session_id')
                    if session:
                        self._sessions[session][message_id] = stamp(part['timestamp'])
                if row.get('context_message_id') is not None:
                    self._replies[str(row['context_message_id'])].append(row_id)

        row = self.engine.by[ident]
        message_id = str(message['message_id'])
        session = message.get('session_id') or row.get('session_id')
        adjacent = set()
        if session:
            turns = self._sessions[session]
            order = sorted(turns, key=lambda key: (turns[key], key))
            if message_id in order:
                index = order.index(message_id)
                adjacent.update(order[max(0, index - 1):index + 2])
                adjacent.discard(message_id)
        prior = row.get('context_message_id')
        if prior is not None:
            adjacent.add(str(prior))
        linked = {row_id for key in adjacent for row_id in self._message_rows[key]}
        replies = [key for key in self._replies[message_id]
                   if self.metadata[self.engine.ix[key]][0] is not None
                   and self.engine.by[key].get('messages')]
        # Use only the first reply turn directed at this user turn.
        if replies:
            first = min(replies, key=lambda key: self.metadata[self.engine.ix[key]][0])
            first_id = str(self.engine.by[first]['messages'][0]['message_id'])
            linked.update(self._message_rows[first_id])
            adjacent.add(first_id)
        for row_id in sorted(linked):
            if row_id not in self._sentence_visible:
                continue
            _, ids = self.metadata[self.engine.ix[row_id]]
            if ids & window:
                continue
            neighbor = candidate(row_id, 0)
            if is_intimate(neighbor) or not allowed(neighbor, exclude_sensitive):
                continue
            for part in self.engine.by[row_id].get('messages', []):
                if str(part['message_id']) in adjacent:
                    yield part

    def fts_matches(self, lane, ids, expr):
        scope = self.cache_scope
        if self.reuse_fts and self._fts_cache and next(iter(self._fts_cache))[0] != scope:
            for database, _ in self._fts_cache.values():
                database.close()
            self._fts_cache.clear()
        return match_fts(self._fts_cache, (scope, lane), ids, expr, self.tokens,
                         self.engine.c, sqlite3.connect, reuse=self.reuse_fts)

    def run(self, query, sources, method):
        import numpy as np
        from .date_recall import time_range

        e = self.engine
        now = stamp(query["ts"])
        day = now.astimezone(TIMEZONE).date()
        if interval := query.get("date_interval"):
            low, high = (value.isoformat() for value in interval)
        elif query.get("ignore_inferred_dates"):
            low = high = None
        else:
            low, high, _ = time_range(query.get("date_query", query["text"]), day.isoformat())
        eligible = {lane: [] for lane in sources}
        self._sentence_visible = set()
        self.removed = 0
        allow_story = bool(_STORY_REQUEST.search(query["text"]))
        for i, (row, lane, (boundary, ids)) in enumerate(zip(e.c, self.lanes, self.metadata)):
            lane_indices = eligible.get(lane)
            if lane_indices is None:
                continue
            chat = lane in CHAT
            if boundary is None or (chat and (boundary >= now or ids & self.window)) or (
                not chat and boundary >= day
            ):
                self.removed += 1
                continue
            if not allow_story and row.get("reality_mode") == "story":
                continue
            if chat:
                self._sentence_visible.add(row['id'])
            if not low or (row.get("date") and low <= row["date"] <= high):
                lane_indices.append(i)

        terms = dict.fromkeys(self.bm25_terms(query["text"]))
        expr = " OR ".join('"' + token + '"' for token in terms)
        lanes = {}
        cosine_floor = self.cosine_floor
        cosines = {}
        for lane, ids in eligible.items():
            bm = []
            if expr and ids:
                bm = self.fts_matches(lane, ids, expr)
            dense = []
            if ids:
                similarities = e.v[ids] @ e.qv[0]
                top = np.argsort(-similarities, kind="stable")[:50]
                if cosine_floor is None:
                    dense = [e.c[ids[j]]["id"] for j in top]
                else:
                    values = similarities[top]
                    keep = values >= cosine_floor
                    dense = [e.c[ids[j]]["id"] for j in top[keep].tolist()]
                    cosines.update(zip(dense, values[keep].tolist()))
            lanes[lane] = [bm, dense]
        scores = Counter()
        for lists in lanes.values():
            for ranking in lists:
                for rank, ident in enumerate(ranking, 1):
                    scores[ident] += 1 / (10 + rank)
        ranked = sorted(scores, key=lambda ident: (-scores[ident], e.ix[ident]))
        if cosine_floor is None:
            return dict(ranked=ranked, lanes=lanes)
        return dict(ranked=ranked, lanes=lanes, rrf=scores, cosines=cosines)
