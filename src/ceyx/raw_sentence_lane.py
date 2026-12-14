"""Offline P57 index and time-scoped retrieval over frozen chat messages."""
from datetime import datetime
import hashlib
import json

import numpy as np

from . import card_gate
from .index import BGEEmbedder, BigramTokenizer, rrf
from .privacy import intimate_text, raw_intimacy
from .raw_sentence_render import candidate_prefix, search_prefix
from .settings import TIMEZONE

TOP = 50
MIN_RRF = 0.10
MIN_DOT = 0.50
SCHEMA = 1


def safe_raw_text(text):
    return not intimate_text(text)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def top_indices(scores, candidates):
    order = np.argsort(-scores[candidates], kind='stable')[:TOP]
    return candidates[order].tolist()


def load_sentence_snapshot(directory, corpus):
    """Read and verify the frozen inputs before building an in-memory lane."""
    manifest = json.loads((directory / 'manifest.json').read_text())
    if (manifest['schema'] != SCHEMA or manifest['model'] != BGEEmbedder.version
            or manifest['corpus_sha256'] != sha256(corpus)):
        raise ValueError('P57 index does not match the replay snapshot')
    for filename in ('sentences.json', 'lexical.json', 'vectors.npy'):
        if sha256(directory / filename) != manifest['sha256'][filename]:
            raise ValueError(f'P57 checksum mismatch: {filename}')
    sentences = json.loads((directory / 'sentences.json').read_text())
    lexical = json.loads((directory / 'lexical.json').read_text())
    vectors = np.load(directory / 'vectors.npy', allow_pickle=False)
    if not (len(sentences['sentences']) == len(lexical['lengths'])
            == len(vectors) == manifest['sentences']):
        raise ValueError('P57 index row count mismatch')
    return sentences, lexical, vectors


class RawSentenceLane:
    def __init__(self, directory, corpus):
        self._load(*load_sentence_snapshot(directory, corpus))

    @classmethod
    def from_snapshot(cls, data, lexical, vectors):
        lane = cls.__new__(cls)
        lane._load(data, lexical, vectors)
        return lane

    def _load(self, data, lexical, vectors):
        if not len(data['sentences']) == len(lexical['lengths']) == len(vectors):
            raise ValueError('sentence snapshot row count mismatch')
        self.vectors = vectors
        self.rows = data['sentences']
        self.privacy_denied = frozenset()
        self.context = data['context']
        self.times = np.asarray([datetime.fromisoformat(row['jst']).timestamp()
                                 for row in self.rows])
        self.lengths = np.asarray(lexical['lengths'])
        self.total_lengths = np.cumsum(self.lengths)
        self.postings = {token: (np.asarray(ids), np.asarray(counts))
                         for token, (ids, counts) in lexical['postings'].items()}
        self.tokenizer = BigramTokenizer()
        self.by_message = {}
        for i, row in enumerate(self.rows):
            self.by_message.setdefault(row['message_id'], []).append(i)

    def rank(self, text, vector, as_of, window):
        end = self.times.searchsorted(as_of.timestamp(), side='left')
        if not end:
            return None
        visible = np.ones(end, dtype=bool)
        for ident in window:
            indices = self.by_message.get(ident, ())
            visible[[i for i in indices if i < end]] = False
        eligible = np.flatnonzero(visible)
        size = len(eligible)
        if not size:
            return None

        # Match SQLite FTS5 BM25 (k1=1.2, b=.75, IDF floored at 1e-6).
        total = self.total_lengths[end - 1] if size == end else self.lengths[eligible].sum()
        average = total / size
        bm25 = np.zeros(end)
        for token in dict.fromkeys(self.tokenizer.tokens(text)):
            if token not in self.postings:
                continue
            ids, counts = self.postings[token]
            stop = ids.searchsorted(end)
            ids, counts = ids[:stop], counts[:stop]
            if size != end:
                keep = visible[ids]
                ids, counts = ids[keep], counts[keep]
            if not len(ids):
                continue
            idf = max(1e-6, np.log((size - len(ids) + .5) / (len(ids) + .5)))
            bm25[ids] += idf * (2.2 * counts) / (
                counts + 1.2 * (.25 + .75 * self.lengths[ids] / average))
        dots = self.vectors[:end] @ np.asarray(vector, dtype=np.float32)
        scores = rrf((top_indices(bm25, np.flatnonzero(bm25)),
                      top_indices(dots, eligible)), k=10)
        return scores, dots

    def candidates(self, text, vector, as_of, window, *, limit, threshold, labeled, audit,
                   privacy_ids=None, anchor_turn=None, require_anchor=False, anchor_min_dot=None):
        ranked = self.rank(text, vector, as_of, window)
        if ranked is None:
            return
        scores, dots = ranked
        for i in sorted(scores, key=lambda i: (-scores[i], i))[:limit]:
            if scores[i] < threshold or dots[i] < MIN_DOT:
                continue
            row = self.rows[i]
            prior = row['previous_opposite_id']
            context = self.context.get(prior) if prior not in window else None
            ids = list(row.get('mids', [row['message_id']]))
            if row.get('reply_id'):
                ids.append(row['reply_id'])
            if context:
                ids.append(prior)
            if (self.privacy_denied.intersection(ids) or not safe_raw_text(row['text'])
                    or (context and not safe_raw_text(context))):
                audit['privacy_discarded'] = audit.get('privacy_discarded', 0) + 1
                continue
            if privacy_ids is not None and (
                    privacy_ids.intersection(ids) or raw_intimacy(row['text'])
                    or (context and raw_intimacy(context))):
                audit.setdefault('new_privacy_discarded', []).append(ids)
                audit['privacy_discarded'] = audit.get('privacy_discarded', 0) + 1
                continue
            if require_anchor:
                source = row.get('anchor_text', row['text'])
                if context:
                    source += '\n' + context
                if not (anchor_turn and anchor_turn.overlap(
                        anchor_turn.primary, card_gate.clean(source))):
                    if anchor_min_dot is None or dots[i] < anchor_min_dot:
                        audit['anchor_discarded'] = audit.get('anchor_discarded', 0) + 1
                        continue
            stamp = datetime.fromisoformat(row.get('origin_jst', row['jst'])).astimezone(TIMEZONE)
            line = candidate_prefix(row['role'], stamp, labeled=labeled) + row['text']
            if context:
                line += f"（上文：{context}）"
            yield dict(line=line, message_ids=ids, rrf=float(scores[i]), dot=float(dots[i]))

    def search(self, text, vector, as_of, window, *, audit=None):
        ranked = self.rank(text, vector, as_of, window)
        if ranked is None:
            return None
        scores, dots = ranked
        best = min(scores, key=lambda i: (-scores[i], i))
        if scores[best] < MIN_RRF or dots[best] < MIN_DOT:
            return None

        row = self.rows[best]
        prior = row['previous_opposite_id']
        context = self.context.get(prior) if prior is not None and prior not in window else None
        if (row['message_id'] in self.privacy_denied
                or (context and prior in self.privacy_denied)
                or not safe_raw_text(row['text'])
                or (context and not safe_raw_text(context))):
            if audit is not None:
                audit['status'] = 'privacy_discard'
            return None
        if audit is not None:
            audit.update(message_id=row['message_id'], date=row['jst'], speaker=row['role'],
                         rrf=float(scores[best]), dot=float(dots[best]))
        clock = datetime.fromisoformat(row['jst']).astimezone(TIMEZONE).strftime('%m-%d %H:%M')
        line = search_prefix(row['role'], clock) + row['text']
        if context:
            line += f"（上文：{context}）"
        return line, row['message_id']
