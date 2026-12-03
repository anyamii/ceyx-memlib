"""Build P128 B units from frozen messages and existing sentence vectors."""
from collections import Counter, defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from ceyx.raw_sentence_lane import RawSentenceLane, safe_raw_text
from ceyx.runtime_sentence import sentences

TOKYO = ZoneInfo('Asia/Tokyo')
BODY_CHARS = 140
REPLY_CHARS = 90


def _adjacent(first, second):
    if (first.get('session_id') and second.get('session_id')
            and first['session_id'] != second['session_id']):
        return False
    gap = datetime.fromisoformat(second['ts']) - datetime.fromisoformat(first['ts'])
    return 0 <= gap.total_seconds() <= 300


def build_units(lane, history):
    """Build a time-scoped index from chronologically ordered frozen history."""
    out = object.__new__(RawSentenceLane)
    out.tokenizer = lane.tokenizer
    out.privacy_denied = lane.privacy_denied
    out.by_message = defaultdict(list)
    out.context = {}
    rows, vectors, postings, lengths = [], [], {}, []
    group = []

    def flush(reply=None):
        if not group:
            return
        ids = [str(message['id']) for message in group]
        if any(mid in lane.privacy_denied or not safe_raw_text(message['text'])
               for mid, message in zip(ids, group)):
            return
        snippets = [' '.join(message['text'].splitlines()).strip() for message in group]
        text = ' / '.join(snippet for snippet in snippets if snippet)[:BODY_CHARS]
        if sum(char.isalnum() for char in text) < 4:
            return
        reply_id = str(reply['id']) if reply else None
        context = ''
        if reply and reply_id not in lane.privacy_denied and safe_raw_text(reply['text']):
            sentence = next(sentences(reply, include_tail=True), '')
            if sentence and len(sentence) <= REPLY_CHARS and safe_raw_text(sentence):
                context = ' '.join(sentence.splitlines())

        included_ids, used = [], []
        cursor = 0
        for mid, snippet in zip(ids, snippets):
            if cursor >= BODY_CHARS:
                break
            usable = snippet[:BODY_CHARS - cursor]
            included_ids.append(mid)
            used.extend(i for i in lane.by_message.get(mid, ()) if lane.rows[i]['text'] in usable)
            cursor += len(snippet) + 3
        if context:
            used.extend(i for i in lane.by_message.get(reply_id, ()) if lane.rows[i]['text'] == context)
        vector = (lane.vectors[used].mean(axis=0) if used
                  else np.zeros(lane.vectors.shape[1], np.float32))
        norm = np.linalg.norm(vector)
        index = len(rows)
        vectors.append(vector / norm if norm else vector)
        for mid in included_ids:
            out.by_message[mid].append(index)
        if context:
            out.by_message[reply_id].append(index)

        # A unit with a reply becomes available only after the reply.
        available = (reply if context else group[-1])['ts']
        stamp = datetime.fromisoformat(available).astimezone(TOKYO).isoformat()
        origin = datetime.fromisoformat(group[0]['ts']).astimezone(TOKYO).isoformat()
        body = text + (f'（随后回复：{context}）' if context else '')
        rows.append(dict(message_id=ids[0], role='user', jst=stamp, text=body,
                         mids=included_ids, origin_jst=origin,
                         anchor_text=f'{text}\n{context}',
                         reply_id=reply_id if context else None, previous_opposite_id=None))
        terms = Counter(out.tokenizer.tokens(f'{stamp[:10]} {text} {context}'))
        lengths.append(sum(terms.values()))
        for term, count in terms.items():
            indices, counts = postings.setdefault(term, ([], []))
            indices.append(index)
            counts.append(count)

    for message in history:
        mid = str(message['id'])
        if group and not _adjacent(group[-1], message):
            flush()
            group.clear()
        if message['role'] == 'user' and mid in lane.by_message:
            group.append(message)
        else:
            flush(message if message['role'] == 'assistant' and mid in lane.by_message else None)
            group.clear()
    flush()
    out.rows = rows
    out.times = np.array([datetime.fromisoformat(row['jst']).timestamp() for row in rows])
    if not (out.times[:-1] <= out.times[1:]).all():
        raise ValueError('Raw unit history must be ordered by availability')
    out.vectors = np.array(vectors, dtype=np.float32)
    out.lengths = np.array(lengths)
    out.total_lengths = np.cumsum(out.lengths)
    out.postings = {term: (np.array(indices), np.array(counts))
                    for term, (indices, counts) in postings.items()}
    return out
