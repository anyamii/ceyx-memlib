"""Shared sensitive-content classification and conservative raw-source policy."""
import re
from unicodedata import normalize

from ceyx.raw import has_private_cue


def intimate_text(text):
    return has_private_cue(normalize('NFKC', text))


def is_intimate(row):
    """Honor sensitive-content labels and the retired marker for stored summaries."""
    return (row.get("domain") == "intimacy"
            or row.get("intimacy") == "intimate"
            or (row.get("summary") or "").strip() in {"敏感内容已封存", "亲密内容"})


def classified_intimacy(row):
    return is_intimate(row) or any(
        intimate_text(text)
        for key in ('quote', 'summary', 'title', 'section_title')
        if isinstance(text := row.get(key), str))


# Synthetic fixtures. Supply your own policy vocabulary when deploying.
RAW_INTERACTION = re.compile(r'fictional-social-cue', re.I)
_STICKER = re.compile(r':[\w+.-]+:')


def _without_stickers(text):
    parts = []
    end = 0
    for match in _STICKER.finditer(text):
        if match.start() < end:
            continue
        parts.append(text[end:match.start()])
        parts.append(' ')
        end = match.end()
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
        if text[start:start + 1] == '(':
            depth = 1
            for i in range(start + 1, len(text)):
                depth += (text[i] == '(') - (text[i] == ')')
                if depth == 0:
                    end = i + 1
                    break
    return ''.join(parts) + text[end:]


def raw_intimacy(text, *, narrow=False):
    text = normalize('NFKC', text)
    if narrow:
        return has_private_cue(_without_stickers(text))
    return classified_intimacy({'quote': text}) or bool(RAW_INTERACTION.search(text))


def raw_privacy_ids(backend, history):
    """Extend the frozen deny table with shared card verdicts and full messages."""
    blocked = set(backend.raw_sentence_index.privacy_denied)
    for ident, source in backend.engine.by.items():
        card = backend.candidate(ident, 0)
        if card.get('access_denied') or classified_intimacy(card):
            blocked.update(str(mid) for mid in card['message_ids'])
            blocked.update(str(mid) for mid in source.get('message_ids', ()))
            blocked.update(str(part['message_id'])
                           for part in source.get('evidence_messages', ()))
    blocked.update(str(message['id']) for message in history if raw_intimacy(message['text']))
    return frozenset(blocked)
