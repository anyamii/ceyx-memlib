"""Shared card intimacy classification and conservative raw-source policy."""
import re
from unicodedata import normalize

from .raw import labels
from .settings import load_settings
from .delivery_privacy import (
    SENSITIVE, _PRIVATE_INTERACTION, _without_stickers, delivery_intimacy, is_intimate,
)


def intimate_text(text):
    return labels(text)['intimacy'] == 'intimate' or bool(SENSITIVE.search(text))


def classified_intimacy(row):
    return is_intimate(row) or any(
        intimate_text(text)
        for text in (row.get('quote') or '', row.get('summary') or ''))


_RULES = load_settings('delivery-privacy.json')

# Raw quotes preserve interaction cues that can disappear from card summaries.
RAW_INTERACTION = re.compile(
    load_settings('raw-labels.json').get('raw_interaction', r'(?!)'), re.I)


# Require a recall request and a private topic in the same clause. Time cues
# and ordinary affection alone never authorize intimate memory delivery.
_RECALL_REQUEST = r'(?:还记得|记不记得|记得|回忆|回想|想起|翻出|调出)'
_ASK_REQUEST = r'(?:想知道|想听|告诉我|说说|讲讲|找找|查查|给我看看)'
_INTIMATE_TOPIC = _RULES.get('intimate_topic', r'(?!)')
_MEMORY_CONTEXT = re.compile(_RULES.get(
    'memory_context',
    r'以前|之前|过去|上次|那(?:天|晚|次|回)|曾经|回忆|记忆|经历|(?:我们|咱们|你和我).{0,12}过'))
_CLAUSE_BREAK = re.compile(r'[，。！？；、,.!?;\n]')
_CLAUSE_TEXT = r'.{0,18}'
_INTIMATE_RECALL = re.compile(
    rf'(?:{_RECALL_REQUEST}|{_ASK_REQUEST}){_CLAUSE_TEXT}{_INTIMATE_TOPIC}'
    rf'|{_INTIMATE_TOPIC}{_CLAUSE_TEXT}(?:{_RECALL_REQUEST}|{_ASK_REQUEST})', re.I)
_RECALL_CUE = re.compile(_RECALL_REQUEST)
_RECALL_NEGATION = re.compile(r'别|不要|不用|不想|禁止|拒绝|无需|不许')


def requests_intimate_memory(query):
    """Authorize from the current user request only, within a single clause."""
    text = _without_stickers(normalize('NFKC', query))
    return any(_INTIMATE_RECALL.search(clause)
               and (_RECALL_CUE.search(clause) or _MEMORY_CONTEXT.search(clause))
               and not _RECALL_NEGATION.search(clause)
               for clause in _CLAUSE_BREAK.split(text))


def raw_intimacy(text, *, narrow=False):
    text = normalize('NFKC', text)
    if narrow:
        return bool(_PRIVATE_INTERACTION.search(_without_stickers(text)))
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
