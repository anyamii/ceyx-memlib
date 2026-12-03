"""Bounded extractive evidence for offline replay."""
from collections import Counter
from itertools import islice
from datetime import datetime
import math
import re
from zoneinfo import ZoneInfo

from ceyx.index import BigramTokenizer
from .raw import PRIVATE_CUE as SENSITIVE

CHAT = {'user', 'assistant', 'raw'}
MAX_CANDIDATES = 5
MAX_SENTENCES = 24
DATE = r'(?:20\d{2}[-年])?\d{1,2}[-月./]\d{1,2}(?:日|号)?'
SENTENCE = re.compile(r'(?:\d\.(?=\d)|[^。？！!?．.\n])+[。？！!?．.]+[”’」』"\']*')
CHAT_SENTENCE = re.compile(SENTENCE.pattern + r'|[^\s。？！!?．.\n][^。？！!?．.\n]*(?=\n|$)')
AMBIGUOUS = re.compile(r"那个|这个|那件|这件|它们?|这几|那几|\b(?:that|this|it|they)\b", re.I)
RISKY = re.compile(
    r'不|没|无|并非|未曾|取消|停用|作废|'
    r"\b(?:no|not|never|neither|without|cancel\w*|discontinu\w*|used to)\b|n['’]t\b",
    re.I,
)
STOP = set('what where when which how who did the was are and please tell about does 记得 什么 怎么 哪个 之前 那个 这个 有没有'.split())


def pending(row):
    return not (row.get('summary') or '').strip()


def allowed(row, exclude_sensitive, *, include_diary=False):
    return ((row.get('lane') in CHAT or (include_diary and row.get('lane') == 'diary'))
            and not row.get('access_denied')
            and not (exclude_sensitive and (row.get('story') or row.get('sensitive'))))


def terms(text):
    return set(BigramTokenizer().tokens(text)) - STOP


def sentences(message, *, include_tail=False):
    text = message['text']
    pattern = CHAT_SENTENCE if include_tail else SENTENCE
    for match in pattern.finditer(text):
        # A span can begin in the middle of a long source sentence.
        if message.get('start', 0) and match.start() == 0:
            continue
        sentence = match.group().strip()
        if sentence:
            yield sentence


def rank_choices(query, choices, semantic_scores, threshold, *, limit=MAX_SENTENCES):
    choices = list(islice(choices, limit))
    if not choices:
        return []
    query_terms = terms(query)
    dates = set(re.findall(DATE, query))
    term_sets = [terms(sentence) for sentence, _ in choices]
    frequency = Counter(term for tokens in term_sets for term in tokens & query_terms)
    scores = semantic_scores(query, [sentence for sentence, _ in choices])
    ranked = [(sum(1 / frequency[t] for t in tokens & query_terms)
               + 2 * len(dates & set(re.findall(DATE, sentence))), score, -i)
              for i, ((sentence, _), tokens, score) in enumerate(zip(choices, term_sets, scores))
              if score >= threshold]
    return sorted(
        ((literal + math.tanh(score / 4), score, offset, literal, *choices[-offset])
         for literal, score, offset in ranked),
        key=lambda entry: entry[:3], reverse=True,
    )


def confirmed_choice(sentence, message, literal, neighbors):
    ambiguous = AMBIGUOUS.search(sentence)
    if ambiguous or RISKY.search(sentence):
        # Keep polarity and avoid supplying an inferred antecedent. Require a
        # self-contained assertion plus an explicit restatement in a linked turn.
        confirmed = any(sentence in sentences(other) for other in neighbors(message))
        return not ambiguous and bool(literal) and confirmed
    return True


def pick(query, choices, semantic_scores, neighbors, threshold):
    ranked = rank_choices(query, choices, semantic_scores, threshold)
    if ranked:
        _, _, _, literal, sentence, message = ranked[0]
        if confirmed_choice(sentence, message, literal, neighbors):
            return sentence, message
    return None


def chat_choices(messages):
    return ((sentence, message) for message in messages
            if message.get('role') in ('user', 'assistant')
            for sentence in sentences(message))


def extract(query, row, messages, semantic_scores, neighbors, threshold):
    choices = chat_choices(messages)
    result = pick(query, choices, semantic_scores, neighbors, threshold)
    if result is None:
        return None
    sentence, message = result
    date = datetime.fromisoformat(message['timestamp']).astimezone(ZoneInfo('Asia/Tokyo')).date().isoformat()
    return f"{date} | {message['role']} | {row['id']}\n{sentence}", sentence


def diary_choices(source):
    start = source.get('start', 0)
    # P41 Scene/Event slices begin at section or paragraph boundaries.
    if source.get('kind') in ('scene', 'event') or source.get('parent_text', '')[:start].endswith('\n\n'):
        start = 0
    part = dict(text=source['text'], start=start)
    return ((sentence, part) for sentence in sentences(part))


def extract_diary(query, source, semantic_scores, threshold):
    choices = diary_choices(source)
    result = pick(query, choices, semantic_scores, lambda _: (), threshold)
    return result[0] if result is not None else None
