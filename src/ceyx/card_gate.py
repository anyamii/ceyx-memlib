"""Decide whether the card lane needs to search this turn."""
from functools import lru_cache
import re
from unicodedata import normalize

from .index import JiebaTokenizer
from .raw_sentence_trigger import EMOJI_CODE, recall_query_v3
from .settings import load_settings

GATE_VOCABULARY = load_settings('gate-vocabulary.json')

RECENT_LIMIT = 30
MIN_EFFECTIVE = 3
ACKNOWLEDGEMENT = re.compile(GATE_VOCABULARY.get(
    'acknowledgement_pattern', r'(?:(?:他|她|它)?(?:也|早|已经)?好[了啦咯](?:都|莫)?|查查|另一个呢)'
))
FILLERS = frozenset(
    '我 你 他 她 它 的 了 吗 呢 呀 吧 啊 哦 嗯 啦 咯 莫 么 '
    '也 都 和 跟 是 就 又 在 这个 那个 这 那'.split()
) | frozenset(GATE_VOCABULARY.get('extra_fillers', ()))


def clean(text):
    return EMOJI_CODE.sub(' ', normalize('NFKC', text).lower())


@lru_cache(maxsize=1)
def tokenizer():
    return JiebaTokenizer()


TONE_LINE = re.compile(r'[嗯啊哦噢喔呃额唔欸诶呀哈嘿呵嘻啦咯呐耶嗷哇]+')
RECALL_TIME_CUES = (
    '第一天', '那天', '那次', '上次', '之前', '当时', '最后', '后来', '一开始', '还记得',
)
QUESTION = re.compile(
    r'吗|没|么|多[少大久长高重远]|几|什么|怎么|哪|啥|([一-鿿])不\1|[呢?]$'
)
TOPIC_ALIASES = tuple(GATE_VOCABULARY.get('topic_aliases', ()))
WORK_TOPICS = frozenset(GATE_VOCABULARY.get('work_topics', ()))
TOPICS = frozenset(map(clean, TOPIC_ALIASES))


def mentioned_topics(lines, aliases):
    return {alias for alias in aliases if any(alias in line for line in lines)}


def block_reason(current, recent_messages):
    cleaned = clean(current)
    # Recall cues win even when the raw-sentence search has too few terms.
    if recall_query_v3(cleaned)[1] or any(cue in cleaned for cue in RECALL_TIME_CUES):
        return None

    tokenize = tokenizer().tokens
    remaining = []
    content = []
    acknowledged = False
    for line in cleaned.splitlines():
        compact = ''.join(char for char in line if char.isalnum())
        if ACKNOWLEDGEMENT.fullmatch(compact):
            acknowledged = True
            continue
        if not compact or TONE_LINE.fullmatch(compact):
            continue
        words = [word for word in tokenize(line) if word not in FILLERS]
        if words:
            remaining.append(line.strip())
            content.extend(words)

    if not content and acknowledged:
        return 'acknowledgement'
    if sum(map(len, content)) < MIN_EFFECTIVE:
        return 'short'

    recent = [clean(message) for message in recent_messages[-RECENT_LIMIT:]]
    if not recent:
        return None
    topics = mentioned_topics(remaining, TOPICS)
    if any(QUESTION.search(line) for line in remaining):
        work_topics = mentioned_topics(remaining, WORK_TOPICS)
        if not work_topics or topics - WORK_TOPICS:
            return None
    if any(alias in prior for prior in recent for alias in topics):
        return 'recent_topic'

    from .entity_gate import noun_tokenizer

    pos_tokenizer = noun_tokenizer()
    terms = {term for term, pos in pos_tokenizer.cut(' '.join(remaining), HMM=False)
             if len(term) > 1 and term not in FILLERS and (pos.startswith('n') or pos == 'eng')}
    if not terms:
        return None
    covered = set()
    for prior in recent:
        if any(term in prior for term in terms - covered):
            covered.update(terms.intersection(
                term for term, _ in pos_tokenizer.cut(prior, HMM=False)))
            if len(covered) * 2 > len(terms):
                return 'recent_repeat'
    return None
