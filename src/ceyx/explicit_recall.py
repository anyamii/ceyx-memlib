"""Build a focused search query for strong conversational recall cues."""

import re

from ceyx.card_gate import clean
from ceyx.entity_gate import has_explicit_recall

SCHEDULED = re.compile(r'\d{1,2}[日号]\s*(?:要|会|准备|打算|计划)')
CUE = re.compile(
    r'你(?:还)?记得|还记得|记不记得|记得(?=吗|么|不[?？]?$)'
    r'|我(?:之前|上次)?(?:跟你|和你)?(?:说|提|讲)过'
)
EDGE = re.compile(r'^[那这]\s*|(?:[吗么呢啊呀吧\s，。！？?!]+)$')
REFERENCE = re.compile(r'^(?:那|这)?(?:个|件|张|回|次|天|事|人|东西|它|他|她|什么)+$')


def focused_query(current, previous_messages):
    """Keep the current topic and resolve content-free references from recent user turns."""
    current = clean(current)
    if not CUE.search(current) or not has_explicit_recall(current):
        return None
    topic = EDGE.sub('', CUE.sub(' ', current).strip()).strip()
    if not topic or REFERENCE.fullmatch(topic):
        for message in reversed((previous_messages or ())[-3:]):
            if message.get('role') == 'user':
                antecedent = clean(message['text'][:128])
                if antecedent and not REFERENCE.fullmatch(antecedent):
                    return antecedent
        return None
    return topic
