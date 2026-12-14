"""Recall cues for the optional P57 raw sentence lane."""
import re
from unicodedata import category, normalize


RECALL_CUES = (
    '来着 上次 上回 那次 那天 之前 以前 说过 讲过 提过 记得 还记得 忘了 '
    '多少钱 几块 几点 哪天 几号 什么时候 啥时候 叫什么 叫啥 是哪 哪个 哪家 怎么说的 原话 当时'
).split()
RECALL_CUES_V2 = (
    '来着 上次 上回 那次 那天 之前 以前 说过 讲过 提过 记得 还记得 '
    '多少钱 几块 几点 哪天 几号 什么时候 啥时候 叫什么 叫啥 是哪 哪个 哪家 怎么说的 原话 当时 '
    '说了么 说过么 说过吗 说了吗 跟你说过 我说过 你说过 那句话'
).split()
RECALL_PATTERN_V2 = re.compile(r'(是不是|有没有).{0,8}(发|说|派|写)了')
RECALL_CUES_V3 = tuple(sorted(
    (set(RECALL_CUES_V2) - {'记得'}) | {'还记得', '记得吗', '记不记得', '记得不'},
    key=lambda cue: (-len(cue), cue)))
CUE_PATTERN_V3 = re.compile('|'.join(RECALL_CUES_V3))
STOP_WORDS_V3 = re.compile(
    '这个|那个|[这那你我他她它了的吗呢么吧啊和跟是就都也又给不有没在还再]')
EMOJI_CODE = re.compile(r':[a-zA-Z0-9_+\-]+:|[0-9#*]\ufe0f?\u20e3')
VARIANTS = ('A', 'A-turn', 'A-turn-v2', 'A-turn-v3')


def recall_query_v3(current):
    queries = []
    cues = []
    for line in current.splitlines():
        line = normalize('NFKC', line)
        positions = [i for i, char in enumerate(line) if not char.isspace()]
        compact = ''.join(line[i] for i in positions)
        spans = [*CUE_PATTERN_V3.finditer(compact), *RECALL_PATTERN_V2.finditer(compact)]
        if not spans:
            continue
        masked = set()
        for match in spans:
            # Regex spans can include arbitrary user text. Log only the fixed pattern label.
            cue = match.group() if match.re is CUE_PATTERN_V3 else '是不是/有没有…发/说/派/写了'
            if cue not in cues:
                cues.append(cue)
            masked.update(range(positions[match.start()], positions[match.end() - 1] + 1))
        cleaned = EMOJI_CODE.sub('', ''.join(char for i, char in enumerate(line) if i not in masked))
        cleaned = ''.join(char for char in cleaned
                          if category(char)[0] not in 'PSC' and char not in ('\ufe0e', '\ufe0f')).strip()
        effective = STOP_WORDS_V3.sub('', cleaned)
        if sum(char.isalnum() for char in effective) >= 3:
            queries.append(cleaned)
    return ('\n'.join(queries) if queries else None), cues



def compact_text(text):
    return ''.join(normalize('NFKC', text).split())


def has_recall_cue(text):
    compact = compact_text(text)
    return any(cue in compact for cue in RECALL_CUES)


def recall_cues_v2(text):
    compact = compact_text(text)
    matches = [cue for cue in RECALL_CUES_V2 if cue in compact]
    matches.extend(match.group() for match in RECALL_PATTERN_V2.finditer(compact))
    return matches


class RawSentenceTrigger:
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(f'Unknown P57 trigger: {variant}')
        self.variant = variant

    def select_query(self, current, retrieval_query):
        if self.variant == 'A':
            return retrieval_query if has_recall_cue(current) else None

        if self.variant == 'A-turn-v3':
            return recall_query_v3(current)[0]

        match_line = recall_cues_v2 if self.variant == 'A-turn-v2' else has_recall_cue
        lines = current.splitlines()
        selected = set()
        for index, line in enumerate(lines):
            if match_line(line):
                selected.add(index)
                if index > 0:
                    selected.add(index - 1)
        return '\n'.join(lines[index] for index in sorted(selected)) if selected else None
