"""Specific entity overlap for proactive card selection."""
from functools import lru_cache
import os
import re
from unicodedata import normalize

from . import card_gate
from .raw_sentence_trigger import EMOJI_CODE, recall_query_v3

COMMON = frozenset(card_gate.GATE_VOCABULARY.get('common', ()))
# Keep these additions separate so disabling P112 restores the P100 vocabulary.
P112_COMMON = (COMMON - set(card_gate.GATE_VOCABULARY.get('pos_common_remove', ()))) | set(
    card_gate.GATE_VOCABULARY.get('pos_common_add', ())
)
REPEATED = re.compile(r'(.{1,2})\1+')
CAPITALIZED_ENGLISH = re.compile(r'(?<![A-Za-z0-9])[A-Z][A-Za-z]+(?![A-Za-z0-9])')
TOKEN_RUN = re.compile(r'[\u3400-\u9fff]+|[a-z0-9]+')

NAMED_SCORE_MARGIN = 1.5
BUILTIN = tuple(card_gate.GATE_VOCABULARY.get('builtin_entities', ()))
DURATION = re.compile(r'[零一二两三四五六七八九十百几]+(?:年|月|周|天|日|小时|分钟|秒)')
FOLLOWUP = re.compile(r'^(?:那|这个|那个|它|这件|那件).{0,15}(?:呢|吗|[?？])$')
RECALL = re.compile(r'到了没|到没到|发货了没|几号')


@lru_cache(maxsize=1)
def noun_tokenizer():
    from jieba import Tokenizer
    from jieba.posseg import POSTokenizer

    tokenizer = Tokenizer()
    for word, tag in card_gate.GATE_VOCABULARY.get('noun_dictionary', ()):
        tokenizer.add_word(word, tag=tag)
    return POSTokenizer(tokenizer)


def noun_terms(text, original):
    capitalized = {match.group().lower() for match in CAPITALIZED_ENGLISH.finditer(original)}
    for run in TOKEN_RUN.findall(text):
        if run.isascii():
            if run in capitalized and not REPEATED.fullmatch(run):
                yield run
            continue
        for term, pos in noun_tokenizer().cut(run, HMM=False):
            if pos.startswith('n') and not REPEATED.fullmatch(term):
                yield term


def mentions(text, term):
    if term.isascii():
        return re.search(r'(?<![a-z0-9])' + re.escape(term) + r'(?![a-z0-9])', text) is not None
    return term in text


def has_explicit_recall(current):
    cleaned = card_gate.clean(current)
    return bool(recall_query_v3(cleaned)[1] or RECALL.search(cleaned)
                or any(cue in cleaned for cue in card_gate.RECALL_TIME_CUES))


class EntityGate:
    def __init__(self, corpus, summaries, aliases, max_df_ratio, score_floor):
        default = card_gate.GATE_VOCABULARY.get('pos_filter', True)
        enabled = os.environ.get('MEMLIB_P112_POS_FILTER', str(int(default)))
        if enabled not in ('0', '1'):
            raise ValueError('MEMLIB_P112_POS_FILTER must be 0 or 1')
        self.pos_filter = enabled == '1'
        self.max_df_ratio = max_df_ratio
        self.score_floor = score_floor
        names = map(card_gate.clean, BUILTIN)
        self.aliases = {name: (name,) for name in names}
        for entry in aliases:
            if entry.get('confidence') != 'high':
                continue
            name = card_gate.clean(entry['canonical'])
            if name in COMMON:
                continue
            surfaces = (name, *(card_gate.clean(term) for term in entry['surface']))
            self.aliases[name] = tuple(dict.fromkeys(term for term in surfaces if term and term not in COMMON))
        self.corpus = tuple(self.source(row['text'], summaries.get(row['id'], {}).get('summary'))
                            for row in corpus if not row.get('access_denied'))
        self.frequency = lru_cache(maxsize=4096)(self.frequency)

    @staticmethod
    def source(text, summary):
        return card_gate.clean((text or '') + '\n' + (summary or ''))

    def frequency(self, term):
        if not term.isascii():
            return sum(term in text for text in self.corpus)
        pattern = re.compile(r'(?<![a-z0-9])' + re.escape(term) + r'(?![a-z0-9])')
        return sum(term in text and pattern.search(text) is not None for text in self.corpus)

    def named_entities(self, text):
        return {name: surfaces for name, surfaces in self.aliases.items()
                if any(mentions(text, term) for term in surfaces)}

    def entities(self, text, named, original):
        if named:
            return named
        terms = {}
        if self.pos_filter:
            original = EMOJI_CODE.sub(' ', normalize('NFKC', original))
            tokens = noun_terms(text[:256], original[:256])
            common = P112_COMMON
        else:
            tokens = card_gate.tokenizer().tokens(text[:256])
            common = COMMON
        for term in dict.fromkeys(tokens):
            if (term in common or len(term) < 2 or DURATION.fullmatch(term)
                    or (term.isascii() and (len(term) < 4 or not term.isalpha()))):
                continue
            frequency = self.frequency(term)
            if 0 < frequency <= len(self.corpus) * self.max_df_ratio:
                terms[term] = (term,)
        return terms

    def turn(self, current, previous):
        cleaned = card_gate.clean(current)
        named = self.named_entities(cleaned)
        primary = self.entities(cleaned, named, current)
        weak = {}
        if not named and FOLLOWUP.fullmatch(cleaned.strip()):
            for message in (previous or [])[-2:]:
                if message.get('role') == 'user':
                    original = message['text'][:128]
                    text = card_gate.clean(original)
                    weak.update(self.entities(text, self.named_entities(text), original))
        return EntityTurn(self.score_floor, primary, weak, has_explicit_recall(current), bool(named))


class EntityTurn:
    def __init__(self, score_floor, primary, weak, explicit, named):
        self.score_floor = score_floor
        self.primary = primary
        self.weak = weak
        self.explicit = explicit
        self.named = named
        self.matches = {}
        self.scores = {}

    def filter(self, rows, removed):
        retained = []
        for row in rows:
            ident = str(row['id'])
            if row.get('access_denied') or row.get('story') or (
                    row.get('sensitive') and not row.get('intimacy_summary_only')):
                removed[ident] = 'sensitive_or_story'
                continue
            source = EntityGate.source(row.get('quote'), row.get('summary'))
            current = self.overlap(self.primary, source)
            weak = self.overlap(self.weak, source) - current
            # Intimate evidence only logs counts and the rendering disposition.
            breadth = len({term for name in current for term in self.primary[name]
                           if mentions(source, term)})
            self.matches[ident] = dict(breadth=breadth, current=sorted(current), previous=sorted(weak),
                                       redacted=row.get('intimacy_summary_only', False))
            if self.explicit or current or weak:
                retained.append(row)
            else:
                removed[ident] = 'common_only'
        return retained

    def order(self, rows, degraded):
        from .runtime_sentence import pending

        def group(row):
            match = self.matches[str(row['id'])]
            return (not bool(match['current']), bool(row.get('intimacy_summary_only')), pending(row))

        best = {}
        for row in rows:
            key = group(row)
            best[key] = max(best.get(key, -float('inf')), row['score'])

        def rank(row):
            key = group(row)
            score = row['score']
            if (self.named and not degraded and key == (False, False, False)
                    and score >= max(self.score_floor, best[key] - NAMED_SCORE_MARGIN)):
                return (*key, 0, -self.matches[str(row['id'])]['breadth'], -int(row['date'].replace('-', '')), -score)
            return (*key, 1, 0, 0, -score)

        return sorted(rows, key=rank)

    @staticmethod
    def overlap(terms, source):
        return {name for name, surfaces in terms.items()
                if any(mentions(source, surface) for surface in surfaces)}

    def audit(self, removed):
        return dict(explicit_recall=self.explicit, candidates={
            ident: dict(shared_entities=[] if match['redacted'] else match['current'] + match['previous'],
                        shared_count=len(match['current']) + len(match['previous']),
                        rerank_score=self.scores.get(ident), reason=removed.get(ident))
            for ident, match in self.matches.items()
        } | {ident: dict(shared_entities=[], shared_count=0, reason=reason)
             for ident, reason in removed.items() if ident not in self.matches})
