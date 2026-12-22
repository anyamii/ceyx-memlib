"""First-layer switches shared by the private replay and synthetic P62 runner."""
from functools import partial
import re

from .index import is_zh_stop_bigram
from .inject import SnapshotBackend
from .snapshot_ranking import ReplayRetrieval, source


STOP_WORDS = (
    "什么 怎么 多少 一般 那个 这个 有没有 是否 "
    "我 你 他 她 它 的 了 吗 呢 呀 吧 是 几 啊 哦 嗯"
).split()
STOP_PATTERN = re.compile("|".join(STOP_WORDS))
DIARY_MINIMUM = 5
GENERIC_DIARY_METADATA = ("今天", "今日", "昨天", "日印象")


class FirstLayerReplay(ReplayRetrieval):
    reuse_fts = True

    def __init__(self, engine, *, filter_query, include_diary_metadata=True):
        super().__init__(engine)
        self.filter_query = filter_query
        if include_diary_metadata:
            self.add_diary_metadata()

    def add_diary_metadata(self):
        tokenize = self.engine.tok.tokens
        generic_terms = {term for label in GENERIC_DIARY_METADATA for term in tokenize(label)}
        for i, row in enumerate(self.engine.c):
            if source(row) != "diary":
                continue
            fields = (row.get("title"), row.get("section_title"), *(row.get("cues") or ()))
            seen = set(self.tokens[i].split()) | generic_terms
            extra = dict.fromkeys(term for field in fields if field
                                  for term in tokenize(field) if term not in seen)
            if extra:
                self.tokens[i] += " " + " ".join(extra)

    def add_summaries(self, summaries):
        for i, row in enumerate(self.engine.c):
            if source(row) == "diary":
                summary = summaries.get(row["id"], {}).get("summary")
                if summary and summary.strip():
                    self.tokens[i] += " " + " ".join(self.engine.tok.tokens(summary))

    def bm25_terms(self, text):
        original = [term for term in super().bm25_terms(text) if not is_zh_stop_bigram(term)]
        if not self.filter_query:
            return original
        # Replace each stop word with a boundary. Preserve isolated tokens
        # that were already present, without creating new singleton tokens.
        spans = iter(STOP_PATTERN.finditer(text.lower()))
        span = next(spans, None)
        retained = []
        for run in re.finditer(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+", text.lower()):
            for offset, token in enumerate(super().bm25_terms(run[0])):
                start = run.start() + offset
                while span and span.end() <= start:
                    span = next(spans, None)
                if (not span or start + len(token) <= span.start()) and not is_zh_stop_bigram(token):
                    retained.append(token)
        return retained or original


class FirstLayerBackend(SnapshotBackend):
    def __init__(self, snapshot, switches="", *, raw_sentence_directory=None, cosine_floor=None,
                 include_diary_metadata=True, **backend_options):
        self.diary_floor = "C" in switches
        super().__init__(snapshot=snapshot, wrap_engine=partial(
            FirstLayerReplay, filter_query="B" in switches,
            include_diary_metadata=include_diary_metadata),
                         raw_sentence_directory=raw_sentence_directory, **backend_options)
        self.engine.cosine_floor = cosine_floor
        if "A" in switches:
            self.engine.add_summaries(self.summaries)

    def rerank_ids(self, pool, limit, sentence_limit):
        if not self.diary_floor:
            return super().rerank_ids(pool, limit, sentence_limit)
        diary = [row["id"] for row in pool if row["lane"] == "diary"]
        selected = set(diary[:min(limit, DIARY_MINIMUM)])
        for row in pool:
            if len(selected) == limit:
                break
            selected.add(row["id"])
        return [row["id"] for row in pool if row["id"] in selected]
