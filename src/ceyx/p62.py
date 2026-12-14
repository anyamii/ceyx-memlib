"""Shared P62 turn configuration for frozen and synthetic backends."""
from .inject import Config
from .raw_sentence_trigger import RawSentenceTrigger


def p62_config(backend, *, rerank_budget_seconds=3.2, threshold=-7, **options):
    return Config(threshold=threshold, top_k=2, candidates=10, summary_only=True,
                  backend=backend, runtime_sentence=True, summary_sentence=True,
                  summary_budget_300=True, raw_sentence_lane=hasattr(backend, 'raw_sentence_index'),
                  raw_sentence_trigger=RawSentenceTrigger('A-turn-v3'),
                  rerank_budget_seconds=rerank_budget_seconds, intimacy_proactive_off=True,
                  **options)
