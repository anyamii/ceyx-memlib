"""Deterministic, offline retrieval models for synthetic snapshots."""
import hashlib
import re
import time

import numpy as np

from .index import BigramTokenizer
from .retrieval_models import RetrievalModels, register_retrieval_models


class OffsetTokenizer:
    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        spans = [match.span() for match in re.finditer(r'[a-zA-Z0-9]+|[^\s]', text)]
        return dict(input_ids=list(range(len(spans))), offset_mapping=spans)

    def encode(self, text, *, add_special_tokens=False):
        return self(text)['input_ids']


class FakeDenseModel:
    dimensions = 1024
    tokenizer = OffsetTokenizer()
    terms = BigramTokenizer()

    def encode(self, texts):
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in zip(vectors, texts):
            for term in self.terms.tokens(text):
                digest = hashlib.sha256(term.encode()).digest()
                row[int.from_bytes(digest[:2], 'big') % self.dimensions] += (
                    1 if digest[2] & 1 else -1)
            norm = np.linalg.norm(row)
            if norm:
                row /= norm
        return vectors


class OverlapReranker:
    tokenizer = OffsetTokenizer()
    terms = BigramTokenizer()

    def prepare(self, query, text, profile):
        return text

    def score(self, query, texts, *, deadline=None):
        query_terms = set(self.terms.tokens(query))
        scores = []
        for text in texts:
            if deadline is not None and time.perf_counter() >= deadline:
                return None
            terms = set(self.terms.tokens(text))
            scores.append(len(query_terms & terms) / max(1, len(query_terms | terms)))
        return scores


register_retrieval_models('fake', lambda: RetrievalModels(FakeDenseModel(), OverlapReranker()))
