"""Model interfaces used by snapshot retrieval."""
from dataclasses import dataclass
from typing import Protocol


class DenseModel(Protocol):
    tokenizer: object

    def encode(self, texts):
        """Return one normalized dense vector per input text."""


class Reranker(Protocol):
    tokenizer: object

    def prepare(self, query, text, profile):
        """Prepare the document input for candidate scoring."""

    def score(self, query, texts, *, deadline=None):
        """Return scores in input order, or None if the deadline expires."""


@dataclass(frozen=True)
class RetrievalModels:
    dense: DenseModel
    reranker: Reranker


@dataclass(frozen=True)
class RetrievalDefaults:
    """Deployment factories used by entry points without explicit inputs."""

    models: object
    snapshot: object
    sentences: object


_defaults = None


def register_retrieval_defaults(defaults: RetrievalDefaults):
    global _defaults
    _defaults = defaults


def retrieval_defaults():
    if _defaults is None:
        raise ValueError("Supply snapshot data and retrieval models or register deployment defaults")
    return _defaults


_model_factories = {}


def register_retrieval_models(name, factory):
    _model_factories[name] = factory


def retrieval_models(name):
    return _model_factories[name]()
