"""Text generation contract and deterministic, offline replay."""
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from typing import Mapping, Protocol


class TextError(str, Enum):
    TIMEOUT = "timeout"
    NONZERO_EXIT = "nonzero_exit"
    PARSE = "parse"
    QUOTA = "quota"


USAGE_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")


@dataclass(frozen=True)
class TextResult:
    text: str | None = None
    usage: tuple[Mapping[str, int], ...] = ()
    error: TextError | None = None
    elapsed: float | None = None
    exit_code: int | None = None

    @property
    def totals(self) -> dict[str, int | None]:
        return {
            field: sum(row[field] for row in self.usage)
            if self.usage and all(type(row.get(field)) is int for row in self.usage)
            else None
            for field in USAGE_FIELDS
        }


class TextModel(Protocol):
    def generate(self, prompt: str, *, model: str, timeout: float,
                 schema: dict | None = None) -> TextResult: ...


def prompt_digest(prompt: str) -> str:
    return sha256(prompt.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RecordedTextModel:
    responses: Mapping[str, TextResult]

    def generate(self, prompt: str, *, model: str, timeout: float,
                 schema: dict | None = None) -> TextResult:
        return self.responses[prompt_digest(prompt)]
