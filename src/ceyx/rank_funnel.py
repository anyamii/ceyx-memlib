"""Offline P50 selection experiments."""
from dataclasses import dataclass
import hashlib
import re

from .delivery_privacy import SENSITIVE

from .dedupe import correction_signature


@dataclass(frozen=True)
class RankFunnel:
    rerank_limit: int = 10
    close_third: bool = False
    deduplicate: bool = False
    reviewed_sentences: frozenset[str] = frozenset()

    def __post_init__(self):
        if self.rerank_limit not in (10, 20, 40):
            raise ValueError("P50 fast rerank limits are 10, 20 and 40")


THIRD_MAX_GAP = 0.5
SAME_DAY_OVERLAP = 0.65


def duplicate(left, right, corpus):
    if left["id"] == right["id"]:
        return True
    first, second = (corpus[item["id"]] for item in (left, right))
    if correction_signature(first["text"]) != correction_signature(second["text"]):
        return False
    parent = first.get("parent_id")
    if parent and parent.startswith("scene_") and parent == second.get("parent_id"):
        return True
    if first["date"] != second["date"]:
        return False
    if set(left.get("message_ids", [])) & set(right.get("message_ids", [])):
        return True

    first_text, second_text = (re.sub(r"[^\w]+", "", item["text"].casefold())
                               for item in (first, second))
    if first_text and first_text == second_text:
        return True

    def grams(text):
        return {text[i:i + 4] for i in range(len(text) - 3)}

    a, b = grams(first_text), grams(second_text)
    return bool(a and b and len(a & b) / len(a | b) >= SAME_DAY_OVERLAP)


SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?])(?=[^。！？!?”’」』）])")


def sentence_spans(text):
    for line_index, line in enumerate(text.splitlines()):
        for sentence_index, sentence in enumerate(SENTENCE_BOUNDARY.split(line.removeprefix("- "))):
            if sentence.strip():
                yield line_index, sentence_index, sentence


def reviewed_candidate(row, approvals):
    """Retain only manually approved sentence spans from this exact fragment."""
    if (row.get("lane") != "diary" or row.get("access_denied") or row.get("story")
            or row.get("domain") == "intimacy" or row.get("intimacy") == "intimate"):
        return None
    fragment = hashlib.sha256(row["quote"].encode()).hexdigest()
    safe_lines = {}
    for line_index, sentence_index, sentence in sentence_spans(row["quote"]):
        digest = hashlib.sha256(sentence.encode()).hexdigest()
        approval = f"{fragment}:{line_index}:{sentence_index}:{digest}"
        if approval in approvals and not SENSITIVE.search(sentence):
            safe_lines.setdefault(line_index, []).append(sentence)
    if not safe_lines:
        return None
    text = "\n".join("".join(sentences).strip() for sentences in safe_lines.values())
    return row | dict(summary=text, quote=text, sensitive=False, summary_method="P50_reviewed")
