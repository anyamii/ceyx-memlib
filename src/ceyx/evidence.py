"""Evidence supplied to delivery by a snapshot-aware resolver."""
from typing import Protocol


class EvidenceResolver(Protocol):
    def quotes(self, source, query, now, previous):
        """Return verified excerpts for this source and turn, or an empty list."""


def revisions_agree(source, binding):
    if not isinstance(source, dict) or not isinstance(binding, dict):
        return False
    source_revision = source.get('revision')
    binding_revision = binding.get('revision')
    return (source_revision is not None and type(source_revision) is type(binding_revision)
            and source_revision == binding_revision)


def verifies_quote(message, binding, quote):
    if (not isinstance(message, dict) or message.get('safe') is False
            or message.get('variant_active') == 0):
        return False
    text = message.get('text')
    if (not isinstance(binding, dict) or not isinstance(quote, str) or not quote
            or not isinstance(text, str) or quote not in text):
        return False
    if not revisions_agree(message, {'revision': binding.get('message_revision')}):
        return False
    start, end = binding.get('start'), binding.get('end')
    if start is None and end is None:
        return text.find(quote) == text.rfind(quote)
    return (type(start) is int and type(end) is int and 0 <= start < end <= len(text)
            and text[start:end] == quote)
