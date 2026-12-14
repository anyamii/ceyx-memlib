"""Evidence supplied to delivery by a snapshot-aware resolver."""
from typing import Protocol


class EvidenceResolver(Protocol):
    def quotes(self, source, query, now, previous):
        """Return verified excerpts for this source and turn, or an empty list."""


def revisions_agree(source, binding):
    # Legacy bindings identify their section by the exact claim in its body.
    return binding.get('revision') == source.get('revision')


def verifies_quote(message, binding, quote):
    if (not isinstance(message, dict) or message.get('safe') is False
            or message.get('variant_active') == 0):
        return False
    text = message.get('text')
    if not quote or not isinstance(text, str) or quote not in text:
        return False
    if not revisions_agree(message, {'revision': binding.get('message_revision')}):
        return False
    start, end = binding.get('start'), binding.get('end')
    if start is None and end is None:
        return text.find(quote) == text.rfind(quote)
    return (type(start) is int and type(end) is int and 0 <= start < end <= len(text)
            and text[start:end] == quote)
