"""Dependency-free delivery classifier shared with the relay."""
import hashlib
import json
from pathlib import Path
import re
from unicodedata import normalize

from .settings import load_settings

_RULES = load_settings('delivery-privacy.json')
RULES_SHA256 = hashlib.sha256(
    Path(__file__).read_bytes() + json.dumps(_RULES, sort_keys=True).encode()
).hexdigest()

SENSITIVE = re.compile(_RULES.get('sensitive', r'(?!)'), re.I)
_WORK_INTIMACY = re.compile(_RULES.get('work_exception', r'(?!)'))


def has_sensitive_text(text):
    return bool(SENSITIVE.search(_WORK_INTIMACY.sub(' ', text)))


def is_intimate(row):
    """Honor existing labels and the frozen P16 masked-summary marker."""
    return (row.get("domain") == "intimacy"
            or row.get("intimacy") == "intimate"
            or (row.get("summary") or "").strip() == "\u4eb2\u5bc6内容")


_STICKER = re.compile(r':[\w+.-]+:')
_PRIVATE_INTERACTION = re.compile(_RULES.get('private_interaction', r'(?!)'), re.I)


def _without_stickers(text):
    parts = []
    end = 0
    for match in _STICKER.finditer(text):
        if match.start() < end:
            continue
        parts.append(text[end:match.start()])
        parts.append(' ')
        end = match.end()
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
        if text[start:start + 1] == '(':
            depth = 1
            for i in range(start + 1, len(text)):
                depth += (text[i] == '(') - (text[i] == ')')
                if depth == 0:
                    end = i + 1
                    break
    return ''.join(parts) + text[end:]


def delivery_intimacy(row):
    """Honor frozen privacy labels and inspect every text field that can reach delivery."""
    if is_intimate(row):
        return True
    for key in ('quote', 'title', 'section_title', 'parent_title', 'summary'):
        text = _without_stickers(normalize('NFKC', row.get(key) or ''))
        if _PRIVATE_INTERACTION.search(text) or has_sensitive_text(text):
            return True
    return False
