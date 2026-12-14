"""Resolve approved slice aliases to current thread-card snapshots."""
from datetime import date, datetime
import json
import re

from ..delivery_policy import delivery_policy

_HAN = re.compile(r'[\u3400-\u9fff\U00020000-\U000323af]')
_WORD = '[a-z0-9_]'


def _aliases(path):
    try:
        entries = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    matches = []
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict):
            continue
        filename = entry.get('card')
        if not isinstance(filename, str) or not re.fullmatch(r'[\w-]+\.md', filename):
            continue
        surfaces = entry.get('surface')
        for surface in surfaces if isinstance(surfaces, list) else ():
            if not isinstance(surface, str) or not (surface := surface.strip().casefold()):
                continue
            if _HAN.search(surface) and len(_HAN.findall(surface)) < 2:
                continue
            before = rf'(?<!{_WORD})' if re.fullmatch(_WORD, surface[0]) else ''
            after = rf'(?!{_WORD})' if re.fullmatch(_WORD, surface[-1]) else ''
            matches.append((len(surface), re.compile(before + re.escape(surface) + after), filename))
    return sorted(matches, key=lambda match: -match[0])


def _card(directory, filename):
    try:
        lines = (directory / filename).read_text(encoding='utf-8').splitlines()
        if not lines or lines[0] != '---':
            return None
        end = lines.index('---', 1)
        fields = {}
        for line in lines[1:end]:
            key, _, value = line.partition(':')
            if key in ('summary', 'next', 'updated_at', 'intimacy', 'domain'):
                fields[key] = json.loads(value)
        if not all(isinstance(fields.get(key), str) for key in ('summary', 'next', 'updated_at')):
            return None
        updated = _calendar_day(fields['updated_at'])
    except (OSError, ValueError):
        return None
    return updated, dict(card=filename, **fields)


def _source_date(item, metadata):
    for row in (item, metadata):
        for key in ('date', 'source_date'):
            value = row.get(key)
            if isinstance(value, str):
                try:
                    return date.fromisoformat(value)
                except ValueError:
                    continue
    return None


def attachment_allowed(card, authorized):
    text = ' '.join(card.get(key) or '' for key in ('card', 'next'))
    return not delivery_policy().blocks_wire(
        {**card, 'text': text}, {}, {'text': text, 'summary': card.get('summary') or ''},
        authorized is True,
    )


def _calendar_day(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        return datetime.fromisoformat(value).date()
    raise ValueError("missing calendar date")


def attachment_visible(card, as_of):
    try:
        return _calendar_day(card.get("updated_at")) <= _calendar_day(as_of)
    except (TypeError, ValueError):
        return False


def attached_cards(items, debug, *, aliases_path, threads_dir, intimate_memory_authorized=False, as_of=None):
    """Return one snapshot or None per slice, with at most two attachments."""
    attachments = [None] * len(items)
    aliases = _aliases(aliases_path) if items else []
    if not aliases:
        return attachments
    rows = debug.get('cards', []) if isinstance(debug, dict) else []
    metadata_by_id = {str(row['id']): row for row in rows
                      if isinstance(row, dict) and 'id' in row} if isinstance(rows, list) else {}
    count = 0
    cards = {}
    for index, item in enumerate(items):
        metadata = metadata_by_id.get(str(item['id']), {})
        text = '\n'.join(value for row in (item, metadata)
                         for key in ('summary', 'body', 'text', 'quote')
                         if isinstance(value := row.get(key), str)).casefold()
        source_date = _source_date(item, metadata)
        for _, pattern, filename in aliases:
            if not pattern.search(text):
                continue
            if filename not in cards:
                cards[filename] = _card(threads_dir, filename)
            if cards[filename] is None:
                continue
            updated, snapshot = cards[filename]
            if (not attachment_visible(snapshot, item.get("recall_day") or as_of or date.today())
                    or (as_of is not None and not attachment_visible(snapshot, as_of))
                    or not attachment_allowed(snapshot, intimate_memory_authorized)):
                continue
            # A slice at least as current as the card needs no older snapshot.
            if source_date is not None and (updated - source_date).days <= 3:
                continue
            attachments[index] = snapshot
            count += 1
            break
        if count == 2:
            break
    return attachments
