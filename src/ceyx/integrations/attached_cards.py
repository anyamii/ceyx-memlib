"""Resolve linked sections and legacy aliases to current thread attachments."""
from contextlib import closing
from datetime import date, datetime
import json
import re
import sqlite3
from pathlib import Path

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


class LinkedAttachment(dict):
    """Keep the policy-only title out of serialized attachment fields."""

    def __init__(self, *, parent_title, **fields):
        super().__init__(fields)
        self.parent_title = parent_title


def attachment_allowed(card, authorized):
    latest = card.get('section_id') is not None
    if latest and card.get('domain') == 'intimacy':
        return False
    text = ' '.join(card.get(key) or '' for key in ('card', 'next', 'title'))
    return not delivery_policy().blocks_wire(
        {**card, 'parent_title': getattr(card, 'parent_title', card.get('parent_title')), 'text': text}, {}, {'text': text, 'summary': card.get('summary') or ''},
        authorized is True and not latest,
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


def _latest_sections(db_path, owner_id, section_id, day):
    if not db_path or not owner_id:
        return []
    try:
        with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""
                WITH valid AS (
                    SELECT l.card_name, s.section_id, i.day, s.ordinal, l.created_at,
                           i.title AS parent_title, s.heading, s.summary, s.body_md, coalesce(s.domain, i.domain) AS domain
                    FROM card_links l
                    JOIN impressions i ON i.id = l.impression_id AND i.current_revision = l.section_revision
                    JOIN sections s ON s.impression_id = i.id AND s.revision = i.current_revision
                                   AND s.section_id = l.section_id
                    WHERE i.owner_id = ? AND i.day <= ? AND i.status = 'active'
                      AND i.deleted_at IS NULL AND l.active = 1
                ), ranked AS (
                    SELECT *, row_number() OVER (
                        PARTITION BY card_name
                        ORDER BY day DESC, ordinal DESC, created_at DESC, section_id
                    ) AS position
                    FROM valid
                    WHERE card_name IN (SELECT card_name FROM valid WHERE section_id = ?)
                )
                SELECT * FROM ranked WHERE position = 1
                ORDER BY day DESC, ordinal DESC, created_at DESC, section_id, card_name
            """, (owner_id, day.isoformat(), section_id)).fetchall()
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return []

    snapshots = []
    for row in rows:
        if row['section_id'] == section_id or row['domain'] == 'intimacy':
            continue
        body = row['body_md'].strip()
        summary = (row['summary'] or '').strip()
        text = body if 0 < len(body) < 200 else summary
        if not text:
            continue
        snapshot = LinkedAttachment(parent_title=row['parent_title'], card=row['card_name'], section_id=row['section_id'],
                        updated_at=row['day'], title=row['heading'] or '',
                        summary=text, domain=row['domain'])
        # Check the entire section, including text omitted from the attachment.
        source = dict(snapshot, parent_title=row['parent_title'], text=body, summary=summary)
        if (not delivery_policy().blocks_wire(source, {}, dict(text=body, summary=summary), False)
                and attachment_allowed(snapshot, False)):
            snapshots.append(snapshot)
    return snapshots


def attached_cards(items, debug, *, aliases_path, threads_dir, intimate_memory_authorized=False, as_of=None,
                   db_path=None, owner_id=None):
    """Return one snapshot or None per slice, with at most two attachments.

    Linked sections require an explicit read-only database, owner and calendar bound.
    Legacy slices continue to resolve via alias files.
    """
    attachments = [None] * len(items)
    aliases = None
    rows = debug.get('cards', []) if isinstance(debug, dict) else []
    metadata_by_id = {str(row['id']): row for row in rows
                      if isinstance(row, dict) and 'id' in row} if isinstance(rows, list) else {}
    count = 0
    cards = {}
    attached_section_ids = set()
    for index, item in enumerate(items):
        metadata = metadata_by_id.get(str(item['id']), {})
        section_id = item.get('section_id') or metadata.get('section_id')
        if section_id and db_path and owner_id:
            try:
                day = _calendar_day(item.get('recall_day') or as_of)
                if as_of is not None:
                    day = min(day, _calendar_day(as_of))
            except (TypeError, ValueError):
                continue
            for snapshot in _latest_sections(db_path, owner_id, section_id, day):
                if snapshot['section_id'] in attached_section_ids:
                    continue
                attachments[index] = snapshot
                attached_section_ids.add(snapshot['section_id'])
                count += 1
                break
            if count == 2:
                break
            continue
        if aliases is None:
            aliases = _aliases(aliases_path) if aliases_path is not None else []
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
