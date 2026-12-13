"""Render and audit a policy-approved pack for a relay turn."""
from collections.abc import Mapping
from datetime import date
import hashlib
import json


from ceyx.integrations.attached_cards import attachment_allowed, attachment_visible


class Relay:
    def __init__(self, cooldown=20):
        self.cooldown = cooldown
        self.turn = 0
        self.until = {}

    def deliver(self, items, *, user_turn=True, cards=None, sidecar=None, evidence=None, bound_quotes=True, today=None,
                intimate_memory_authorized=False):
        if user_turn:
            self.turn += 1
            self.until = {key: value for key, value in self.until.items() if value[1] >= self.turn}
        if cards is None:
            cards = {}
        elif not isinstance(cards, Mapping):
            cards = {item["id"]: card for item, card in zip(items, cards, strict=True)}
        fingerprints = {}
        eligible = []
        for item in items:
            ident = item["id"]
            # Scene revisions already carry a digest of the complete body.
            # Different fragments from that same body share a cooldown.
            fingerprint_item = dict(item, text=None) if item.get("body_sha256") else item
            rendered, _ = format_recall(
                [fingerprint_item], [cards.get(ident)], bound_quotes=bound_quotes, today=today,
                intimate_memory_authorized=intimate_memory_authorized,
            )
            content = [rendered, *(fingerprint_item.get(key) for key in ("date", "summary", "text", "body_sha256"))]
            fingerprint = hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).digest()
            if ident not in self.until or self.until[ident][0] != fingerprint:
                fingerprints[ident] = fingerprint
                eligible.append(item)
        text, delivered = format_recall(
            eligible, [cards.get(item["id"]) for item in eligible],
            evidence=evidence, bound_quotes=bound_quotes, today=today,
            intimate_memory_authorized=intimate_memory_authorized,
        )
        for item in delivered:
            ident = item["id"]
            self.until[ident] = (fingerprints[ident], self.turn + self.cooldown)
        if sidecar is not None:
            with sidecar.open("a", encoding="utf-8") as out:
                out.write(json.dumps({
                    "turn": self.turn,
                    "delivered_ids": [item["id"] for item in delivered],
                    "cooled_count": len(items) - len(eligible),
                }) + "\n")
        return text, delivered


def select_sources(source, ceyx_text, archive_text=""):
    return "\n\n".join(text for name, text in (
        ("archive", archive_text), ("ceyx", ceyx_text),
    ) if text and source in (name, "both"))


def _quote_lines(item, today):
    lines = []
    quotes = item.get('bound_quotes')
    if not isinstance(quotes, list):
        return lines
    for quote in quotes[:2]:
        keys = ('message_id', 'section_id', 'date', 'rel_time', 'speaker')
        if not isinstance(quote, dict) or not all(
            isinstance(quote.get(key), str) and quote[key] and quote[key].splitlines() == [quote[key]]
            for key in keys
        ) or not isinstance(quote.get('text'), str) or not 0 < len(quote['text']) <= 80 or quote['text'].splitlines() != [quote['text']]:
            continue
        try:
            day = date.fromisoformat(quote['date'])
        except ValueError:
            continue
        year = today.year
        label = day.strftime('%m-%d' if day.year == year else '%Y-%m-%d')
        line = f"  原话 〔{label}，{quote['rel_time']}〕{quote['speaker']}：“{quote['text']}”"
        lines.append((line, {key: quote[key] for key in ('message_id', 'section_id', 'date', 'text')},
                      quote.get('health_flag') is True))
    return lines


def format_recall(items, attachments, *, evidence=None, bound_quotes=True, today=None,
                  intimate_memory_authorized=False):
    rows = []
    cutoff = today
    today = today or date.today()
    for item, card in zip(items, attachments):
        if card and (not attachment_allowed(card, intimate_memory_authorized)
                     or not attachment_visible(card, item.get("recall_day") or today)
                     or (cutoff is not None and not attachment_visible(card, cutoff))):
            card = None
        heading = ' · '.join(value.strip() for key in ('date', 'summary')
                             if isinstance(value := item.get(key), str) and value.strip())
        body = (item.get('text') or '').strip()[:300]
        quotes = _quote_lines(item, today) if bound_quotes else []
        if not heading and not body and card is None and not quotes:
            continue
        card_line = (f"  ↳ 现在：{card['card']} · {card['summary']} · 下一步：{card['next']}"
                     if card else '')
        rows.append([f'- {heading}' if heading else '', f'  {body}' if body else '', card_line,
                     dict(id=item['id'], attached_card=card), item.get('version'),
                     quotes])

    def row_lines(row):
        heading, body, card_line, _, _, quotes = row
        if not quotes:
            return filter(None, (heading, body, card_line))
        note = '  （旧事）' if any(q[2] for q in quotes) else ''
        return filter(None, (heading.replace('- ', '- Ceyx · ', 1), body,
                             *(q[0] for q in quotes), note, card_line))

    def render():
        return '\n'.join(['[Ceyx Recall]', *(line for row in rows for line in row_lines(row)),
                          '[/Ceyx Recall]'])

    excess = len(render()) - 900
    # Preserve the order and complete card lines. Trim later bodies first.
    for index in reversed(range(len(rows))):
        if excess <= 0:
            break
        body = rows[index][1]
        if body:
            shortened = body[:max(0, len(body) - excess)].rstrip()
            if len(shortened) <= 2:
                shortened = ''
            excess -= len(body) - len(shortened) + (not shortened)
            rows[index][1] = shortened
    for row in reversed(rows):
        if len(render()) <= 900:
            break
        if row[5] and ' · ' in row[0]:
            heading_date, summary = row[0].split(' · ', 1)
            excess = len(render()) - 900
            row[0] = (heading_date + ' · ' + summary[:max(0, len(summary) - excess)].rstrip()
                      if len(summary) > excess else heading_date)
    for row in reversed(rows):
        while row[5] and len(render()) > 900:
            row[5].pop()
    while rows and len(render()) > 900:
        rows.pop()
    if evidence is not None:
        for row in rows:
            item = dict(id=row[3]['id'], version=row[4], text='\n'.join(row_lines(row)))
            if row[5]:
                item['bound_quotes'] = [quote[1] for quote in row[5]]
            evidence.append(item)
    return (render(), [row[3] for row in rows]) if rows else ('', [])
