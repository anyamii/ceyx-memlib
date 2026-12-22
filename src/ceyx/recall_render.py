"""Render policy-approved recall items for a caller."""
from datetime import date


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


def render_recall(items, attachments=None, *, validate_card=None, evidence=None,
                  bound_quotes=True, today=None):
    rows = []
    today = today or date.today()
    if attachments is None:
        attachments = [None] * len(items)
    linked_ids = set()
    main_ids = {item.get('section_id') for item in items}
    # Defer updates that would duplicate a main hit until the budget is settled.
    deferred = []
    for item, card in zip(items, attachments):
        if card and (validate_card is None or not validate_card(item, card, today)):
            card = None
        heading = ' · '.join(value.strip() for key in ('date', 'summary')
                             if isinstance(value := item.get(key), str) and value.strip())
        body = (item.get('text') or '').strip()
        summary = item.get('summary')
        if isinstance(summary, str) and (
                item.get('short_section_body') is True or
                body == summary.strip() or
                (len(summary) > 600 and body == summary[:600].strip())):
            body = ''
        body = body[:300]
        quotes = _quote_lines(item, today) if bound_quotes else []
        if card and card.get('section_id'):
            if card['section_id'] in main_ids:
                deferred.append((item['id'], card))
                card = None
            elif card['section_id'] in linked_ids or len(linked_ids) == 2:
                card = None
            else:
                linked_ids.add(card['section_id'])
        if card and card.get('section_id'):
            card_line = f"  ↳ 最新：{card['updated_at']} · {card['title']} · {card['summary']}"
        else:
            card_line = (f"  ↳ 现在：{card['card']} · {card['summary']} · 下一步：{card['next']}"
                         if card else '')
        if not heading and not body and card is None and not quotes:
            continue
        rows.append([f'- {heading}' if heading else '', f'  {body}' if body else '', card_line,
                     dict(id=item['id'], attached_card={k: v for k, v in card.items() if k != 'parent_title'} if card else None), item.get('version'),
                     quotes, item.get('section_id')])

    def row_lines(row):
        heading, body, card_line, _, _, quotes, _ = row
        if not quotes:
            return filter(None, (heading, body, card_line))
        note = '  （旧事）' if any(q[2] for q in quotes) else ''
        return filter(None, (heading.replace('- ', '- Ceyx · ', 1), body,
                             *(q[0] for q in quotes), note, card_line))

    def render():
        return '\n'.join(['[Ceyx Recall]', *(line for row in rows for line in row_lines(row)),
                          '[/Ceyx Recall]'])

    # Linked updates are optional; preserve recalled content when possible.
    for row in reversed(rows):
        if len(render()) <= 900:
            break
        card = row[3]['attached_card']
        if card and card.get('section_id'):
            row[2] = ''
            row[3]['attached_card'] = None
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
        if row[0] and not row[5]:
            excess = len(render()) - 900
            row[0] = row[0][:max(3, len(row[0]) - excess)].rstrip().removesuffix(' ·')
        elif ' · ' in row[0]:
            heading_date, summary = row[0].split(' · ', 1)
            excess = len(render()) - 900
            row[0] = (heading_date + ' · ' + summary[:max(0, len(summary) - excess)].rstrip()
                      if len(summary) > excess else heading_date)
    for row in reversed(rows):
        while row[5] and len(render()) > 900:
            row[5].pop()
    while rows and len(render()) > 900:
        rows.pop()
    # Empty rows may have lost all their content during budget trimming.
    rows = [row for row in rows if any(row_lines(row))]
    retained = {row[6] for row in rows}
    linked_ids = {row[3]['attached_card']['section_id'] for row in rows
                  if row[3]['attached_card'] and row[3]['attached_card'].get('section_id')}
    by_id = {row[3]['id']: row for row in rows}
    for ident, card in deferred:
        target = card['section_id']
        row = by_id.get(ident)
        if row is None or target in retained or target in linked_ids or len(linked_ids) == 2:
            continue
        row[2] = f"  ↳ 最新：{card['updated_at']} · {card['title']} · {card['summary']}"
        if len(render()) <= 900:
            row[3]['attached_card'] = {k: v for k, v in card.items() if k != 'parent_title'}
            linked_ids.add(target)
        else:
            row[2] = ''
    if evidence is not None:
        for row in rows:
            item = dict(id=row[3]['id'], version=row[4], text='\n'.join(row_lines(row)))
            if row[5]:
                item['bound_quotes'] = [quote[1] for quote in row[5]]
            evidence.append(item)
    return (render(), [row[3] for row in rows]) if rows else ('', [])
