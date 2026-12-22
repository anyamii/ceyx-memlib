"""Build the P62 wire response from policy-approved retrieval results."""
from .delivery_policy import delivery_policy
from .integrations.attached_cards import attached_cards


def p62_shadow_pack(pack, backend, *, query=None, now=None, previous=(), sections=None,
                    previous_seal=None, cooled_seals=(), include_text=True, evidence=None,
                    db_path=None, owner_id=None, as_of=None):
    policy = delivery_policy()
    delivery_context = getattr(pack, '_delivery_context', pack.debug)
    section_gate = policy.section_gate(pack, backend, query=query, sections=sections,
                                       previous=previous_seal, cooled=cooled_seals)
    if section_gate is None:
        return dict(text='', items=[], intimate_memory_authorized=False,
                    delivery_rules_sha256=policy.rules_sha256, debug={},
                    timings_ms=pack.timings_ms)
    intimate_memory_authorized = delivery_context.get('intimate_memory_authorized') is True
    linked = bool(db_path and owner_id and as_of is not None and include_text)
    cards = []
    items = []
    for selected in pack.items:
        ident = selected['id']
        source = backend.engine.by[ident]
        if section_gate.blocks(source):
            continue
        card = dict(id=ident, date=source['date'], score=selected['score'],
                    sentence_count=int('sentence' in selected) + len(selected.get('summary_sentences', ())))
        item = dict(id=ident, score=selected['score'], summary='', text='')
        if linked and source.get('diary_source') == 'ceyx' and source.get('section_id'):
            item['section_id'] = card['section_id'] = source['section_id']
            if source.get('recall_day'):
                item['recall_day'] = source['recall_day']
        if 'cosine' in selected:
            card['cosine'] = selected['cosine']
        excerpt = selected.get('recall_excerpt', selected.get('date_excerpt'))
        if not section_gate.explicit and section_gate.reviewed_normal(source):
            # Ceyx can share one summary across every fragment in a section.
            # Only the reviewed fragment text is approved for proactive delivery.
            if include_text:
                item.update(text=source['text'][:600], date=card['date'])
        elif excerpt is not None:
            if include_text:
                item.update(date=card['date'], summary=excerpt)
        elif 'intimacy_body_stripped' in selected.get('reason', ()):
            if include_text:
                item.update(date=card['date'], summary=selected.get('summary', ''))
        elif include_text and selected.get('short_section_body'):
            item.update(summary=selected['summary'], text=source['text'][:600], date=card['date'],
                        short_section_body=True)
        elif include_text:
            item.update(summary=backend.summaries.get(ident, {}).get('summary', ''),
                        text=source['text'][:600], date=card['date'])
        if policy.blocks_wire(source, selected, item, intimate_memory_authorized):
            continue
        if (excerpt is None and 'intimacy_body_stripped' not in selected.get('reason', ())
                and include_text and query is not None and evidence is not None):
            quotes = evidence.quotes(source, query, now, previous)
            if quotes:
                item['bound_quotes'] = quotes
        cards.append(card)
        items.append(item)
    for ident in delivery_context.get('sealed_candidates', ()):
        section_gate.blocks(backend.engine.by[ident])
        if section_gate.candidate:
            break
    items, cards, sealed = section_gate.apply(items, cards)
    attachments = (attached_cards(items, {'cards': cards}, aliases_path=None, threads_dir=None,
                                  db_path=db_path, owner_id=owner_id, as_of=as_of)
                   if linked else None)
    raw = delivery_context.get('raw_sentence_audit', {})
    raw_fields = ('triggered', 'cues', 'status', 'message_id', 'date', 'speaker', 'rrf', 'dot')
    gate = {'card_gate': delivery_context['card_gate']} if 'card_gate' in delivery_context else {}
    if sealed:
        gate['sealed_section_id'] = sealed
    return dict(policy_version=f"P62-A-turn-v3-{getattr(backend, 'shadow_version', '20261120')}", text=delivery_context.get('raw_shadow_delivery', ''),
                items=items, **({'attachments': attachments} if linked else {}),
                intimate_memory_authorized=intimate_memory_authorized,
                delivery_rules_sha256=policy.rules_sha256,
                debug=dict(cards=cards, raw_sentence={key: raw[key] for key in raw_fields if key in raw},
                           total_chars=len(pack.text), **gate),
                timings_ms=pack.timings_ms,
                **({'degraded': delivery_context['degraded']} if 'degraded' in delivery_context else {}))
