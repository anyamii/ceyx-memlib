"""Render and audit a policy-approved pack for a relay turn."""
from collections.abc import Mapping
import hashlib
import json


from ..recall_render import render_recall
from .attached_cards import attachment_allowed, attachment_visible


class Relay:
    def __init__(self, cooldown=20):
        self.cooldown = cooldown
        self.turn = 0
        self.until = {}

    def deliver_wire(self, wire, *, today=None, **kwargs):
        """Deliver a policy-approved wire pack using its position-aligned attachments."""
        return self.deliver(wire['items'], cards=wire.get('attachments'), today=today,
                            intimate_memory_authorized=wire['intimate_memory_authorized'], **kwargs)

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


def format_recall(items, attachments, *, evidence=None, bound_quotes=True, today=None,
                  intimate_memory_authorized=False):
    def validate_card(item, card, day):
        return (not (card.get("section_id") and card["section_id"] == item.get("section_id"))
                and attachment_allowed(card, intimate_memory_authorized)
                and attachment_visible(card, item.get("recall_day") or day)
                and (today is None or attachment_visible(card, today)))

    return render_recall(items, attachments, validate_card=validate_card, evidence=evidence,
                         bound_quotes=bound_quotes, today=today)
