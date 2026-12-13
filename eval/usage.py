"""Validate usage labels and literal reply excerpts from an offline judge."""

import json


JUDGE_RUBRIC = """Evaluate each delivered card or quote on its own.
A reply can use a fact without naming its source. Mark usage only when the fact
helps answer the user. Commentary about retrieval alone is unused. Use
already_in_context when the fact was available in the active conversation,
and unsure when the supplied context is insufficient to distinguish usage.
For dated quotes, check whether the reply treats an earlier event as current.
The next message in the same session may clarify a misunderstanding. A
correction about an unrelated fact is insufficient. A misled verdict needs a
literal excerpt from this turn's reply showing the misuse. Copy at most 40
characters of contiguous reply text. For unused, leave evidence empty.
"""

LABELS = {"used_unique", "already_in_context", "unused", "unsure"}


class JudgeValidationError(ValueError):
    """A fixed diagnostic code safe to log without judge or reply content."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def validate(turns, judgments):
    expected = {(turn["turn_id"], card["card_id"]): (turn, card)
                for turn in turns for card in turn["cards"]}
    checked = {}
    for row in judgments:
        if not isinstance(row, dict) or not {'turn_id', 'card_id', 'evidence', 'label', 'misled'} <= row.keys():
            raise JudgeValidationError("invalid_judgment_shape")
        if not isinstance(row["turn_id"], str) or not isinstance(row["card_id"], str):
            raise JudgeValidationError("invalid_judgment_id")
        key = (row["turn_id"], row["card_id"])
        if key not in expected or key in checked:
            raise JudgeValidationError("unexpected_or_duplicate_judgment")
        turn, card = expected[key]
        evidence, label = row["evidence"], row["label"]
        if not isinstance(label, str) or label not in LABELS:
            raise JudgeValidationError("invalid_label")
        if type(row["misled"]) is not bool:
            raise JudgeValidationError("invalid_misled_flag")
        if not isinstance(evidence, str) or len(evidence) > 40 or (evidence and not evidence.strip()):
            raise JudgeValidationError("invalid_evidence")
        if evidence and evidence not in (turn["reply_text"] or ""):
            raise JudgeValidationError("evidence_absent_from_reply")
        if ((label == "unused" and evidence)
                or (label in ("used_unique", "already_in_context") and not evidence)
                or (row["misled"] and not evidence)):
            raise JudgeValidationError("evidence_conflicts_with_verdict")
        if not turn["reply_text"] or not card["text"]:
            row = {**row, "label": "unsure", "misled": False, "evidence": ""}
        checked[key] = row
    if checked.keys() != expected.keys():
        raise JudgeValidationError("incomplete_judgment_batch")
    return [{**turn, "cards": [{**card, **checked[turn["turn_id"], card["card_id"]]}
                               for card in turn["cards"]]} for turn in turns]


def quote_turn(turn, block, delivered):
    """Build one judge unit per quote from the relay's final in-memory evidence."""
    cards = []
    for item in delivered:
        if item["text"] not in block:
            raise JudgeValidationError("item_absent_from_delivered_block")
        for quote in item.get("bound_quotes", ()):
            text = quote["text"]
            if f'：“{text}”' not in item["text"]:
                raise JudgeValidationError("quote_absent_from_delivered_item")
            card_id = json.dumps([item["id"], quote["section_id"],
                                  quote["message_id"], quote["date"]])
            cards.append({**quote, "card_id": card_id, "source_date": quote["date"]})
    return {**turn, "cards": cards}


def next_user_messages(turns):
    """Index next complete user messages within known sessions in chronological input."""
    following = {}
    result = {}
    for turn in reversed(turns):
        session = turn.get("session_id")
        successor = following.get(session)
        result[turn["turn_id"]] = (
            (successor.get("user_text") or "")[:200]
            if successor and successor.get("complete", True) else ""
        )
        if session:
            following[session] = turn
    return result
