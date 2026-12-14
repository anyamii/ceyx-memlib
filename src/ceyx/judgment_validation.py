"""Validate card judgments against the reply they cite."""

LABELS = ["used_unique", "already_in_context", "unused", "unsure"]


class ValidationError(ValueError):
    pass


def validate(turns, judgments, *, stage="main"):
    expected = {(turn["turn_id"], card["card_id"]): (turn, card)
                for turn in turns for card in turn["cards"]}
    checked = {}
    for row in judgments:
        key = (row["turn_id"], row["card_id"])
        if key not in expected or key in checked:
            raise ValidationError(f"{stage}:extra_verdict")
        turn, card = expected[key]
        evidence, label = row["evidence"], row["label"]
        has_evidence = bool(evidence.strip())
        if (label not in LABELS or type(row["misled"]) is not bool or len(evidence) > 40
                or (evidence and evidence not in (turn["reply_text"] or ""))
                or (label == "unused" and evidence)
                or (label in ("used_unique", "already_in_context") and not has_evidence)
                or (row["misled"] and not has_evidence)):
            raise ValidationError(f"{stage}:bad_result")
        if not turn["reply_text"] or not card["text"]:
            row = {**row, "label": "unsure", "misled": False, "evidence": ""}
        checked[key] = row
    if checked.keys() != expected.keys():
        raise ValidationError(f"{stage}:missing_verdict")
    return [{**turn, "cards": [{**card, **checked[turn["turn_id"], card["card_id"]]}
                               for card in turn["cards"]]} for turn in turns]
