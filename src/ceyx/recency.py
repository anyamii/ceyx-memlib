"""Opt-in date ordering within groups of semantically similar candidates."""
from datetime import date
from functools import lru_cache
import json
from pathlib import Path

MIN_TOPIC_COSINE = 0.85


@lru_cache(maxsize=1)
def terms():
    return tuple(json.loads(Path(__file__).with_name("recency_terms.json").read_text(encoding="utf-8")))


def has_recency_intent(current, previous_messages):
    previous = previous_messages[-1].get("text", "") if previous_messages else ""
    return any(term in current or term in previous for term in terms())


def newest_within_topics(rows, engine, eligible):
    from numpy.linalg import norm

    groups = []
    for slot, row in enumerate(rows):
        if not eligible(row):
            continue
        try:
            day = date.fromisoformat(row.get("date"))
        except (TypeError, ValueError):
            continue
        vector = engine.v[engine.ix[row["id"]]]
        length = norm(vector)
        if not length > 0:
            continue
        unit = vector / length
        member = (slot, day, unit)
        for group in groups:
            if all(unit @ other[2] >= MIN_TOPIC_COSINE for other in group):
                group.append(member)
                break
        else:
            groups.append([member])

    ordered = list(rows)
    for group in groups:
        newest_first = sorted(group, key=lambda member: member[1], reverse=True)
        for target, source in zip(group, newest_first):
            ordered[target[0]] = rows[source[0]]
    return ordered
