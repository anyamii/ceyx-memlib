"""Replay a fixed synthetic exam and grade by card ID."""
import argparse
from importlib.resources import files
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ceyx.pipeline import recall_scenes
from examples.synthetic import NOW, OWNER, seed
from integrations.relay import Relay


def grade(expected, first, delivered):
    expected_ids = {expected} if expected is not None else set()
    return {
        "first": bool(expected_ids.intersection(first[:5])),
        "final": bool(expected_ids.intersection(delivered)),
        "passed": set(delivered) == expected_ids,
    }


def run(exam):
    with TemporaryDirectory() as directory:
        scenes, observatory = seed(Path(directory) / "exam.sqlite3")
        answers = {"observatory": observatory, None: None}
        seen = set()
        sessions = {}
        for line in exam:
            row = json.loads(line)
            if row["id"] in seen or not row["query"].strip():
                raise ValueError("duplicate question ID or empty query")
            seen.add(row["id"])
            result = recall_scenes(scenes, OWNER, row["query"], NOW)
            first = [candidate["id"] for candidate in result.pack.debug.get("retrieval", ())]
            session = row.get("session_id")
            relay = sessions.setdefault(session, Relay()) if session else Relay()
            _, delivered_items = relay.deliver(result.items)
            delivered = [item["id"] for item in delivered_items]
            yield dict(id=row["id"], **grade(answers[row["expected"]], first, delivered))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exam", type=Path, nargs="?")
    args = parser.parse_args()
    if args.exam:
        with args.exam.open(encoding="utf-8") as source:
            results = list(run(source))
    else:
        resources = files(__package__)
        exam = resources.joinpath("synthetic.jsonl").read_bytes()
        digest = resources.joinpath("synthetic.sha256").read_text().strip()
        if hashlib.sha256(exam).hexdigest() != digest:
            raise ValueError("Synthetic exam checksum mismatch")
        results = list(run(StringIO(exam.decode("utf-8"))))
    print(json.dumps(results, indent=2))
    if not results or not all(row["passed"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
