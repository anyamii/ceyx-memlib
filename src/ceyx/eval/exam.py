"""Grade scene retrieval and answer text in the delivered synthetic recall block."""
import argparse
from importlib.resources import files
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ceyx import CeyxStore
from ceyx.pipeline import recall_scenes
from ceyx.examples.synthetic import NOW, OWNER, seed
from ceyx.integrations.relay import Relay


def grade(expected, first, delivered, *, answer=None, block=""):
    expected_ids = {expected} if expected is not None else set()
    final = expected in delivered
    answer_found = bool(answer and answer.strip().casefold() in block.casefold())
    return {
        "first": expected in first[:5],
        "final": final,
        "delivered_without_answer": final and not answer_found,
        "passed": set(delivered) == expected_ids and (expected is None or answer_found),
    }


def seed_exam(path, corpus=None):
    if corpus is None:
        scenes, observatory = seed(path)
        chinese = scenes.write(
            owner_id=OWNER, day="2030-05-01", title="天文台望远镜校准",
            body_md="望远镜在西穹顶完成校准。", cues=["天文台", "望远镜"],
        )
        return scenes, {"observatory": observatory, "observatory-zh": chinese["id"]}

    scenes = CeyxStore(path)
    scenes.initialize()
    answers = {}
    for line in corpus:
        row = json.loads(line)
        label = row["id"]
        if not isinstance(label, str) or not label.strip() or label in answers:
            raise ValueError("duplicate or invalid scene label")
        scene = scenes.write(owner_id=OWNER, day=row["day"], title=row.get("title"),
                             body_md=row["body"], cues=row.get("cues", ()),
                             domain=row.get("domain", "general"))
        answers[label] = scene["id"]
    return scenes, answers


def run(exam, corpus=None):
    with TemporaryDirectory() as directory:
        scenes, answers = seed_exam(Path(directory) / "exam.sqlite3", corpus)
        seen = set()
        sessions = {}
        for line in exam:
            row = json.loads(line)
            if row["id"] in seen or not row["query"].strip():
                raise ValueError("duplicate question ID or empty query")
            seen.add(row["id"])
            label, answer = row["expected"], row.get("answer")
            if label is not None and (label not in answers or not isinstance(answer, str)
                                      or not answer.strip()):
                raise ValueError(f"Question {row['id']}: expected a known scene label and nonempty answer")
            result = recall_scenes(scenes, OWNER, row["query"], NOW)
            first = result.pack.debug.get("first_pass_ids", ())
            session = row.get("session_id")
            relay = sessions.setdefault(session, Relay()) if session else Relay()
            block, delivered_items = relay.deliver(result.items)
            delivered = [item["id"] for item in delivered_items]
            yield dict(id=row["id"], **grade(answers.get(label), first, delivered, answer=answer, block=block))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exam", type=Path, nargs="?")
    parser.add_argument("--scenes", type=Path, help="JSONL corpus whose scene IDs define expected labels.")
    args = parser.parse_args()
    if args.scenes and not args.exam:
        parser.error("--scenes requires a custom exam")
    if args.exam:
        with args.exam.open(encoding="utf-8") as source:
            if args.scenes:
                with args.scenes.open(encoding="utf-8") as corpus:
                    results = list(run(source, corpus))
            else:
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
