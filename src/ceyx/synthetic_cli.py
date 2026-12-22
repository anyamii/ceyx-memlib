"""Run the P62 path with deterministic, offline retrieval models."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from .delivery_pack import p62_shadow_pack
from .delivery_policy import use_delivery_policy
from .scene_delivery import SceneDeliveryPolicy
from .inject import inject
from .recall_render import render_recall
from .integrations.relay import Relay
from .synthetic_backend import synthetic_config_for_rows

EXAMPLE_TIME = datetime.fromisoformat("2030-05-05T12:00:00+00:00")
EXAMPLE_NAMES = {"observatory": "example-telescope", "observatory-zh": "example-telescope-zh"}


def fixture(path):
    return Path(__file__).resolve().parent / path


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class OfflineRecall:
    def __init__(self, scenes):
        self.config = synthetic_config_for_rows(scenes)
        self.backend = self.config.backend
        self.first = []
        self.vector_used = False
        self.policy = SceneDeliveryPolicy()
        run = self.backend.engine.run

        def record_ranking(*args, **kwargs):
            result = run(*args, **kwargs)
            self.first[:] = result["ranked"][:5]
            self.vector_used |= any(dense for _, dense in result["lanes"].values())
            return result

        self.backend.engine.run = record_ranking

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        executor = getattr(self.backend, "_rerank_executor", None)
        if executor is not None:
            executor.shutdown()
        for database, _ in self.backend.engine._fts_cache.values():
            database.close()

    def recall(self, query, now, *, db_path=None, owner_id=None, as_of=None):
        self.first.clear()
        self.vector_used = False
        with use_delivery_policy(self.policy):
            pack = inject(query, now, config=self.config)
            wire = p62_shadow_pack(pack, self.backend, query=query, now=now, sections={},
                                   evidence=self.backend.evidence_resolver,
                                   db_path=db_path, owner_id=owner_id, as_of=as_of)
            if "attachments" in wire:
                return Relay().deliver_wire(wire, today=now.date())
        return render_recall(wire["items"], today=now.date())


def grade(exam, scenes, aliases):
    labels = {scene["id"] for scene in scenes}
    seen = set()
    with OfflineRecall(scenes) as runner:
        for question in exam:
            ident = question["id"]
            query = question["query"]
            if ident in seen or not query.strip():
                raise ValueError("duplicate question ID or empty query")
            seen.add(ident)
            expected = question["expected"]
            expected = aliases.get(expected, expected)
            answer = question.get("answer")
            if expected is not None and (expected not in labels or not isinstance(answer, str)
                                         or not answer.strip()):
                raise ValueError(f"Question {ident}: expected a known scene and nonempty answer")
            block, items = runner.recall(query, EXAMPLE_TIME)
            delivered = {item["id"] for item in items}
            final = expected in delivered
            found = bool(answer and answer.strip().casefold() in block.casefold())
            yield dict(id=ident, first=expected in runner.first, final=final,
                       delivered_without_answer=final and not found,
                       passed=delivered == ({expected} if expected else set())
                       and (expected is None or found))


def exam_main():
    parser = argparse.ArgumentParser(description="Grade the offline synthetic recall exam.")
    parser.add_argument("exam", type=Path, nargs="?")
    parser.add_argument("--scenes", type=Path)
    parser.add_argument("--embedder", choices=["fake"], default="fake")
    args = parser.parse_args()
    if args.scenes and not args.exam:
        parser.error("--scenes requires a custom exam")
    exam = args.exam or fixture("eval/synthetic.jsonl")
    if args.exam is None:
        digest = fixture("eval/synthetic.sha256").read_text().strip()
        if hashlib.sha256(exam.read_bytes()).hexdigest() != digest:
            raise ValueError("Synthetic exam checksum mismatch")
    scenes = jsonl(args.scenes or fixture("examples/scenes.jsonl"))
    results = list(grade(jsonl(exam), scenes, {} if args.scenes else EXAMPLE_NAMES))
    print(json.dumps(results, indent=2))
    return 0 if results and all(row["passed"] for row in results) else 1


def write_sidecar(path, items):
    if path is not None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(turn=1, delivered_ids=[item["id"] for item in items],
                                         cooled_count=0)) + "\n")


def demo_main():
    parser = argparse.ArgumentParser(description="Recall from the built-in synthetic scenes.")
    parser.add_argument("--query", help="Query the built-in scenes with your own text.")
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--require-vector", action="store_true",
                        help="Require the offline dense retrieval lane.")
    args = parser.parse_args()
    with OfflineRecall(jsonl(fixture("examples/scenes.jsonl"))) as runner:
        query = args.query if args.query is not None else "Where was the observatory telescope calibrated?"
        block, items = runner.recall(query, EXAMPLE_TIME)
    if args.require_vector and not runner.vector_used:
        parser.exit(1, "Synthetic vector lane unavailable\n")
    if args.query is None and (
            {item["id"] for item in items} != {EXAMPLE_NAMES["observatory"]} or "west dome" not in block):
        parser.exit(1, "Synthetic scene did not reach delivery\n")
    write_sidecar(args.sidecar, items)
    print(block)
