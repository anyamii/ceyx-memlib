import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ceyx import CeyxStore
from ceyx.pipeline import recall_scenes
from integrations.relay import Relay


NOW = datetime.fromisoformat("2030-05-05T12:00:00+00:00")
OWNER = "sample-owner"
QUERY = "Where was the observatory telescope calibrated?"


def seed(path):
    scenes = CeyxStore(path)
    scenes.initialize()
    first = scenes.write(owner_id=OWNER, day="2030-05-01",
                         title="Observatory telescope calibration",
                         body_md="The observatory telescope was calibrated in the west dome.",
                         cues=["telescope", "observatory"], operation_id="sample-scene")
    scenes.write(owner_id=OWNER, day="2030-05-02",
                 title="Community garden compost",
                 body_md="Volunteers turned compost beside the greenhouse.",
                 cues=["greenhouse"], operation_id="sample-distractor")
    return scenes, first["id"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--require-vector", action="store_true",
                        help="Exit unsuccessfully if the vector lane did not run.")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        scenes, expected = seed(Path(directory) / "scenes.sqlite3")
        result = recall_scenes(scenes, OWNER, QUERY, NOW)
        block, delivered = Relay().deliver(result.items, sidecar=args.sidecar)
        vector_used = result.pack.debug.get("semantic", {}).get("vector_used", False)
        if args.require_vector and not vector_used:
            raise SystemExit("Synthetic vector lane unavailable")
        delivered_ids = [item["id"] for item in delivered]
        if expected not in delivered_ids or (not vector_used and delivered_ids != [expected]):
            raise SystemExit("Synthetic scene did not reach delivery")
        print(block)


if __name__ == "__main__":
    main()
