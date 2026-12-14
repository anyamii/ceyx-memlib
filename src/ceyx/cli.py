"""Local file-based entry points for scene ingestion and recall."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from .pipeline import recall_scenes
from .scene_store import CeyxStore
from .settings import TIMEZONE
from ceyx.integrations.relay import Relay


def parse_timestamp(value):
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("source", type=Path)
    recall = commands.add_parser("recall")
    recall.add_argument("query")
    recall.add_argument("--sidecar", type=Path)
    recall.add_argument("--at", type=parse_timestamp)
    options = parser.parse_args()
    scenes = CeyxStore(options.database)
    if options.command == "ingest":
        options.database.parent.mkdir(parents=True, exist_ok=True)
        scenes.initialize()
        with options.source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                result = scenes.write(
                    owner_id=options.owner, day=row["day"], body_md=row["body"],
                    title=row.get("title"), cues=row.get("cues", []),
                    domain=row.get("domain", "general"), operation_id=row["id"],
                )
                print(json.dumps({"id": result["id"], "revision": result["current_revision"]}))
    else:
        if not options.database.is_file():
            parser.error("initialize the database with ingest first")
        now = options.at or datetime.now(TIMEZONE)
        if now.tzinfo is None:
            parser.error("--at must include a time zone")
        result = recall_scenes(scenes, options.owner, options.query, now)
        text, _ = Relay().deliver(result.items, sidecar=options.sidecar)
        print(text)


if __name__ == "__main__":
    main()
