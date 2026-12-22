import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from .adapters import FixtureAdapter
from .store import Store
from .recall import Recall
from . import nightly

DEFAULT_EXAMPLES = Path(__file__).resolve().parent.parent / 'examples'

def build_demo(store, examples):
    adapter = FixtureAdapter(examples/'messages.jsonl')
    groups = defaultdict(list)
    for r in adapter.iter_since(None):
        groups[r.time[:10]].append(r)
    for date,records in groups.items():
        if not store.run_batch(date,adapter.ns,records,records[0].id,records[-1].id):
            raise RuntimeError(f'demo batch failed: {date}')
    for line in (examples/'impressions.jsonl').read_text().splitlines():
        store.put_impression(**json.loads(line))
    return adapter

def parse_timestamp(value):
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value)


def main():
    p = argparse.ArgumentParser(description='Ceyx memory CLI')
    p.add_argument('--database', type=Path)
    p.add_argument('--owner')
    sub = p.add_subparsers(dest='command',required=True)
    if DEFAULT_EXAMPLES.is_dir():
        p.add_argument('--db', default='runtime/demo.db')
        p.add_argument('--examples', type=Path, default=DEFAULT_EXAMPLES)
        sub.add_parser('demo')
        sub.add_parser('query').add_argument('text')
    sub.add_parser('ingest').add_argument('source', type=Path)
    recall_parser = sub.add_parser('recall')
    recall_parser.add_argument('query')
    recall_parser.add_argument('--sidecar', type=Path)
    recall_parser.add_argument('--at', type=parse_timestamp)
    recall_parser.add_argument('--latest-linked-sections', action='store_true', help='Recall sections and current linked revisions up to the business date (not a historical snapshot)')
    nightly_parser = nightly.add_parser(sub)
    args = p.parse_args()
    if args.command == 'nightly':
        return nightly.dispatch(args, nightly_parser)
    if args.command in {'ingest', 'recall'}:
        if args.database is None or not args.owner:
            p.error('--database and --owner are required for ingest and recall')
        return revision_command(args, p)
    Path(args.db).parent.mkdir(parents=True,exist_ok=True)
    store = Store(args.db)
    try:
        adapter = build_demo(store,args.examples) if args.command=='demo' else FixtureAdapter(args.examples/'messages.jsonl')
        queries = json.loads((args.examples/'queries.json').read_text()) if args.command=='demo' else [{'query':args.text}]
        for q in queries:
            print(json.dumps({'query':q['query'],'pack':Recall(store,{'fixture':adapter}).query(q['query'])},ensure_ascii=False,indent=2))
    finally:
        store.close()

def revision_command(args, parser):
    from .settings import TIMEZONE
    from .synthetic_cli import OfflineRecall, jsonl, write_sidecar
    from .write.mcp_tools import ExistingCeyxStore, Uninitialized
    from .write.store import CeyxStore

    if args.command == 'ingest':
        store = CeyxStore(args.database)
        args.database.parent.mkdir(parents=True, exist_ok=True)
        store.initialize()
        for row in jsonl(args.source):
            result = store.write(owner_id=args.owner, day=row['day'], body_md=row['body'],
                                 title=row.get('title'), cues=row.get('cues', []),
                                 domain=row.get('domain', 'general'), operation_id=row['id'])
            print(json.dumps(dict(id=result['id'], revision=result['current_revision'])))
        return
    store = ExistingCeyxStore(args.database)
    try:
        store.check_initialized()
    except Uninitialized:
        parser.error('initialize the database with ingest or ceyx-mcp first')
    now = args.at or datetime.now(TIMEZONE)
    if now.tzinfo is None:
        parser.error('--at must include a time zone')
    now = now.astimezone(TIMEZONE) if args.latest_linked_sections else now
    rows = store.list_by_date(owner_id=args.owner, start='0001-01-01',
                              end=now.astimezone(TIMEZONE).date().isoformat())
    scenes = []
    for row in rows:
        try:
            item = store.read(row['id'], owner_id=args.owner)
            scene = item['revision']
        except KeyError:
            continue
        if scene['status'] == 'active' and all(
                section['domain'] == 'general' for section in item['sections']):
            if args.latest_linked_sections:
                for section in item['sections']:
                    scenes.append(dict(id=section['section_id'], section_id=section['section_id'],
                                       parent_id=row['id'], section_number=section['ordinal'] + 1,
                                       day=scene['day'], title=section['heading'], parent_title=scene['title'],
                                       body=section['body_md'], summary=section['summary'],
                                       cues=scene['cues'], domain=section['domain'],
                                       revision=scene['revision']))
                continue
            scenes.append(dict(id=row['id'], day=scene['day'], title=scene['title'],
                               body=scene['body_md'], cues=scene['cues'], domain=scene['domain'],
                               revision=scene['revision']))
    if scenes:
        with OfflineRecall(scenes) as runner:
            options = (dict(db_path=args.database, owner_id=args.owner, as_of=now.date())
                       if args.latest_linked_sections else {})
            block, items = runner.recall(args.query, now, **options)
    else:
        block, items = '', []
    write_sidecar(args.sidecar, items)
    print(block)


if __name__ == '__main__':
    raise SystemExit(main())
