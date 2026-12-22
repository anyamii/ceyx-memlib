from datetime import date
from importlib.util import find_spec

import pytest

if find_spec("memlib") is not None:
    from memlib.delivery_policy import DeliveryPolicy, use_delivery_policy
    from memlib.inject import Config, inject
    from memlib.integrations.relay import Relay
else:
    from ceyx.delivery_policy import DeliveryPolicy, use_delivery_policy
    from ceyx.inject import Config, inject
    from ceyx.integrations.relay import Relay


def test_unconfigured_delivery_fails_closed():
    class Backend:
        def retrieve(self, *args, **kwargs):
            return [dict(id="sample", date="2030-05-01", summary="Pump inspection",
                         quote="Pump inspection", score=1, lane="diary")], {}

    with use_delivery_policy(DeliveryPolicy()):
        pack = inject("pump inspection", "2030-05-02T12:00:00+00:00",
                      config=Config(threshold=0, backend=Backend()))
    assert pack.items == []
    assert pack.text == ""


@pytest.mark.parametrize("authorization", [None, False, "true", 1, True])
def test_unconfigured_attachment_delivery_fails_closed(authorization):
    card = dict(card="sample.md", summary="Pump inspection", next="Observe.",
                updated_at="2030-05-01", domain="intimacy")
    with use_delivery_policy(DeliveryPolicy()):
        _, delivered = Relay().deliver([dict(id="sample", text="Observe.")], cards={"sample": card},
                                       today=date(2030, 5, 1), intimate_memory_authorized=authorization)
    assert delivered[0]["attached_card"] is None


def test_relay_cooldown_counts_turns_and_allows_body_revision():
    relay = Relay(cooldown=2)
    item = dict(id="sample", text="Pressure is 10.", body_sha256="first")
    assert relay.deliver([item])[1]
    assert not relay.deliver([dict(item, text="10.")], user_turn=False)[1]
    assert not relay.deliver([item])[1]
    revised = dict(item, text="Pressure is 11.", body_sha256="second")
    assert relay.deliver([revised])[1]
    assert not relay.deliver([revised])[1]
    assert not relay.deliver([revised])[1]
    assert relay.deliver([revised])[1]


def test_evidence_revision_and_exact_span():
    from importlib import import_module

    evidence = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'evidence'))
    message = dict(text='blue blue', revision=1)
    binding = dict(message_revision=1, start=5, end=9)
    assert evidence.verifies_quote(message, binding, 'blue')
    assert not evidence.verifies_quote(message, dict(binding, message_revision=True), 'blue')
    assert not evidence.verifies_quote(message, dict(binding, start=4), 'blue')
    assert not evidence.verifies_quote(message, {'message_revision': 1}, 'blue')
    assert not evidence.verifies_quote(message, binding, 12)
    assert not evidence.revisions_agree({}, {})


def test_default_policy_drops_wire_items():
    from importlib import import_module
    from types import SimpleNamespace

    delivery = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'delivery_pack'))
    injection = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'inject'))
    backend = SimpleNamespace(engine=SimpleNamespace(by={'sample': dict(id='sample', text='Blue')}))
    pack = injection.Pack('Blue', [dict(id='sample', score=1, reason=[])], {})
    with use_delivery_policy(DeliveryPolicy()):
        assert delivery.p62_shadow_pack(pack, backend, include_text=True)['items'] == []


def test_story_rows_do_not_fill_bm25_and_dense_slots(monkeypatch):
    from importlib import import_module

    offline = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'synthetic_cli'))
    monkeypatch.setenv('CEYX_EMBEDDER', 'fake')
    scene = dict(day='2030-05-01', body='Telescope observatory calibration log', cues=[])
    stories = [dict(scene, id=f'fiction-{i}') for i in range(50)]
    with offline.OfflineRecall(stories + [dict(scene, id='actual')]) as runner:
        for row in runner.backend.engine.c:
            row['reality_mode'] = 'real' if row['id'] == 'actual' else 'story'
        runner.recall(scene['body'], offline.EXAMPLE_TIME)
        assert runner.first == ['actual']


def test_restricted_wire_item_without_summary_keeps_body_hidden():
    from importlib import import_module
    from types import SimpleNamespace

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    delivery = import_module(f'{package}.delivery_pack')
    injection = import_module(f'{package}.inject')
    scene = import_module(f'{package}.scene_delivery')
    source = dict(id='sample', text='Blue', date='2030-05-01')
    backend = SimpleNamespace(engine=SimpleNamespace(by={'sample': source}))
    pack = injection.Pack('', [dict(id='sample', score=1, reason=['intimacy_body_stripped'])], {})
    with use_delivery_policy(scene.SceneDeliveryPolicy()):
        item, = delivery.p62_shadow_pack(pack, backend)['items']
    assert item['summary'] == item['text'] == ''


def test_restricted_candidate_without_summary_is_dropped():
    from importlib import import_module

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    scene = import_module(f'{package}.scene_delivery')
    offline = import_module(f'{package}.synthetic_cli')

    class RestrictedCandidatePolicy(scene.SceneDeliveryPolicy):
        def filter_pool(self, *args, **kwargs):
            rows, debug = super().filter_pool(*args, **kwargs)
            return [dict(row, intimacy_summary_only=True) for row in rows], debug

    fixture = dict(id='sample', day='2030-05-01', body='Pump beneath the atrium')
    with offline.OfflineRecall([fixture]) as runner:
        runner.policy = RestrictedCandidatePolicy()
        assert runner.recall(fixture['body'], offline.EXAMPLE_TIME) == ('', [])
        assert runner.first == ['sample']


def test_render_trims_long_heading_without_repeating_truncated_body():
    from importlib import import_module

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    render = import_module(f'{package}.recall_render').render_recall
    summary = 'Park inspection. ' * 60 + ' · Follow-up'
    item = dict(id='park', date='2030-05-01', summary=summary, text=summary[:600])
    block, delivered = render([item])
    assert len(block) == 900
    assert [row['id'] for row in delivered] == ['park']
    assert len(block.splitlines()) == 3
    assert block.splitlines()[1].startswith('- 2030-05-01 · Park inspection.')
    block, delivered = render([dict(item, date='')])
    assert len(block) == 900
    assert [row['id'] for row in delivered] == ['park']


@pytest.mark.parametrize('length,summary,domain,allowed', [
    (1, '', 'general', True),
    (199, '', 'general', True),
    (200, '', 'general', False),
    (201, '', 'general', False),
    (0, '', 'general', False),
    (199, '', 'intimacy', False),
    (199, 'Calibration completed.', 'general', True),
])
def test_ceyx_section_delivery(length, summary, domain, allowed):
    heading = '## Calibration\n'
    body = ('蓝' * length)
    text = heading + body
    source = dict(id='section', parent_id='impression', section_id='section',
                  section_number=1, section_title='Calibration', diary_source='ceyx',
                  domain=domain, source='diary', kind='scene', date='2030-05-01',
                  section_complete=True, start=0, end=len(text), text=text)
    pack, wire, rendered, delivered = _section_delivery([source], summary, text)
    assert bool(delivered) == allowed
    if not allowed:
        assert not pack.items and not wire and not rendered
    elif summary:
        assert wire[0]['summary'] == summary
        assert not wire[0].get('short_section_body')
        assert summary in rendered and body in rendered
    else:
        assert pack.items[0]['short_section_body']
        assert wire[0]['summary'] == body
        assert wire[0]['short_section_body']
        assert rendered.count(body) == 1
        assert heading.strip() not in rendered
        assert pack.text.count(body) == 1


def _section_delivery(corpus, summary, query, *, policy=None, summary_only=True, date_floor=False):
    from importlib import import_module

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    synthetic = import_module(f'{package}.synthetic_backend')
    scene = import_module(f'{package}.scene_delivery')
    delivery = import_module(f'{package}.delivery_pack')
    render = import_module(f'{package}.recall_render')
    models = synthetic.retrieval_models('fake')
    vectors = models.dense.encode([row['text'] for row in corpus])
    summaries = {row['id']: {'summary': summary} for row in corpus}
    data = synthetic.snapshot_data(corpus, vectors, summaries, {}, 0,
                                   dimensions=models.dense.dimensions)
    backend = synthetic.FirstLayerBackend(None, 'A', data=data, models=models)
    backend.date_recall_floor = date_floor
    config = Config(backend=backend, threshold=0, summary_only=summary_only)
    try:
        with use_delivery_policy(policy if policy is not None else scene.SceneDeliveryPolicy()):
            pack = inject(query, '2030-05-05T12:00:00+00:00', config=config)
            wire = delivery.p62_shadow_pack(pack, backend)['items']
        rendered, delivered = render.render_recall(wire)
        return pack, wire, rendered, delivered
    finally:
        for database, _ in backend.engine._fts_cache.values():
            database.close()


@pytest.mark.parametrize('split', [50, 450])
def test_ceyx_long_section_fragments_cannot_supply_summary(split):
    common = dict(parent_id='impression', section_id='section', section_number=1,
                  section_title=None, diary_source='ceyx', domain='general',
                  source='diary', kind='scene', date='2030-05-01')
    first = dict(common, id='first', start=0, end=split, text='蓝' * split)
    tail = dict(common, id='tail', start=split, end=500, text='绿' * (500 - split))
    pack, wire, rendered, delivered = _section_delivery([first, tail], '', first['text'] if split == 50 else tail['text'])
    assert not pack.items and not wire and not rendered and not delivered


@pytest.mark.parametrize('mode', ['default', 'restricted', 'denied', 'exact_quote'])
def test_ceyx_short_body_delivery_policy_priority(mode):
    from importlib import import_module

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    scene = import_module(f'{package}.scene_delivery')
    body = 'Telescope calibration log'
    source = dict(id='section', parent_id='impression', section_id='section',
                  section_number=1, section_title=None, diary_source='ceyx',
                  domain='general', source='diary', kind='scene', date='2030-05-01',
                  section_complete=True, start=0, end=len(body), text=body, access_denied=mode == 'denied')

    class RestrictedPolicy(scene.SceneDeliveryPolicy):
        def filter_pool(self, *args, **kwargs):
            rows, debug = super().filter_pool(*args, **kwargs)
            return [dict(row, intimacy_summary_only=True) for row in rows], debug

        def summary_only_text(self, row):
            return row.get('summary') or None

    policy = {'default': DeliveryPolicy(), 'restricted': RestrictedPolicy()}.get(mode)
    pack, wire, rendered, delivered = _section_delivery(
        [source], '', body, policy=policy, summary_only=mode != 'exact_quote')
    if mode == 'exact_quote':
        assert pack.text.count(body) == rendered.count(body) == 1
        assert wire[0]['short_section_body']
    else:
        assert not pack.items and not wire and not rendered and not delivered


def test_ceyx_missing_summary_cannot_bypass_gate_with_date_excerpt():
    body = 'Telescope calibration log ' * 10
    source = dict(id='section', parent_id='impression', section_id='section',
                  section_number=1, section_title=None, diary_source='ceyx',
                  domain='general', source='diary', kind='scene', date='2030-05-01',
                  section_complete=True, start=0, end=len(body), text=body)
    pack, wire, rendered, delivered = _section_delivery(
        [source], '', '2030-05-01 Telescope calibration log', date_floor=True)
    assert not pack.items and not wire and not rendered and not delivered


@pytest.fixture
def linked_sections(tmp_path):
    import os
    import sqlite3
    from importlib import import_module
    from pathlib import Path

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    attached = import_module(f'{package}.integrations.attached_cards')
    scene = import_module(f'{package}.scene_delivery')
    schema = Path(os.environ.get('CEYX_TEST_SCHEMA') or
                  Path(__file__).resolve().parents[1] / 'src/ceyx/write/schema.sql')
    path = tmp_path / 'sections.db'
    with sqlite3.connect(path) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript(schema.read_text())

        def add(sid, *, day='2030-05-02', card='sample', owner='owner-a',
                ordinal=0, created='2030-05-02T00:00:00', body='Calibration',
                summary='Summary', domain=None, scene_domain='general',
                status='active', active=1, revision=1, current=1, deleted=None,
                impression=None, parent_title='Scene'):
            impression = impression or sid
            db.execute('INSERT OR IGNORE INTO impressions VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       (impression, owner, day, parent_title, scene_domain, status, None,
                        current, created, created, deleted))
            db.execute('INSERT OR IGNORE INTO impression_revisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                       (impression, revision, day, parent_title, scene_domain, body,
                        'hash', None, status, '{}', None, created))
            db.execute('INSERT INTO sections VALUES (?,?,?,?,?,?,?,?)',
                       (impression, revision, ordinal, sid, 'Calibration', summary, body, domain))
            db.execute('INSERT INTO card_links VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                       (f'{sid}-{revision}-{card}', impression, revision, sid, card,
                        'related', 'manual', 'test', '', active, created, created))
            db.commit()

        def query(items=None, debug=None, **kwargs):
            options = dict(aliases_path=None, threads_dir=None, db_path=path,
                           owner_id='owner-a', as_of='2030-05-10')
            options.update(kwargs)
            with use_delivery_policy(scene.SceneDeliveryPolicy()):
                return attached.attached_cards(
                    items if items is not None else [dict(id='hit', section_id='hit')],
                    debug or {}, **options)

        query.db_path = path
        add('hit', day='2030-05-01')
        yield add, query


@pytest.mark.parametrize('length,summary,expected', [
    (1, 'Summary', 'x'), (199, 'Summary', 'x' * 199),
    (200, 'Summary', 'Summary'), (201, 'Summary', 'Summary'),
    (0, 'Summary', 'Summary'), (0, None, None), (200, None, None),
])
def test_latest_linked_section_body_boundary(linked_sections, length, summary, expected):
    add, query = linked_sections
    add('latest', body='x' * length, summary=summary)
    result, = query()
    if expected is None:
        assert result is None
    else:
        assert result == dict(card='sample', section_id='latest', updated_at='2030-05-02',
                              title='Calibration', summary=expected, domain='general')


@pytest.mark.parametrize('kwargs', [
    dict(owner='owner-b'), dict(active=0), dict(status='archived'),
    dict(status='deleted'), dict(status='superseded'), dict(deleted='2030-05-04'),
    dict(day='2030-05-11'),
])
def test_latest_linked_section_excludes_invalid_rows(linked_sections, kwargs):
    add, query = linked_sections
    add('valid')
    add('invalid', **(dict(day='2030-05-03') | kwargs))
    assert query()[0]['section_id'] == 'valid'


@pytest.mark.parametrize('kwargs', [
    dict(domain='intimacy'), dict(scene_domain='intimacy'),
    dict(summary='亲密内容'), dict(body=' ', summary=None),
])
def test_latest_linked_section_no_fallback(linked_sections, kwargs):
    add, query = linked_sections
    add('older')
    add('latest', day='2030-05-03', **kwargs)
    assert query(intimate_memory_authorized=True) == [None]


def test_latest_linked_section_revision_and_sorting(linked_sections):
    add, query = linked_sections
    add('current', impression='revised', revision=2, current=2)
    add('old-revision', impression='revised', revision=1, current=2, ordinal=9)
    add('earlier-ordinal', ordinal=1, created='2030-05-02T23:00:00')
    add('later-created', ordinal=2, created='2030-05-02T12:00:00')
    add('earlier-created', ordinal=2, created='2030-05-02T11:00:00')
    add('a-tie', ordinal=2, created='2030-05-02T12:00:00')
    assert query()[0]['section_id'] == 'a-tie'
    assert query(as_of='2030-05-01') == [None]
    assert query([dict(id='hit', section_id='hit', recall_day='2030-05-01')]) == [None]


def test_latest_linked_section_owner_and_source_validation(linked_sections):
    add, query = linked_sections
    add('latest')
    add('foreign-hit', owner='owner-b', day='2030-05-01')
    add('inactive-hit', active=0, day='2030-05-01')
    add('current-hit', impression='new-revision', revision=2, current=2, active=0)
    add('old-hit', impression='new-revision', revision=1, current=2)
    for sid in ('foreign-hit', 'inactive-hit', 'old-hit', 'missing'):
        assert query([dict(id=sid, section_id=sid)]) == [None]
    assert query(owner_id='owner-b') == [None]


def test_latest_linked_section_limit_and_dedup(linked_sections):
    add, query = linked_sections
    add('latest')
    for number in (2, 3):
        add(f'hit-{number}', card=f'card-{number}', day='2030-05-01')
        add(f'latest-{number}', card=f'card-{number}')
    items = [dict(id='first', section_id='hit'), dict(id='second', section_id='hit'),
             dict(id='hit-2'), dict(id='hit-3', section_id='hit-3')]
    result = query(items, dict(cards=[dict(id='hit-2', section_id='hit-2')]))
    assert [row['section_id'] if row else None for row in result] == ['latest', None, 'latest-2', None]


def test_latest_linked_section_missing_scope_and_legacy_alias(linked_sections, tmp_path):
    import json

    add, query = linked_sections
    add('latest')
    missing = tmp_path / 'missing.db'
    aliases = tmp_path / 'aliases.json'
    aliases.write_text(json.dumps([dict(card='sample.md', surface=['calibration'])]))
    (tmp_path / 'sample.md').write_text(
        '---\nsummary: "Summary"\nnext: "Observe"\nupdated_at: "2030-05-09"\n---\n')
    for options in (dict(db_path=None), dict(db_path=missing), dict(owner_id=None),
                    dict(as_of=None), dict(as_of='invalid')):
        assert query(**options) == [None]
    assert not missing.exists()
    items = [dict(id='hit', section_id='hit', text='calibration'),
             dict(id='legacy', text='calibration', date='2030-05-01')]
    first, second = query(items, db_path=None, aliases_path=aliases, threads_dir=tmp_path)
    assert first['card'] == 'sample.md'
    assert second['card'] == 'sample.md'


def test_latest_linked_section_unconfigured_policy(linked_sections, tmp_path):
    from importlib import import_module

    add, query = linked_sections
    add('latest')
    assert query()[0]['section_id'] == 'latest'
    attached = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'integrations.attached_cards'))
    with use_delivery_policy(DeliveryPolicy()):
        assert attached.attached_cards(
            [dict(id='hit', section_id='hit')], {}, aliases_path=None, threads_dir=None,
            db_path=tmp_path / 'sections.db', owner_id='owner-a', as_of='2030-05-10') == [None]


def test_latest_linked_section_current_revision_and_same_scene(linked_sections):
    add, query = linked_sections
    add('current', impression='revised', revision=2, current=2)
    add('obsolete', impression='revised', revision=1, current=2, ordinal=8)
    assert query()[0]['section_id'] == 'current'
    add('first', impression='same-day', day='2030-05-03', ordinal=0, scene_domain='intimacy')
    add('second', impression='same-day', day='2030-05-03', ordinal=1,
        domain='general', scene_domain='intimacy')
    # The second row's explicit general domain overrides the scene domain.
    assert query()[0]['section_id'] == 'second'
    assert query([dict(id='second', section_id='second')]) == [None]


def test_latest_linked_section_only_linked_cards(linked_sections):
    add, query = linked_sections
    add('unrelated', day='2030-05-04', card='other')
    assert query() == [None]
    add('latest')
    assert query()[0]['section_id'] == 'latest'


@pytest.mark.parametrize('mode', ['older', 'latest', 'private', 'future', 'disabled'])
def test_linked_section_query_to_relay(linked_sections, mode):
    from datetime import datetime
    from importlib import import_module

    add, query = linked_sections
    package = DeliveryPolicy.__module__.rpartition('.')[0]
    offline = import_module(f'{package}.synthetic_cli')
    add('next', body='Updated pump specification')
    if mode == 'private':
        add('private', day='2030-05-03', domain='intimacy', body='Private update')
    if mode == 'future':
        add('future', day='2030-05-11', body='Future update')
    ident = 'next' if mode == 'latest' else 'hit'
    body = 'Telescope calibration log'
    scenes = [dict(id=ident, section_id=ident, day='2030-05-01', body=body)]
    now = datetime.fromisoformat('2030-05-10T12:00:00+00:00')
    # Use the same real schema fixture database that the query helper opens.
    path = query.db_path
    with offline.OfflineRecall(scenes) as runner:
        baseline, _ = runner.recall(body, now)
        kwargs = {} if mode == 'disabled' else dict(db_path=path, owner_id='owner-a', as_of=now.date())
        block, delivered = runner.recall(body, now, **kwargs)
    assert block.count(body) == 1
    assert 'Private update' not in block and 'Future update' not in block
    if mode in ('older', 'future'):
        assert '2030-05-02 · Calibration · Updated pump specification' in block
        assert delivered[0]['attached_card']['section_id'] == 'next'
    else:
        assert block.encode() == baseline.encode()
        assert delivered[0]['attached_card'] is None


def test_linked_relay_budget_and_validation():
    from importlib import import_module

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    scene = import_module(f'{package}.scene_delivery')
    from datetime import date
    today = date(2030, 5, 10)
    card = dict(card='sample', section_id='latest', updated_at='2030-05-02',
                title='Calibration', summary='z' * 300, domain='general')
    items = [dict(id=str(i), section_id=str(i), date='2030-05-01', text=str(i) * 280)
             for i in range(2)]
    with use_delivery_policy(scene.SceneDeliveryPolicy()):
        baseline, _ = Relay().deliver(items, today=today)
        block, delivered = Relay().deliver(items, cards=[card, card], today=today)
        assert block == baseline
        assert all(row['attached_card'] is None for row in delivered)
        short = [dict(item, text='Pump check') for item in items]
        block, delivered = Relay().deliver(short, cards=[card, card], today=today)
        assert block.count('↳ 最新') == 1
        private = dict(card, domain='intimacy')
        block, delivered = Relay().deliver(short, cards=[private, private], today=today,
                                          intimate_memory_authorized=True)
        assert '↳ 最新' not in block
        assert all(row['attached_card'] is None for row in delivered)


def test_linked_relay_two_unique_updates_and_legacy_alias():
    from importlib import import_module

    scene = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'scene_delivery'))
    today = date(2030, 5, 10)
    items = [dict(id=str(i), text='Pump check') for i in range(4)]
    card = dict(card='sample', section_id='latest', updated_at='2030-05-02',
                title='Calibration', summary='Updated specification', domain='general')
    with use_delivery_policy(scene.SceneDeliveryPolicy()):
        block, delivered = Relay().deliver(
            items, cards=[card, card, dict(card, section_id='second'),
                          dict(card, section_id='third')], today=today)
        assert block.count('↳ 最新') == 2
        assert [row['attached_card']['section_id'] if row['attached_card'] else None
                for row in delivered] == ['latest', None, 'second', None]
        legacy = dict(card='sample.md', summary='Summary', next='Observe', updated_at='2030-05-02')
        block, delivered = Relay().deliver(items[:1], cards=[legacy], today=today)
        assert block == '[Ceyx Recall]\n  Pump check\n  ↳ 现在：sample.md · Summary · 下一步：Observe\n[/Ceyx Recall]'
        assert delivered[0]['attached_card'] == legacy


def test_public_cli_latest_linked_sections(linked_sections, monkeypatch, capsys):
    from importlib import import_module

    package = DeliveryPolicy.__module__.rpartition('.')[0]
    if find_spec(f'{package}.write') is None:
        pytest.skip('write package comes from the VPS export source')
    add, query = linked_sections
    add('next', body='Updated pump specification')
    cli = import_module(f'{package}.cli')
    args = ['ceyx', '--database', str(query.db_path), '--owner', 'owner-a',
            'recall', 'Calibration', '--at', '2030-05-10T12:00:00+00:00']
    monkeypatch.setattr('sys.argv', args)
    cli.main()
    assert '↳ 最新' not in capsys.readouterr().out
    monkeypatch.setattr('sys.argv', args + ['--latest-linked-sections'])
    cli.main()
    assert '↳ 最新：2030-05-02 · Calibration · Updated pump specification' in capsys.readouterr().out


@pytest.mark.parametrize('linked', [False, True])
def test_parent_title_privacy(linked_sections, monkeypatch, capsys, linked):
    import re
    from importlib import import_module
    package = DeliveryPolicy.__module__.rpartition('.')[0]
    if find_spec(f'{package}.write') is None:
        pytest.skip('write package comes from VPS')
    privacy = import_module(f'{package}.delivery_privacy')
    cli = import_module(f'{package}.cli')
    add, query = linked_sections
    add('private', parent_title='PARENTSECRET', body='Synthetic hidden calibration')
    monkeypatch.setattr(privacy, 'SENSITIVE', re.compile('PARENTSECRET'))
    args = ['ceyx', '--database', str(query.db_path), '--owner', 'owner-a',
            'recall', 'Calibration', '--at', '2030-05-10T12:00:00+00:00']
    monkeypatch.setattr('sys.argv', args + (['--latest-linked-sections'] if linked else []))
    cli.main()
    output = capsys.readouterr().out
    assert 'Synthetic hidden calibration' not in output
    assert 'PARENTSECRET' not in output
    monkeypatch.setattr(privacy, 'SENSITIVE', re.compile('(?!)'))
    cli.main()
    allowed = capsys.readouterr().out
    assert 'Synthetic hidden calibration' in allowed
    assert 'PARENTSECRET' not in allowed


def test_parent_title_attachment_relay(linked_sections, monkeypatch):
    import re
    from importlib import import_module
    package = DeliveryPolicy.__module__.rpartition('.')[0]
    privacy = import_module(f'{package}.delivery_privacy')
    scene = import_module(f'{package}.scene_delivery')
    add, query = linked_sections
    add('private', parent_title='PARENTSECRET', body='Hidden update')
    card = query()[0]
    assert 'PARENTSECRET' not in repr(card)
    monkeypatch.setattr(privacy, 'SENSITIVE', re.compile('PARENTSECRET'))
    with use_delivery_policy(scene.SceneDeliveryPolicy()):
        block, delivered = Relay().deliver([dict(id='hit', section_id='hit', text='Calibration')],
                                           cards=[card], today=date(2030, 5, 10))
    assert 'Hidden update' not in block
    assert delivered[0]['attached_card'] is None
    assert query() == [None]


def test_linked_main_and_attachment_dedup(linked_sections):
    from importlib import import_module
    scene = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'scene_delivery'))
    add, query = linked_sections
    add('latest', body='Unique update')
    items = [dict(id='hit', section_id='hit', text='Calibration'),
             dict(id='latest', section_id='latest', text='Unique update')]
    with use_delivery_policy(scene.SceneDeliveryPolicy()):
        block, delivered = Relay().deliver(items, cards=query(items), today=date(2030, 5, 10))
    assert block.count('Unique update') == 1
    assert [row['id'] for row in delivered] == ['hit', 'latest']
    assert all(row['attached_card'] is None for row in delivered)
    with use_delivery_policy(scene.SceneDeliveryPolicy()):
        block, delivered = Relay().deliver(items[:1], cards=query(items[:1]), today=date(2030, 5, 10))
    assert block.count('Unique update') == 1
    assert delivered[0]['attached_card']['section_id'] == 'latest'


def test_truncated_snapshot_short_head():
    source = dict(id='head', parent_id='impression', section_id='section',
                  section_number=1, section_title=None, diary_source='ceyx',
                  domain='general', source='diary', kind='scene', date='2030-05-01',
                  start=0, end=50, text='蓝' * 50)
    pack, wire, rendered, delivered = _section_delivery([source], '', source['text'])
    assert not pack.items and not wire and not rendered and not delivered


def test_linked_main_removed_by_budget_restored_as_attachment(linked_sections):
    from importlib import import_module
    scene = import_module(DeliveryPolicy.__module__.replace('delivery_policy', 'scene_delivery'))
    add, query = linked_sections
    add('latest', body='Unique update')
    # Trimming the second hit and then the first hit's whitespace frees space.
    items = [dict(id='hit', section_id='hit', summary='A' * 700,
                  text='Calibration' + ' ' * 280 + 'end'),
             dict(id='latest', section_id='latest', text='Unique update')]
    cards = query(items)
    assert cards[0]['section_id'] == 'latest'
    with use_delivery_policy(scene.SceneDeliveryPolicy()):
        baseline, baseline_delivered = Relay().deliver(items, today=date(2030, 5, 10))
        block, delivered = Relay().deliver(items, cards=cards, today=date(2030, 5, 10))
    assert [row['id'] for row in baseline_delivered] == ['hit']
    assert 'Unique update' not in baseline
    assert len(block) <= 900
    assert block.count('Unique update') == 1
    assert block.count('↳ 最新') == 1
    assert [row['id'] for row in delivered] == ['hit']
    assert delivered[0]['attached_card'] == cards[0]
