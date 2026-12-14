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
