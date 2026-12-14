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
def test_attachment_privacy_requires_boolean_authorization(authorization):
    card = dict(card="sample.md", summary="Pump inspection", next="Observe.",
                updated_at="2030-05-01", domain="intimacy")
    _, delivered = Relay().deliver([dict(id="sample", text="Observe.")], cards={"sample": card},
                                   today=date(2030, 5, 1), intimate_memory_authorized=authorization)
    assert delivered[0]["attached_card"] == (card if authorization is True else None)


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
