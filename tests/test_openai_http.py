from contextlib import nullcontext
import http.client
import json
import logging
from types import SimpleNamespace
from urllib.parse import urlunsplit
from uuid import uuid4

import pytest

from importlib.util import find_spec

if find_spec("memlib") is not None:
    from memlib.openai_http import OpenAIHTTPTextModel
    from memlib.text_model import TextError, prompt_digest
else:
    from ceyx.openai_http import OpenAIHTTPTextModel
    from ceyx.text_model import TextError, prompt_digest


@pytest.fixture
def protocol(monkeypatch):
    host = uuid4().hex + ".invalid"
    credential = uuid4().hex
    reply = SimpleNamespace(status=200, body=b"", failure=None)
    calls = []

    class Connection:
        def __init__(self, hostname, port, *, timeout):
            assert (hostname, port) == (host, None)
            self.timeout = timeout

        def connect(self):
            self.sock = None

        def request(self, method, path, *, body, headers):
            calls.append((method, path, json.loads(body), headers, self.timeout))
            assert headers["Authorization"] == f"Bearer {credential}"
            if reply.failure is not None:
                raise reply.failure

        def getresponse(self):
            return nullcontext(SimpleNamespace(status=reply.status, read=lambda size: reply.body[:size]))

        def close(self):
            calls.append("closed")

    def forbid_plain_http(*args, **kwargs):
        pytest.fail("Unexpected plain HTTP connection")

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
    monkeypatch.setattr(http.client, "HTTPConnection", forbid_plain_http)
    monkeypatch.setenv("OPENAI_BASE_URL", urlunsplit(("https", host, "/v1/", "", "")))
    monkeypatch.setenv("OPENAI_MODEL", "fixture-model")
    monkeypatch.setenv("OPENAI_API_KEY", credential)
    return reply, calls, credential


def successful_reply(reply, **fields):
    reply.body = json.dumps({
        "choices": [{"message": {"content": '{"answer": 1}'}}],
        **fields,
    }).encode()


def test_schema_request_usage_and_safe_logging(protocol, caplog):
    reply, calls, credential = protocol
    successful_reply(reply, usage={
        "prompt_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens": 5,
    })
    prompt = "synthetic prompt contents"
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}}
    with caplog.at_level(logging.DEBUG, logger=OpenAIHTTPTextModel.__module__):
        result = OpenAIHTTPTextModel(timeout=9).generate(prompt, schema=schema)
    method, path, body, headers, timeout = calls[0]
    assert (method, path, timeout) == ("POST", "/v1/chat/completions", 9)
    assert headers["Content-Type"] == "application/json"
    assert body == {
        "model": "fixture-model",
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {
            "type": "json_schema", "json_schema": {"name": "output", "schema": schema},
        },
    }
    assert calls[1:] == ["closed"]
    assert result.text == '{"answer": 1}'
    assert result.error is result.exit_code is None
    assert result.elapsed >= 0
    assert result.totals == {"input_tokens": 12, "cached_input_tokens": 0, "output_tokens": 5}
    assert prompt_digest(prompt) in caplog.text
    assert prompt not in caplog.text
    assert credential not in caplog.text


def test_json_mode_call_overrides_and_partial_usage(protocol):
    reply, calls, _ = protocol
    successful_reply(reply, usage={"prompt_tokens": 0, "completion_tokens": True})
    model = OpenAIHTTPTextModel(json_mode=True)
    result = model.generate("prompt", model="override", timeout=2, schema={"type": "object"})
    _, _, body, _, timeout = calls[0]
    assert body["response_format"] == {"type": "json_object"}
    assert (body["model"], timeout) == ("override", 2)
    assert result.error is None
    assert result.totals == {"input_tokens": 0, "cached_input_tokens": None, "output_tokens": None}


def test_absent_usage_and_schema(protocol):
    reply, calls, _ = protocol
    successful_reply(reply)
    result = OpenAIHTTPTextModel().generate("prompt")
    assert result.error is None
    assert result.usage == ()
    assert all(value is None for value in result.totals.values())
    assert "response_format" not in calls[0][2]


@pytest.mark.parametrize(("status", "body", "error"), [
    (400, b'{"error":{"code":"invalid_json_schema"}}', TextError.NONZERO_EXIT),
    (401, b'{"error":{"code":"invalid_api_key"}}', TextError.NONZERO_EXIT),
    (402, b"", TextError.QUOTA),
    (429, b"request limited", TextError.QUOTA),
    (403, b'{"error":{"type":"insufficient_quota"}}', TextError.QUOTA),
    (503, b"unavailable", TextError.NONZERO_EXIT),
    (302, b"", TextError.NONZERO_EXIT),
    (200, b"not JSON", TextError.PARSE),
    (200, b'{"choices":[]}', TextError.PARSE),
    (200, b'{"choices":[{"message":{"content":"text"}}],"usage":NaN}', TextError.PARSE),
])
def test_response_errors(protocol, status, body, error):
    reply, calls, _ = protocol
    reply.status, reply.body = status, body
    result = OpenAIHTTPTextModel().generate("prompt", schema={"type": "invalid"})
    assert result.error is error
    assert result.exit_code is None
    assert calls[-1] == "closed"


@pytest.mark.parametrize(("failure", "error"), [
    (TimeoutError, TextError.TIMEOUT),
    (ConnectionRefusedError, TextError.NONZERO_EXIT),
    (http.client.RemoteDisconnected, TextError.NONZERO_EXIT),
])
def test_transport_errors(protocol, failure, error):
    reply, calls, _ = protocol
    reply.failure = failure("provider diagnostic")
    result = OpenAIHTTPTextModel().generate("prompt")
    assert result.error is error
    assert calls[-1] == "closed"


@pytest.mark.parametrize("schema", [[], {"type": object()}, {"default": float("nan")}])
def test_invalid_request_schema_does_not_connect(protocol, schema):
    _, calls, _ = protocol
    result = OpenAIHTTPTextModel().generate("prompt", schema=schema)
    assert result.error is TextError.PARSE
    assert calls == []


@pytest.mark.parametrize("timeout", [True, 0, -1, float("inf"), float("nan"), "1"])
def test_constructor_rejects_bad_timeouts(protocol, timeout):
    with pytest.raises(ValueError, match="timeout"):
        OpenAIHTTPTextModel(timeout=timeout)


def test_constructor_rejects_non_ascii_path(protocol, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/路径")
    with pytest.raises(ValueError, match="ASCII"):
        OpenAIHTTPTextModel()


def test_response_body_limit(protocol):
    reply, _, _ = protocol
    reply.body = b"x" * (4 * 1024 * 1024 + 1)
    assert OpenAIHTTPTextModel().generate("prompt").error is TextError.PARSE


def test_deadline_covers_wait_for_headers(protocol, monkeypatch):
    from threading import Event

    entered = Event()
    release = Event()
    closed = Event()
    connection = http.client.HTTPSConnection

    class SlowConnection(connection):
        def getresponse(self):
            entered.set()
            release.wait(5)
            return super().getresponse()

        def close(self):
            super().close()
            closed.set()

    monkeypatch.setattr(http.client, "HTTPSConnection", SlowConnection)
    try:
        result = OpenAIHTTPTextModel(timeout=0.1).generate("prompt")
        assert entered.is_set()
        assert not closed.is_set()
        assert result.error is TextError.TIMEOUT
    finally:
        release.set()
        assert closed.wait(2)


def test_future_timeout_uses_python_310_exception(protocol, monkeypatch):
    from concurrent.futures import Future
    from importlib import import_module

    class LegacyFutureTimeout(Exception):
        pass

    class LegacyFuture(Future):
        def result(self, timeout=None):
            raise LegacyFutureTimeout

    adapter = import_module(OpenAIHTTPTextModel.__module__)
    monkeypatch.setattr(adapter, "Future", LegacyFuture)
    monkeypatch.setattr(adapter, "FutureTimeoutError", LegacyFutureTimeout)
    assert OpenAIHTTPTextModel().generate("prompt").error is TextError.TIMEOUT
