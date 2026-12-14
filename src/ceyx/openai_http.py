"""Non-streaming Chat Completions adapter for the P319 text model contract."""

import http.client
import json
import logging
import math
import os
import socket
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from threading import Thread
from time import monotonic
from urllib.parse import urlsplit

from .text_model import TextError, TextResult, prompt_digest


_BODY_LIMIT = 4 * 1024 * 1024
_LOG = logging.getLogger(__name__)
_QUOTA_CODES = {
    "billing_hard_limit_reached",
    "billing_not_active",
    "insufficient_quota",
    "quota_exceeded",
    "rate_limit_exceeded",
    "usage_limit_reached",
}


def _validate_timeout(timeout):
    if (type(timeout) not in (int, float)
            or not 0 < timeout <= 1e9 or not math.isfinite(timeout)):
        raise ValueError("Chat Completions timeout must be positive and finite")


def _invalid_constant(value: str) -> None:
    raise ValueError("Non-JSON numeric constant")


def _usage(payload: dict) -> tuple[dict[str, int], ...]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return ()
    details = usage.get("prompt_tokens_details")
    counts = {
        "input_tokens": usage.get("prompt_tokens"),
        "cached_input_tokens": details.get("cached_tokens") if isinstance(details, dict) else None,
        "output_tokens": usage.get("completion_tokens"),
    }
    return ({name: count for name, count in counts.items()
             if type(count) is int and count >= 0},)


def _http_error(status: int, body: bytes) -> TextError:
    if status in (402, 429):
        return TextError.QUOTA
    try:
        payload = json.loads(body, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        return TextError.NONZERO_EXIT
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        for field in ("code", "type"):
            value = error.get(field)
            if isinstance(value, str) and value.lower() in _QUOTA_CODES:
                return TextError.QUOTA
    return TextError.NONZERO_EXIT


class OpenAIHTTPTextModel:
    """Read omitted connection settings from OPENAI_BASE_URL, OPENAI_MODEL and OPENAI_API_KEY.

    The base URL is the API root. A per-call model or timeout overrides the
    configured default. A schema selects json_schema, or json_object when
    json_mode is enabled. Application code validates the returned text.
    """

    def __init__(self, *, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: float = 60,
                 json_mode: bool = False):
        try:
            url = urlsplit(base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", ""))
            host, port = url.hostname, url.port
        except ValueError:
            raise ValueError("Invalid Chat Completions base URL") from None
        if (url.scheme not in ("http", "https") or not host
                or url.username is not None or url.query or url.fragment):
            raise ValueError("Invalid Chat Completions base URL")
        self._scheme = url.scheme
        self._host = host
        self._port = port
        self._path = url.path.rstrip("/") + "/chat/completions"
        if any(not 33 <= ord(char) <= 126 for char in self._path):
            raise ValueError("Chat Completions path must use printable ASCII without spaces")
        _validate_timeout(timeout)
        self._model = model if model is not None else os.getenv("OPENAI_MODEL")
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        if (not self._api_key or not self._api_key.isascii()
                or any(not 33 <= ord(char) <= 126 for char in self._api_key)):
            raise ValueError("A valid Chat Completions API key is required")
        self._timeout = timeout
        self._json_mode = json_mode

    def generate(self, prompt: str, *, model: str = "", timeout: float | None = None,
                 schema: dict | None = None) -> TextResult:
        started = monotonic()
        _LOG.debug("Chat Completions prompt_sha256=%s", prompt_digest(prompt))
        selected_model = model or self._model
        timeout = self._timeout if timeout is None else timeout
        if not selected_model:
            raise ValueError("A Chat Completions model is required")
        _validate_timeout(timeout)

        payload = {
            "model": selected_model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if schema is not None:
            if not isinstance(schema, dict):
                return TextResult(error=TextError.PARSE, elapsed=monotonic() - started)
            payload["response_format"] = (
                {"type": "json_object"} if self._json_mode else
                {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
            )
        try:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, RecursionError):
            return TextResult(error=TextError.PARSE, elapsed=monotonic() - started)

        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"}
        connection_type = (http.client.HTTPSConnection if self._scheme == "https"
                           else http.client.HTTPConnection)
        deadline = started + timeout
        result = Future()
        sockets = []

        def request():
            connection = connection_type(self._host, self._port, timeout=timeout)
            try:
                connection.connect()
                sockets.append(connection.sock)
                if monotonic() >= deadline:
                    raise TimeoutError
                connection.request("POST", self._path, body=body, headers=headers)
                with connection.getresponse() as response:
                    status = response.status
                    data = b"" if status in (402, 429) else response.read(_BODY_LIMIT + 1)
            finally:
                connection.close()
            return status, data

        def run():
            try:
                result.set_result(_parse_response(*request(), started))
            except Exception as exc:
                result.set_exception(exc)

        Thread(target=run, daemon=True).start()
        try:
            response = result.result(timeout=max(0, deadline - monotonic()))
            if monotonic() >= deadline:
                raise TimeoutError
        except (TimeoutError, FutureTimeoutError):
            if sockets and sockets[0] is not None:
                try:
                    sockets[0].shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            return TextResult(error=TextError.TIMEOUT, elapsed=monotonic() - started)
        except (OSError, http.client.HTTPException):
            return TextResult(error=TextError.NONZERO_EXIT, elapsed=monotonic() - started)

        return response


def _parse_response(status, data, started):
    if status in (402, 429):
        return TextResult(error=TextError.QUOTA, elapsed=monotonic() - started)
    if len(data) > _BODY_LIMIT:
        return TextResult(error=TextError.PARSE, elapsed=monotonic() - started)
    if not 200 <= status < 300:
        return TextResult(error=_http_error(status, data), elapsed=monotonic() - started)
    usage = ()
    try:
        payload = json.loads(data, parse_constant=_invalid_constant)
        if isinstance(payload, dict):
            usage = _usage(payload)
        content = payload["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Missing Chat Completions text")
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        return TextResult(usage=usage, error=TextError.PARSE, elapsed=monotonic() - started)
    return TextResult(text=content, usage=usage, elapsed=monotonic() - started)
