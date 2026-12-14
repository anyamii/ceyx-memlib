"""Non-streaming Chat Completions adapter for the P319 text model contract."""

import http.client
import json
import logging
import math
import os
from time import monotonic
from urllib.parse import urlsplit

from .text_model import TextError, TextResult, prompt_digest


_LOG = logging.getLogger(__name__)
_QUOTA_CODES = {
    "billing_hard_limit_reached",
    "billing_not_active",
    "insufficient_quota",
    "quota_exceeded",
    "rate_limit_exceeded",
    "usage_limit_reached",
}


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
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Chat Completions timeout must be positive and finite")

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
        connection = connection_type(self._host, self._port, timeout=timeout)
        try:
            connection.request("POST", self._path, body=body, headers=headers)
            response = connection.getresponse()
            status = response.status
            if status in (402, 429):
                return TextResult(error=TextError.QUOTA, elapsed=monotonic() - started)
            data = response.read()
        except TimeoutError:
            return TextResult(error=TextError.TIMEOUT, elapsed=monotonic() - started)
        except (OSError, http.client.HTTPException):
            return TextResult(error=TextError.NONZERO_EXIT, elapsed=monotonic() - started)
        finally:
            connection.close()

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
