"""Tests for OpenRouter provider client normalization and robustness."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request

from litm_repro.providers.base import ProviderSettings
from litm_repro.providers.openrouter import OpenRouterClient


class _FakeResponse:
    """Minimal fake HTTP response object for provider tests."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body.encode("utf-8")
        self.closed = False

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        self.closed = True

    def getcode(self) -> int:
        return self.status


def _build_http_error(code: int, payload: dict[str, object] | str) -> HTTPError:
    """Create HTTPError carrying JSON or plain-text response body."""
    body = payload if isinstance(payload, str) else json.dumps(payload)
    return HTTPError(
        url="https://openrouter.ai/api/v1/chat/completions",
        code=code,
        msg="HTTP error",
        hdrs=None,
        fp=io.BytesIO(body.encode("utf-8")),
    )


def test_openrouter_client_success_parses_text_usage_and_request_shape() -> None:
    captured: dict[str, object] = {}

    def fake_executor(request: Request, timeout: float) -> _FakeResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return _FakeResponse(
            status=200,
            body=json.dumps(
                {
                    "id": "resp_1",
                    "choices": [{"message": {"content": "v2"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 2, "total_tokens": 15},
                }
            ),
        )

    client = OpenRouterClient(
        api_key="test_api_key",
        base_url="https://openrouter.ai/api/v1",
        request_executor=fake_executor,
    )
    settings = ProviderSettings(model="google/gemini-2.0-flash-lite-001", timeout_seconds=12.5)
    result = client.generate("prompt text", settings)

    assert result.status == "ok"
    assert result.text == "v2"
    assert result.error is None
    assert result.provider_http_status == 200
    assert result.provider_finish_reason == "stop"
    assert result.usage is not None
    assert result.usage.input_tokens == 13
    assert result.usage.output_tokens == 2
    assert result.usage.total_tokens == 15
    assert result.raw["id"] == "resp_1"
    assert result.latency_ms is not None and result.latency_ms >= 0.0

    request = captured["request"]
    assert isinstance(request, Request)
    assert request.full_url == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["timeout"] == 12.5

    request_headers = {key.lower(): value for key, value in request.header_items()}
    assert request_headers["authorization"] == "Bearer test_api_key"
    assert request_headers["content-type"] == "application/json"

    payload = json.loads(request.data.decode("utf-8"))
    assert payload["model"] == "google/gemini-2.0-flash-lite-001"
    assert payload["temperature"] == 0.0
    assert payload["top_p"] == 1.0
    assert payload["max_tokens"] == 32
    assert payload["messages"] == [{"role": "user", "content": "prompt text"}]


def test_openrouter_client_supports_stdlib_urlopen_signature() -> None:
    captured: dict[str, object] = {}

    def fake_executor(
        request: Request,
        data: object | None = None,
        timeout: float = 0.0,
    ) -> _FakeResponse:
        captured["request"] = request
        captured["data"] = data
        captured["timeout"] = timeout
        return _FakeResponse(
            status=200,
            body=json.dumps(
                {
                    "choices": [{"message": {"content": "value_1"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
                }
            ),
        )

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt text", ProviderSettings(model="model/name", timeout_seconds=12.5))

    assert result.status == "ok"
    assert result.text == "value_1"
    assert isinstance(captured["request"], Request)
    assert captured["data"] is None
    assert captured["timeout"] == 12.5


def test_openrouter_client_extracts_length_finish_reason() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        return _FakeResponse(
            status=200,
            body=json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "123e4567-e89b-12d3-a456-4266141740"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 32, "total_tokens": 42},
                }
            ),
        )

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "ok"
    assert result.provider_finish_reason == "length"


def test_openrouter_client_handles_rate_limit_response() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        raise _build_http_error(429, {"error": {"message": "rate limit"}})

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "rate_limited"
    assert result.text is None
    assert result.provider_http_status == 429
    assert result.error is not None
    assert "rate limit" in result.error.lower()


def test_openrouter_client_handles_server_error_response() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        raise _build_http_error(503, {"error": {"message": "upstream unavailable"}})

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "server_error"
    assert result.text is None
    assert result.provider_http_status == 503
    assert result.error is not None
    assert "upstream unavailable" in result.error.lower()


def test_openrouter_client_handles_timeout_error() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        raise TimeoutError("request timed out")

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "timeout_error"
    assert result.text is None
    assert result.provider_http_status is None
    assert result.error is not None
    assert "timed out" in result.error.lower()


def test_openrouter_client_handles_network_error() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        raise URLError("dns failure")

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "network_error"
    assert result.text is None
    assert result.provider_http_status is None
    assert result.error is not None
    assert "dns failure" in result.error.lower()


def test_openrouter_client_handles_invalid_json_response() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        return _FakeResponse(status=200, body="not json")

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "provider_error"
    assert result.text is None
    assert result.provider_http_status == 200
    assert result.error is not None
    assert "invalid json" in result.error.lower()


def test_openrouter_client_handles_content_blocks_format() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        return _FakeResponse(
            status=200,
            body=json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": [
                                    {"type": "text", "text": "v2"},
                                ]
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
                }
            ),
        )

    client = OpenRouterClient(api_key="test_api_key", request_executor=fake_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "ok"
    assert result.text == "v2"


def test_openrouter_client_accepts_custom_request_executor_signature() -> None:
    def fake_executor(_: Request, __: float) -> _FakeResponse:
        return _FakeResponse(status=200, body=json.dumps({"choices": [{"text": "value_1"}]}))

    typed_executor: Callable[[Request, float], _FakeResponse] = fake_executor
    client = OpenRouterClient(api_key="test_api_key", request_executor=typed_executor)
    result = client.generate("prompt", ProviderSettings(model="model/name"))

    assert result.status == "ok"
    assert result.text == "value_1"
