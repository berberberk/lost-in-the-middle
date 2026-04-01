"""Contract tests for provider abstraction base models and interface."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from litm_repro.providers.base import (
    ProviderClient,
    ProviderResult,
    ProviderSettings,
    UsageStats,
)


def test_provider_settings_defaults_and_validation() -> None:
    settings = ProviderSettings(model="google/gemini-2.0-flash-lite-001")

    assert settings.model == "google/gemini-2.0-flash-lite-001"
    assert settings.max_output_tokens == 32
    assert settings.temperature == 0.0
    assert settings.top_p == 1.0
    assert settings.timeout_seconds == 60.0

    with pytest.raises(ValidationError):
        ProviderSettings(model="", max_output_tokens=32)
    with pytest.raises(ValidationError):
        ProviderSettings(model="model", max_output_tokens=0)
    with pytest.raises(ValidationError):
        ProviderSettings(model="model", top_p=0.0)
    with pytest.raises(ValidationError):
        ProviderSettings(model="model", timeout_seconds=0)


def test_usage_stats_accepts_non_negative_values() -> None:
    usage = UsageStats(
        input_tokens=15,
        output_tokens=3,
        total_tokens=18,
        estimated=False,
        cost_usd=0.0042,
    )

    assert usage.input_tokens == 15
    assert usage.output_tokens == 3
    assert usage.total_tokens == 18
    assert usage.estimated is False
    assert usage.cost_usd == 0.0042


def test_usage_stats_rejects_total_tokens_smaller_than_parts() -> None:
    with pytest.raises(ValidationError):
        UsageStats(input_tokens=20, output_tokens=5, total_tokens=24)


def test_provider_result_validates_http_status_and_error_consistency() -> None:
    result = ProviderResult(
        text="v2",
        usage=UsageStats(input_tokens=10, output_tokens=2, total_tokens=12),
        raw={"id": "abc"},
        status="ok",
        error=None,
        latency_ms=123.4,
        provider_http_status=200,
        provider_finish_reason="stop",
    )
    assert result.status == "ok"
    assert result.error is None
    assert result.provider_http_status == 200
    assert result.provider_finish_reason == "stop"

    with pytest.raises(ValidationError):
        ProviderResult(status="ok", error="should not be present")
    with pytest.raises(ValidationError):
        ProviderResult(status="provider_error", provider_http_status=99)


def test_provider_result_convenience_constructors() -> None:
    usage = UsageStats(input_tokens=4, output_tokens=1, total_tokens=5, estimated=True)
    success = ProviderResult.ok(
        text="value_1",
        usage=usage,
        raw={"mock": True},
        latency_ms=50.0,
        provider_http_status=200,
        provider_finish_reason="stop",
    )
    assert success.status == "ok"
    assert success.text == "value_1"
    assert success.usage == usage
    assert success.error is None
    assert success.provider_finish_reason == "stop"

    failure = ProviderResult.failure(
        status="provider_error",
        error="timeout reached",
        raw={"error": "timeout"},
        latency_ms=1500.0,
        provider_http_status=504,
    )
    assert failure.status == "provider_error"
    assert failure.error == "timeout reached"
    assert failure.text is None


def test_provider_client_protocol_runtime_compatibility() -> None:
    class DummyClient:
        def generate(self, prompt: str, settings: ProviderSettings) -> ProviderResult:
            _ = (prompt, settings)
            return ProviderResult.ok(text="v2")

    client: Any = DummyClient()
    assert isinstance(client, ProviderClient)
    result = client.generate("prompt text", ProviderSettings(model="dummy/model"))
    assert isinstance(result, ProviderResult)
