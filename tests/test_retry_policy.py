"""Tests for retry policy helpers used by inference providers."""

from __future__ import annotations

import random
from urllib.error import URLError

import pytest

from litm_repro.providers.base import ProviderResult
from litm_repro.inference.retry_policy import (
    compute_backoff_seconds,
    run_with_retries,
    should_retry,
)


def test_should_retry_on_transient_http_status_codes() -> None:
    assert should_retry(None, status_code=429) is True
    assert should_retry(None, status_code=500) is True
    assert should_retry(None, status_code=503) is True
    assert should_retry(None, status_code=400) is False
    assert should_retry(None, status_code=404) is False


def test_should_retry_on_timeout_and_network_errors() -> None:
    assert should_retry(TimeoutError("request timed out"), status_code=None) is True
    assert should_retry(URLError("dns failure"), status_code=None) is True
    assert should_retry("temporary network issue", status_code=None) is True
    assert should_retry(ValueError("invalid payload"), status_code=None) is False


def test_compute_backoff_seconds_is_deterministic_with_seeded_rng() -> None:
    first_rng = random.Random(7)
    second_rng = random.Random(7)

    first = [
        compute_backoff_seconds(
            attempt=index,
            base_seconds=1.0,
            max_seconds=20.0,
            jitter_ratio=0.2,
            rng=first_rng,
        )
        for index in range(6)
    ]
    second = [
        compute_backoff_seconds(
            attempt=index,
            base_seconds=1.0,
            max_seconds=20.0,
            jitter_ratio=0.2,
            rng=second_rng,
        )
        for index in range(6)
    ]

    assert first == second
    for index, value in enumerate(first):
        expected_without_jitter = min(20.0, 1.0 * (2**index))
        lower = expected_without_jitter * 0.8
        upper = expected_without_jitter * 1.2
        assert lower <= value <= upper


def test_compute_backoff_seconds_rejects_invalid_args() -> None:
    with pytest.raises(ValueError):
        compute_backoff_seconds(attempt=-1)
    with pytest.raises(ValueError):
        compute_backoff_seconds(attempt=0, base_seconds=0)
    with pytest.raises(ValueError):
        compute_backoff_seconds(attempt=0, max_seconds=0)
    with pytest.raises(ValueError):
        compute_backoff_seconds(attempt=0, jitter_ratio=-0.1)


def test_run_with_retries_retries_retryable_result_until_success() -> None:
    calls: dict[str, int] = {"count": 0}
    delays: list[float] = []

    def operation() -> ProviderResult:
        calls["count"] += 1
        if calls["count"] == 1:
            return ProviderResult.failure(
                status="rate_limited",
                error="rate limit",
                provider_http_status=429,
            )
        return ProviderResult.ok(text="v2")

    result = run_with_retries(
        operation,
        max_retries=3,
        base_seconds=0.5,
        max_seconds=5.0,
        jitter_ratio=0.0,
        sleep_fn=delays.append,
    )

    assert result.status == "ok"
    assert calls["count"] == 2
    assert delays == [0.5]


def test_run_with_retries_returns_non_retryable_result_without_sleep() -> None:
    calls: dict[str, int] = {"count": 0}
    delays: list[float] = []

    def operation() -> ProviderResult:
        calls["count"] += 1
        return ProviderResult.failure(
            status="provider_error",
            error="bad request",
            provider_http_status=400,
        )

    result = run_with_retries(
        operation,
        max_retries=5,
        jitter_ratio=0.0,
        sleep_fn=delays.append,
    )

    assert result.status == "provider_error"
    assert calls["count"] == 1
    assert delays == []


def test_run_with_retries_returns_last_retryable_result_after_exhaustion() -> None:
    calls: dict[str, int] = {"count": 0}
    delays: list[float] = []

    def operation() -> ProviderResult:
        calls["count"] += 1
        return ProviderResult.failure(
            status="server_error",
            error="temporary outage",
            provider_http_status=503,
        )

    result = run_with_retries(
        operation,
        max_retries=2,
        base_seconds=0.1,
        max_seconds=1.0,
        jitter_ratio=0.0,
        sleep_fn=delays.append,
    )

    assert result.status == "server_error"
    assert calls["count"] == 3
    assert delays == [0.1, 0.2]


def test_run_with_retries_retries_exceptions_and_raises_when_exhausted() -> None:
    calls: dict[str, int] = {"count": 0}
    delays: list[float] = []

    def operation() -> str:
        calls["count"] += 1
        raise TimeoutError("request timed out")

    with pytest.raises(TimeoutError):
        run_with_retries(
            operation,
            max_retries=2,
            base_seconds=0.1,
            max_seconds=1.0,
            jitter_ratio=0.0,
            sleep_fn=delays.append,
        )

    assert calls["count"] == 3
    assert delays == [0.1, 0.2]


def test_run_with_retries_does_not_retry_non_retryable_exception() -> None:
    calls: dict[str, int] = {"count": 0}
    delays: list[float] = []

    def operation() -> str:
        calls["count"] += 1
        raise ValueError("invalid payload")

    with pytest.raises(ValueError):
        run_with_retries(
            operation,
            max_retries=4,
            jitter_ratio=0.0,
            sleep_fn=delays.append,
        )

    assert calls["count"] == 1
    assert delays == []

