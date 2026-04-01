"""Retry policy helpers for provider calls in inference runs."""

from __future__ import annotations

import random
import socket
import time
from collections.abc import Callable, Mapping
from typing import Any, TypeVar
from urllib.error import URLError

T = TypeVar("T")

_RETRYABLE_RESULT_STATUSES = {
    "rate_limited",
    "server_error",
    "timeout_error",
    "network_error",
}

_RETRYABLE_MESSAGE_SNIPPETS = (
    "timeout",
    "timed out",
    "temporary",
    "temporarily",
    "rate limit",
    "too many requests",
    "unavailable",
    "connection reset",
    "connection aborted",
    "network",
    "dns",
)


def should_retry(error: Exception | str | None, status_code: int | None = None) -> bool:
    """Decide whether an operation should be retried.

    Args:
        error: Exception instance or error text.
        status_code: Optional HTTP status code.

    Returns:
        bool: ``True`` when retry should be attempted.
    """
    if status_code == 429:
        return True
    if status_code is not None and 500 <= status_code <= 599:
        return True

    if error is None:
        return False

    if isinstance(error, (TimeoutError, socket.timeout, URLError, ConnectionError)):
        return True

    error_text = str(error).strip().lower()
    if not error_text:
        return False
    return any(snippet in error_text for snippet in _RETRYABLE_MESSAGE_SNIPPETS)


def compute_backoff_seconds(
    attempt: int,
    *,
    base_seconds: float = 1.0,
    max_seconds: float = 20.0,
    jitter_ratio: float = 0.1,
    rng: random.Random | None = None,
) -> float:
    """Compute bounded exponential backoff with optional jitter.

    Args:
        attempt: Zero-based retry attempt index.
        base_seconds: Base delay for attempt zero.
        max_seconds: Maximum allowed backoff delay.
        jitter_ratio: Relative random jitter range (``0.1`` means ``+-10%``).
        rng: Optional random generator for deterministic jitter in tests.

    Returns:
        float: Delay in seconds.

    Raises:
        ValueError: If input parameters are out of allowed range.
    """
    if attempt < 0:
        raise ValueError(f"attempt must be >= 0, got {attempt}.")
    if base_seconds <= 0:
        raise ValueError(f"base_seconds must be > 0, got {base_seconds}.")
    if max_seconds <= 0:
        raise ValueError(f"max_seconds must be > 0, got {max_seconds}.")
    if jitter_ratio < 0:
        raise ValueError(f"jitter_ratio must be >= 0, got {jitter_ratio}.")

    delay = min(max_seconds, base_seconds * (2**attempt))
    if jitter_ratio == 0:
        return delay

    random_source = rng if rng is not None else random
    jitter_multiplier = 1.0 + random_source.uniform(-jitter_ratio, jitter_ratio)
    jittered = delay * jitter_multiplier
    if jittered < 0.0:
        return 0.0
    if jittered > max_seconds:
        return max_seconds
    return jittered


def run_with_retries(
    operation: Callable[[], T],
    *,
    max_retries: int = 5,
    base_seconds: float = 1.0,
    max_seconds: float = 20.0,
    jitter_ratio: float = 0.1,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    should_retry_fn: Callable[[Exception | str | None, int | None], bool] = should_retry,
) -> T:
    """Run operation with bounded retries for transient failures.

    The helper supports two failure channels:

    1. Raised exceptions from ``operation``.
    2. Provider-like result objects/mappings with ``status``, ``error``,
       and ``provider_http_status`` fields.

    Args:
        operation: Zero-argument callable to execute.
        max_retries: Maximum number of retries after initial attempt.
        base_seconds: Base retry delay.
        max_seconds: Maximum retry delay.
        jitter_ratio: Relative jitter factor for delays.
        sleep_fn: Sleep function for delays (injectable for tests).
        rng: Optional random generator for jitter.
        should_retry_fn: Predicate deciding retryability by error and status code.

    Returns:
        T: Operation result.

    Raises:
        Exception: Re-raises non-retryable exceptions or exceptions after exhaustion.
        ValueError: If retry settings are invalid.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}.")

    attempt = 0
    while True:
        try:
            result = operation()
        except Exception as exc:
            if attempt >= max_retries or not should_retry_fn(exc, None):
                raise
            sleep_fn(
                compute_backoff_seconds(
                    attempt,
                    base_seconds=base_seconds,
                    max_seconds=max_seconds,
                    jitter_ratio=jitter_ratio,
                    rng=rng,
                )
            )
            attempt += 1
            continue

        status, error_message, status_code = _extract_result_retry_fields(result)
        if status is None or status == "ok":
            return result

        is_retryable = (
            status in _RETRYABLE_RESULT_STATUSES
            or should_retry_fn(error_message, status_code)
        )
        if attempt >= max_retries or not is_retryable:
            return result

        sleep_fn(
            compute_backoff_seconds(
                attempt,
                base_seconds=base_seconds,
                max_seconds=max_seconds,
                jitter_ratio=jitter_ratio,
                rng=rng,
            )
        )
        attempt += 1


def _extract_result_retry_fields(result: Any) -> tuple[str | None, str | None, int | None]:
    """Extract retry fields from provider-like result object.

    Args:
        result: Arbitrary operation result.

    Returns:
        tuple[str | None, str | None, int | None]: Status, error message, and HTTP status.
    """
    if isinstance(result, Mapping):
        status = _to_optional_str(result.get("status"))
        error_message = _to_optional_str(result.get("error"))
        status_code = _to_optional_int(result.get("provider_http_status"))
        return status, error_message, status_code

    status = _to_optional_str(getattr(result, "status", None))
    error_message = _to_optional_str(getattr(result, "error", None))
    status_code = _to_optional_int(getattr(result, "provider_http_status", None))
    return status, error_message, status_code


def _to_optional_str(value: Any) -> str | None:
    """Convert value to stripped string when possible.

    Args:
        value: Raw value.

    Returns:
        str | None: Normalized string or ``None``.
    """
    if value is None:
        return None
    string_value = str(value).strip()
    return string_value if string_value else None


def _to_optional_int(value: Any) -> int | None:
    """Convert value to integer when possible.

    Args:
        value: Raw value.

    Returns:
        int | None: Converted integer or ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

