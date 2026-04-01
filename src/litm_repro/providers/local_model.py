"""Deterministic local provider stub for integration and smoke tests."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from litm_repro.hashing import stable_hash_json
from litm_repro.providers.base import ProviderResult, ProviderSettings, UsageStats
from litm_repro.token_estimation import estimate_tokens_from_text

_JSON_BLOCK_PATTERN = re.compile(r"\nJSON:\n(?P<json>\{.*?\})", flags=re.DOTALL)
_BASELINE_KEY_PATTERN = re.compile(r"\nTarget key:\n(?P<key>[^\n]+)\s*$")
_QUERY_KEY_PATTERN = re.compile(r"Find the value associated with this key:\s*(?P<key>[^\n]+)")
_QUERY_KEY_REPEAT_PATTERN = re.compile(
    r"Again, return the value associated with this key:\s*(?P<key>[^\n]+)"
)

_SUPPORTED_STUB_MODES = {
    "normal",
    "wrong_value",
    "empty_response",
    "provider_error",
    "provider_error_once",
}


class LocalModelClient:
    """Deterministic local provider stub.

    This client is intentionally lightweight. It does not run any local model
    runtime. Instead, it parses canonical prompts and returns deterministic
    synthetic outputs suitable for integration and smoke tests.
    """

    def __init__(self) -> None:
        self._prompt_attempt_counts: dict[str, int] = {}

    def generate(self, prompt: str, settings: ProviderSettings) -> ProviderResult:
        """Generate deterministic stub output.

        Args:
            prompt: Prompt text produced by the prompt layer.
            settings: Provider settings. ``settings.metadata`` may include
                ``stub_mode`` to force behavior variants.

        Returns:
            ProviderResult: Normalized provider result.
        """
        stub_mode = _resolve_stub_mode(settings.metadata)
        prompt_key = stable_hash_json({"prompt": prompt})
        attempt_count = self._prompt_attempt_counts.get(prompt_key, 0)
        self._prompt_attempt_counts[prompt_key] = attempt_count + 1
        if stub_mode == "provider_error":
            return ProviderResult.failure(
                status="provider_error",
                error="Forced provider_error from local stub mode.",
                raw={"stub_mode": stub_mode},
                provider_http_status=500,
                usage=_estimate_usage(prompt, None),
            )
        if stub_mode == "provider_error_once" and attempt_count == 0:
            return ProviderResult.failure(
                status="provider_error",
                error="Forced provider_error_once from local stub mode.",
                raw={"stub_mode": stub_mode, "attempt_count": attempt_count + 1},
                provider_http_status=500,
                usage=_estimate_usage(prompt, None),
            )

        parsed = _parse_prompt_for_value(prompt)
        if parsed is None:
            return ProviderResult.failure(
                status="provider_error",
                error="Unable to parse prompt into (json, target_key).",
                raw={"stub_mode": stub_mode},
                provider_http_status=422,
                usage=_estimate_usage(prompt, None),
            )

        if stub_mode == "wrong_value":
            output_text = _build_wrong_value(prompt, parsed["value"])
        elif stub_mode == "empty_response":
            output_text = ""
        else:
            output_text = parsed["value"]

        return ProviderResult.ok(
            text=output_text,
            usage=_estimate_usage(prompt, output_text),
            raw={"stub_mode": stub_mode, "resolved_key": parsed["key"]},
            latency_ms=0.0,
            provider_http_status=200,
        )


def _resolve_stub_mode(metadata: Mapping[str, Any] | None) -> str:
    """Resolve local stub behavior mode from provider metadata.

    Args:
        metadata: Optional provider metadata payload.

    Returns:
        str: One of supported stub mode values.
    """
    if metadata is None:
        return "normal"
    raw_value = metadata.get("stub_mode", "normal")
    mode = str(raw_value).strip().lower()
    if mode not in _SUPPORTED_STUB_MODES:
        return "normal"
    return mode


def _parse_prompt_for_value(prompt: str) -> dict[str, str] | None:
    """Parse canonical prompt and resolve target key value.

    Args:
        prompt: Prompt text.

    Returns:
        dict[str, str] | None: Dictionary with ``key`` and ``value`` or ``None``.
    """
    json_payload = _extract_json_payload(prompt)
    if json_payload is None:
        return None

    target_key = _extract_target_key(prompt)
    if target_key is None:
        return None

    if target_key not in json_payload:
        return None

    value = json_payload[target_key]
    if not isinstance(value, str):
        return None

    return {"key": target_key, "value": value}


def _extract_json_payload(prompt: str) -> dict[str, Any] | None:
    """Extract JSON object block from prompt text.

    Args:
        prompt: Prompt text payload.

    Returns:
        dict[str, Any] | None: Parsed JSON dictionary or ``None``.
    """
    match = _JSON_BLOCK_PATTERN.search(prompt)
    if match is None:
        return None
    raw_json = match.group("json")
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _extract_target_key(prompt: str) -> str | None:
    """Extract target key from baseline or query-aware prompt format.

    Args:
        prompt: Prompt text payload.

    Returns:
        str | None: Resolved target key or ``None``.
    """
    baseline_match = _BASELINE_KEY_PATTERN.search(prompt)
    if baseline_match is not None:
        return baseline_match.group("key").strip()

    query_match = _QUERY_KEY_PATTERN.search(prompt)
    repeated_match = _QUERY_KEY_REPEAT_PATTERN.search(prompt)
    if query_match is None and repeated_match is None:
        return None

    if query_match is not None and repeated_match is not None:
        first = query_match.group("key").strip()
        second = repeated_match.group("key").strip()
        if first != second:
            return None
        return first

    match = query_match or repeated_match
    assert match is not None
    return match.group("key").strip()


def _build_wrong_value(prompt: str, gold_value: str) -> str:
    """Build deterministic wrong value for negative stub scenarios.

    Args:
        prompt: Prompt text payload.
        gold_value: Gold value extracted from prompt.

    Returns:
        str: Deterministic wrong value token.
    """
    candidate = f"wrong_{stable_hash_json({'prompt': prompt})[:12]}"
    if candidate == gold_value:
        return f"{candidate}_alt"
    return candidate


def _estimate_usage(prompt: str, output_text: str | None) -> UsageStats:
    """Estimate usage for local stub response.

    Args:
        prompt: Prompt text payload.
        output_text: Model output text when available.

    Returns:
        UsageStats: Estimated usage statistics.
    """
    input_tokens = estimate_tokens_from_text(prompt)
    output_tokens = estimate_tokens_from_text(output_text or "")
    total_tokens = input_tokens + output_tokens
    return UsageStats(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated=True,
        cost_usd=0.0,
    )
