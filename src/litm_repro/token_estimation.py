"""Token and budget estimation helpers for planned inference runs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from litm_repro.data.kv_schema import CanonicalKvExample
from litm_repro.prompts import PromptMode, build_prompt

_DEFAULT_TEMPLATE_VERSION_BY_MODE: dict[PromptMode, str] = {
    PromptMode.BASELINE: "kv_baseline_v1",
    PromptMode.QUERY_AWARE: "kv_query_aware_v1",
}

_INPUT_COST_KEYS = (
    "input_cost_per_1k_tokens",
    "input_usd_per_1k_tokens",
    "input_price_per_1k_tokens",
)
_OUTPUT_COST_KEYS = (
    "output_cost_per_1k_tokens",
    "output_usd_per_1k_tokens",
    "output_price_per_1k_tokens",
)
_MAX_OUTPUT_KEYS = (
    "max_output_tokens_per_example",
    "output_tokens_per_example",
    "max_output_tokens",
    "expected_output_tokens",
)


def estimate_tokens_from_text(text: str) -> int:
    """Estimate token count from text using a chars/4 heuristic.

    Args:
        text: Raw text payload.

    Returns:
        int: Estimated token count.
    """
    if not text:
        return 0
    return max(0, math.ceil(len(text) / 4.0))


def estimate_run_budget(
    subset: Iterable[CanonicalKvExample | Mapping[str, Any]],
    prompt_mode: PromptMode | str,
    provider_pricing: Mapping[str, Any],
) -> dict[str, Any]:
    """Estimate token usage and cost for a planned run.

    Args:
        subset: Iterable of canonical subset records.
        prompt_mode: Prompt mode used to build prompts.
        provider_pricing: Provider pricing payload containing at least
            input and output cost per 1k tokens.

    Returns:
        dict[str, Any]: Budget estimate payload.

    Raises:
        ValueError: If subset or pricing values are invalid.
    """
    examples = _normalize_subset_examples(subset)
    if not examples:
        raise ValueError("subset must contain at least one example.")

    mode = PromptMode.from_value(prompt_mode)
    pricing = _normalize_provider_pricing(provider_pricing)
    template_version = str(
        provider_pricing.get("template_version")
        or _DEFAULT_TEMPLATE_VERSION_BY_MODE[mode]
    )

    prompt_char_counts: list[int] = []
    input_token_estimates: list[int] = []
    for example in examples:
        prompt_text = build_prompt(example, mode=mode, template_version=template_version)
        prompt_char_counts.append(len(prompt_text))
        input_token_estimates.append(estimate_tokens_from_text(prompt_text))

    n_examples = len(examples)
    input_tokens_estimated = sum(input_token_estimates)
    output_tokens_estimated = n_examples * pricing["max_output_tokens_per_example"]
    total_tokens_estimated = input_tokens_estimated + output_tokens_estimated

    estimated_input_cost_usd = input_tokens_estimated / 1000.0 * pricing["input_cost_per_1k_tokens"]
    estimated_output_cost_usd = output_tokens_estimated / 1000.0 * pricing["output_cost_per_1k_tokens"]
    estimated_total_cost_usd = estimated_input_cost_usd + estimated_output_cost_usd

    return {
        "estimated_usage": True,
        "n_examples": n_examples,
        "prompt_mode": mode.value,
        "template_version": template_version,
        "input_cost_per_1k_tokens": pricing["input_cost_per_1k_tokens"],
        "output_cost_per_1k_tokens": pricing["output_cost_per_1k_tokens"],
        "max_output_tokens_per_example": pricing["max_output_tokens_per_example"],
        "mean_prompt_chars": sum(prompt_char_counts) / n_examples,
        "mean_input_tokens_estimated": input_tokens_estimated / n_examples,
        "input_tokens_estimated": input_tokens_estimated,
        "output_tokens_estimated": output_tokens_estimated,
        "total_tokens_estimated": total_tokens_estimated,
        "estimated_input_cost_usd": estimated_input_cost_usd,
        "estimated_output_cost_usd": estimated_output_cost_usd,
        "estimated_total_cost_usd": estimated_total_cost_usd,
    }


def _normalize_subset_examples(
    subset: Iterable[CanonicalKvExample | Mapping[str, Any]],
) -> list[CanonicalKvExample]:
    """Normalize subset records to canonical models.

    Args:
        subset: Iterable of canonical examples or dict payloads.

    Returns:
        list[CanonicalKvExample]: Normalized canonical examples.
    """
    normalized: list[CanonicalKvExample] = []
    for record in subset:
        if isinstance(record, CanonicalKvExample):
            normalized.append(record)
        else:
            normalized.append(CanonicalKvExample.model_validate(record))
    return normalized


def _normalize_provider_pricing(pricing: Mapping[str, Any]) -> dict[str, float | int]:
    """Normalize provider pricing payload.

    Args:
        pricing: Raw pricing payload.

    Returns:
        dict[str, float | int]: Normalized pricing fields.

    Raises:
        ValueError: If required fields are missing or invalid.
    """
    input_cost = _find_float(pricing, _INPUT_COST_KEYS)
    output_cost = _find_float(pricing, _OUTPUT_COST_KEYS)
    max_output_tokens = _find_int(pricing, _MAX_OUTPUT_KEYS, default=32)

    if input_cost is None:
        raise ValueError(
            "provider_pricing must define input cost per 1k tokens "
            f"(accepted keys: {', '.join(_INPUT_COST_KEYS)})."
        )
    if output_cost is None:
        raise ValueError(
            "provider_pricing must define output cost per 1k tokens "
            f"(accepted keys: {', '.join(_OUTPUT_COST_KEYS)})."
        )
    if input_cost < 0:
        raise ValueError(f"input cost per 1k tokens must be >= 0, got {input_cost}.")
    if output_cost < 0:
        raise ValueError(f"output cost per 1k tokens must be >= 0, got {output_cost}.")
    if max_output_tokens <= 0:
        raise ValueError(
            f"max output tokens per example must be > 0, got {max_output_tokens}."
        )

    return {
        "input_cost_per_1k_tokens": input_cost,
        "output_cost_per_1k_tokens": output_cost,
        "max_output_tokens_per_example": max_output_tokens,
    }


def _find_float(payload: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    """Find and parse first existing float value by key aliases.

    Args:
        payload: Mapping to inspect.
        keys: Candidate keys in priority order.

    Returns:
        float | None: Parsed float value or ``None`` if not found.
    """
    for key in keys:
        if key not in payload:
            continue
        value = payload[key]
        if isinstance(value, bool):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _find_int(
    payload: Mapping[str, Any],
    keys: tuple[str, ...],
    *,
    default: int,
) -> int:
    """Find and parse first existing integer value by key aliases.

    Args:
        payload: Mapping to inspect.
        keys: Candidate keys in priority order.
        default: Default value used when keys are missing.

    Returns:
        int: Parsed integer value or default.
    """
    for key in keys:
        if key not in payload:
            continue
        value = payload[key]
        if isinstance(value, bool):
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
    return default

