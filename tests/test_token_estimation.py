"""Tests for token and cost estimation helpers."""

from __future__ import annotations

import pytest

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.prompts import PromptMode, build_prompt
from litm_repro.token_estimation import estimate_run_budget, estimate_tokens_from_text


def _build_example(num_keys: int, gold_index: int, prefix: str) -> CanonicalKvExample:
    ordered_pairs = [(f"{prefix}_k{index}", f"{prefix}_v{index}") for index in range(num_keys)]
    key, value = ordered_pairs[gold_index]
    return build_canonical_example(
        {
            "ordered_kv_records": ordered_pairs,
            "key": key,
            "value": value,
        },
        source="generated",
        metadata={"generator": "test"},
    )


def test_estimate_tokens_from_text_uses_chars_divided_by_four_heuristic() -> None:
    assert estimate_tokens_from_text("") == 0
    assert estimate_tokens_from_text("abcd") == 1
    assert estimate_tokens_from_text("abcde") == 2
    assert estimate_tokens_from_text("abcdefghi") == 3


def test_estimate_run_budget_returns_pre_run_estimate_payload() -> None:
    subset = [
        _build_example(num_keys=4, gold_index=1, prefix="ex1"),
        _build_example(num_keys=4, gold_index=2, prefix="ex2"),
    ]
    provider_pricing = {
        "input_cost_per_1k_tokens": 0.25,
        "output_cost_per_1k_tokens": 0.50,
        "max_output_tokens_per_example": 8,
    }

    result = estimate_run_budget(
        subset=subset,
        prompt_mode=PromptMode.BASELINE,
        provider_pricing=provider_pricing,
    )

    expected_input_tokens = sum(
        estimate_tokens_from_text(
            build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")
        )
        for example in subset
    )
    expected_output_tokens = len(subset) * 8
    expected_total_tokens = expected_input_tokens + expected_output_tokens
    expected_input_cost = expected_input_tokens / 1000.0 * 0.25
    expected_output_cost = expected_output_tokens / 1000.0 * 0.50

    assert result["estimated_usage"] is True
    assert result["n_examples"] == 2
    assert result["prompt_mode"] == "baseline"
    assert result["template_version"] == "kv_baseline_v1"
    assert result["input_tokens_estimated"] == expected_input_tokens
    assert result["output_tokens_estimated"] == expected_output_tokens
    assert result["total_tokens_estimated"] == expected_total_tokens
    assert result["estimated_input_cost_usd"] == pytest.approx(expected_input_cost)
    assert result["estimated_output_cost_usd"] == pytest.approx(expected_output_cost)
    assert result["estimated_total_cost_usd"] == pytest.approx(expected_input_cost + expected_output_cost)


def test_estimate_run_budget_query_aware_changes_prompt_input_estimate() -> None:
    subset = [_build_example(num_keys=5, gold_index=2, prefix="single")]
    pricing = {
        "input_cost_per_1k_tokens": 0.2,
        "output_cost_per_1k_tokens": 0.4,
    }

    baseline = estimate_run_budget(
        subset=subset,
        prompt_mode=PromptMode.BASELINE,
        provider_pricing=pricing,
    )
    query_aware = estimate_run_budget(
        subset=subset,
        prompt_mode=PromptMode.QUERY_AWARE,
        provider_pricing=pricing,
    )

    assert baseline["prompt_mode"] == "baseline"
    assert query_aware["prompt_mode"] == "query_aware"
    assert query_aware["input_tokens_estimated"] != baseline["input_tokens_estimated"]
    assert query_aware["template_version"] == "kv_query_aware_v1"


def test_estimate_run_budget_accepts_pricing_key_aliases() -> None:
    subset = [_build_example(num_keys=3, gold_index=1, prefix="alias")]
    pricing = {
        "input_usd_per_1k_tokens": 0.15,
        "output_usd_per_1k_tokens": 0.3,
        "max_output_tokens": 4,
        "template_version": "kv_baseline_v1",
    }
    result = estimate_run_budget(subset=subset, prompt_mode="baseline", provider_pricing=pricing)

    assert result["input_cost_per_1k_tokens"] == 0.15
    assert result["output_cost_per_1k_tokens"] == 0.3
    assert result["max_output_tokens_per_example"] == 4
    assert result["template_version"] == "kv_baseline_v1"


def test_estimate_run_budget_rejects_invalid_inputs() -> None:
    subset = [_build_example(num_keys=3, gold_index=1, prefix="bad")]

    with pytest.raises(ValueError):
        estimate_run_budget(
            subset=[],
            prompt_mode="baseline",
            provider_pricing={
                "input_cost_per_1k_tokens": 0.2,
                "output_cost_per_1k_tokens": 0.4,
            },
        )

    with pytest.raises(ValueError):
        estimate_run_budget(
            subset=subset,
            prompt_mode="baseline",
            provider_pricing={
                "input_cost_per_1k_tokens": -0.1,
                "output_cost_per_1k_tokens": 0.4,
            },
        )

    with pytest.raises(ValueError):
        estimate_run_budget(
            subset=subset,
            prompt_mode="baseline",
            provider_pricing={
                "input_cost_per_1k_tokens": 0.2,
                "output_cost_per_1k_tokens": 0.4,
                "max_output_tokens_per_example": 0,
            },
        )

    with pytest.raises(ValueError):
        estimate_run_budget(
            subset=subset,
            prompt_mode="baseline",
            provider_pricing={"output_cost_per_1k_tokens": 0.4},
        )
