"""Tests for deterministic local provider stub backend."""

from __future__ import annotations

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.prompts import PromptMode, build_prompt
from litm_repro.providers.base import ProviderSettings
from litm_repro.providers.local_model import LocalModelClient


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


def test_local_model_returns_gold_value_for_baseline_prompt() -> None:
    example = _build_example(num_keys=5, gold_index=2, prefix="base")
    prompt = build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")
    client = LocalModelClient()

    result = client.generate(prompt, ProviderSettings(model="local/qwen3-3b"))

    assert result.status == "ok"
    assert result.text == example.value
    assert result.error is None
    assert result.provider_http_status == 200
    assert result.usage is not None
    assert result.usage.estimated is True
    assert result.usage.total_tokens is not None
    assert result.usage.total_tokens >= 1


def test_local_model_returns_gold_value_for_query_aware_prompt() -> None:
    example = _build_example(num_keys=6, gold_index=4, prefix="qa")
    prompt = build_prompt(example, mode=PromptMode.QUERY_AWARE, template_version="kv_query_aware_v1")
    client = LocalModelClient()

    result = client.generate(prompt, ProviderSettings(model="local/qwen3-3b"))

    assert result.status == "ok"
    assert result.text == example.value


def test_local_model_returns_provider_error_for_unparseable_prompt() -> None:
    client = LocalModelClient()
    result = client.generate("This is not a KV retrieval prompt.", ProviderSettings(model="local/qwen3-3b"))

    assert result.status == "provider_error"
    assert result.text is None
    assert result.error is not None
    assert "parse" in result.error.lower()


def test_local_model_supports_forced_wrong_value_mode() -> None:
    example = _build_example(num_keys=4, gold_index=1, prefix="wrong")
    prompt = build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")
    client = LocalModelClient()
    settings = ProviderSettings(
        model="local/qwen3-3b",
        metadata={"stub_mode": "wrong_value"},
    )

    first = client.generate(prompt, settings)
    second = client.generate(prompt, settings)

    assert first.status == "ok"
    assert first.text is not None
    assert first.text != example.value
    assert first.text == second.text


def test_local_model_supports_forced_provider_error_mode() -> None:
    example = _build_example(num_keys=4, gold_index=1, prefix="fail")
    prompt = build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")
    client = LocalModelClient()
    settings = ProviderSettings(
        model="local/qwen3-3b",
        metadata={"stub_mode": "provider_error"},
    )

    result = client.generate(prompt, settings)
    assert result.status == "provider_error"
    assert result.text is None
    assert result.error is not None


def test_local_model_supports_provider_error_once_mode() -> None:
    example = _build_example(num_keys=4, gold_index=1, prefix="retry")
    prompt = build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")
    client = LocalModelClient()
    settings = ProviderSettings(
        model="local/qwen3-3b",
        metadata={"stub_mode": "provider_error_once"},
    )

    first = client.generate(prompt, settings)
    second = client.generate(prompt, settings)

    assert first.status == "provider_error"
    assert second.status == "ok"
    assert second.text == example.value
