"""Tests for prompt rendering and prompt metadata helpers."""

from __future__ import annotations

import json
import re

import pytest

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.prompts import (
    PromptMode,
    PromptTemplate,
    build_prompt,
    compute_prompt_hash,
    estimate_prompt_stats,
    serialize_pairs_for_prompt,
)


def _build_example() -> CanonicalKvExample:
    return build_canonical_example(
        {
            "ordered_kv_records": [
                ("k0", "v0"),
                ("k1", "v1"),
                ("k2", "v2"),
                ("k3", "v3"),
            ],
            "key": "k2",
            "value": "v2",
        },
        source="generated",
        metadata={"generator": "test"},
    )


def test_serialize_pairs_for_prompt_is_deterministic() -> None:
    example = _build_example()

    first = serialize_pairs_for_prompt(example)
    second = serialize_pairs_for_prompt(example)

    assert first == second
    payload = json.loads(first)
    assert list(payload.keys()) == ["k0", "k1", "k2", "k3"]
    assert payload["k2"] == "v2"


def test_build_prompt_baseline_contains_expected_sections() -> None:
    example = _build_example()
    prompt = build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")

    assert "You are given a JSON object containing key-value pairs." in prompt
    assert "Return only the value string and nothing else." in prompt
    assert "\nJSON:\n" in prompt
    assert "\nTarget key:\n" in prompt
    assert "Again, return the value associated with this key" not in prompt
    assert prompt.endswith(example.key)


def test_build_prompt_query_aware_mentions_target_before_and_after_json() -> None:
    example = _build_example()
    prompt = build_prompt(example, mode=PromptMode.QUERY_AWARE, template_version="kv_query_aware_v1")

    first_mention = f"Find the value associated with this key: {example.key}"
    second_mention = f"Again, return the value associated with this key: {example.key}"
    json_anchor = "\nJSON:\n"

    assert first_mention in prompt
    assert second_mention in prompt
    assert prompt.index(first_mention) < prompt.index(json_anchor) < prompt.index(second_mention)
    assert "Return only the value string and nothing else." in prompt


def test_build_prompt_accepts_string_mode_and_rejects_invalid_template_version() -> None:
    example = _build_example()

    prompt_from_enum = build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")
    prompt_from_string = build_prompt(example, mode="baseline", template_version="kv_baseline_v1")
    assert prompt_from_enum == prompt_from_string

    with pytest.raises(ValueError):
        build_prompt(example, mode="baseline", template_version="unknown_template")


def test_prompt_template_render_matches_build_prompt() -> None:
    example = _build_example()
    template = PromptTemplate(
        template_name="kv_baseline_v1",
        template_version="kv_baseline_v1",
        mode=PromptMode.BASELINE,
    )

    rendered = template.render(example)
    built = build_prompt(example, mode=PromptMode.BASELINE, template_version="kv_baseline_v1")
    assert rendered == built


def test_compute_prompt_hash_is_stable_and_hex() -> None:
    text = "example prompt"

    first = compute_prompt_hash(text)
    second = compute_prompt_hash(text)
    third = compute_prompt_hash(text + "!")

    assert first == second
    assert first != third
    assert re.fullmatch(r"[0-9a-f]{64}", first)


def test_estimate_prompt_stats_reports_expected_fields() -> None:
    stats = estimate_prompt_stats("abcd\nefgh")

    assert stats["char_count"] == 9
    assert stats["line_count"] == 2
    assert stats["approx_token_count"] == 3
