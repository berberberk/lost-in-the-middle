"""Prompt rendering utilities for KV retrieval experiments.

This module centralizes prompt construction so that prompt text generation
is deterministic, versioned, and testable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from litm_repro.data.kv_schema import CanonicalKvExample
from litm_repro.hashing import sha256_text


class PromptMode(str, Enum):
    """Supported prompt regimes for KV retrieval."""

    BASELINE = "baseline"
    QUERY_AWARE = "query_aware"

    @classmethod
    def from_value(cls, value: PromptMode | str) -> PromptMode:
        """Normalize raw prompt mode input.

        Args:
            value: Prompt mode value as enum or string.

        Returns:
            PromptMode: Normalized prompt mode.

        Raises:
            ValueError: If input mode is not supported.
        """
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value))
        except ValueError as exc:
            supported_values = ", ".join(member.value for member in cls)
            raise ValueError(f"Unsupported prompt mode: {value!r}. Supported values: {supported_values}.") from exc


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """Versioned prompt template descriptor.

    Attributes:
        template_name: Human-readable template identifier.
        template_version: Stable template version tag.
        mode: Prompt regime this template belongs to.
    """

    template_name: str
    template_version: str
    mode: PromptMode

    def render(self, example: CanonicalKvExample | Mapping[str, Any]) -> str:
        """Render template text for a canonical KV example.

        Args:
            example: Canonical example object or mapping convertible to it.

        Returns:
            str: Prompt text to send to a model.
        """
        return build_prompt(example, mode=self.mode, template_version=self.template_version)


_SUPPORTED_TEMPLATE_VERSIONS: dict[PromptMode, set[str]] = {
    PromptMode.BASELINE: {"kv_baseline_v1"},
    PromptMode.QUERY_AWARE: {"kv_query_aware_v1"},
}


def _normalize_example(example: CanonicalKvExample | Mapping[str, Any]) -> CanonicalKvExample:
    """Validate and normalize prompt input example.

    Args:
        example: Canonical example object or mapping form.

    Returns:
        CanonicalKvExample: Normalized canonical example.
    """
    if isinstance(example, CanonicalKvExample):
        return example
    return CanonicalKvExample.model_validate(example)


def _validate_template_version(mode: PromptMode, template_version: str) -> None:
    """Validate template version for a given prompt mode.

    Args:
        mode: Prompt mode the template should belong to.
        template_version: Template version identifier.

    Raises:
        ValueError: If version is not supported for the mode.
    """
    supported_versions = _SUPPORTED_TEMPLATE_VERSIONS[mode]
    if template_version not in supported_versions:
        expected = ", ".join(sorted(supported_versions))
        raise ValueError(
            f"Unsupported template_version={template_version!r} for mode={mode.value!r}. "
            f"Expected one of: {expected}."
        )


def serialize_pairs_for_prompt(example: CanonicalKvExample | Mapping[str, Any]) -> str:
    """Serialize ordered KV pairs into deterministic JSON text.

    Args:
        example: Canonical example object or mapping form.

    Returns:
        str: JSON string with key-value records in original order.

    Raises:
        ValueError: If duplicate keys are encountered while serializing.
    """
    normalized_example = _normalize_example(example)
    ordered_payload: dict[str, str] = {}
    for pair in normalized_example.pairs:
        if pair.key in ordered_payload:
            raise ValueError(
                f"Duplicate key {pair.key!r} encountered in example_id={normalized_example.example_id!r}."
            )
        ordered_payload[pair.key] = pair.value
    return json.dumps(ordered_payload, ensure_ascii=True, indent=2, sort_keys=False)


def _render_baseline_prompt(example: CanonicalKvExample, serialized_pairs: str) -> str:
    """Render baseline prompt text.

    Args:
        example: Canonical KV example.
        serialized_pairs: Deterministic JSON string of KV pairs.

    Returns:
        str: Baseline prompt text.
    """
    return (
        "You are given a JSON object containing key-value pairs.\n"
        "Return the value associated with the specified key.\n"
        "Return only the value string and nothing else.\n\n"
        "JSON:\n"
        f"{serialized_pairs}\n\n"
        "Target key:\n"
        f"{example.key}"
    )


def _render_query_aware_prompt(example: CanonicalKvExample, serialized_pairs: str) -> str:
    """Render query-aware prompt text.

    Args:
        example: Canonical KV example.
        serialized_pairs: Deterministic JSON string of KV pairs.

    Returns:
        str: Query-aware prompt text.
    """
    return (
        f"Find the value associated with this key: {example.key}\n"
        "Return only the value string and nothing else.\n\n"
        "JSON:\n"
        f"{serialized_pairs}\n\n"
        f"Again, return the value associated with this key: {example.key}"
    )


def build_prompt(
    example: CanonicalKvExample | Mapping[str, Any],
    mode: PromptMode | str,
    template_version: str,
) -> str:
    """Build prompt text for a KV retrieval example.

    Args:
        example: Canonical example object or mapping form.
        mode: Prompt mode as enum or string.
        template_version: Version identifier for the selected mode.

    Returns:
        str: Rendered prompt.

    Raises:
        ValueError: If prompt mode or template version is unsupported.
    """
    resolved_mode = PromptMode.from_value(mode)
    _validate_template_version(resolved_mode, template_version)
    normalized_example = _normalize_example(example)
    serialized_pairs = serialize_pairs_for_prompt(normalized_example)

    if resolved_mode is PromptMode.BASELINE:
        return _render_baseline_prompt(normalized_example, serialized_pairs)
    return _render_query_aware_prompt(normalized_example, serialized_pairs)


def compute_prompt_hash(prompt_text: str) -> str:
    """Compute deterministic hash for prompt text.

    Args:
        prompt_text: Prompt text payload.

    Returns:
        str: SHA-256 hex digest.
    """
    return sha256_text(prompt_text)


def estimate_prompt_stats(prompt_text: str) -> dict[str, int]:
    """Estimate prompt size metrics using lightweight heuristics.

    Args:
        prompt_text: Prompt text payload.

    Returns:
        dict[str, int]: Prompt stats with character, line, and token estimates.
    """
    char_count = len(prompt_text)
    line_count = prompt_text.count("\n") + 1 if prompt_text else 0
    approx_token_count = math.ceil(char_count / 4) if char_count > 0 else 0
    return {
        "char_count": char_count,
        "line_count": line_count,
        "approx_token_count": approx_token_count,
    }

