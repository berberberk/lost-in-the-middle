"""Cross-run helpers for baseline vs query-aware prompt comparisons."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_POSITION_REQUIRED_FIELDS = {
    "run_id",
    "provider",
    "model_name",
    "prompt_mode",
    "num_keys",
    "gold_index",
    "accuracy_em",
}
_PROMPT_REQUIRED_FIELDS = {
    "run_id",
    "provider",
    "model_name",
    "prompt_mode",
    "num_keys",
    "accuracy_em",
    "mean_latency_ms",
    "sum_estimated_cost_usd",
}


@dataclass(frozen=True, slots=True)
class PromptComparisonTables:
    """Merged cross-run tables and shared comparison metadata."""

    position_rows: list[dict[str, Any]]
    prompt_rows: list[dict[str, Any]]
    provider: str
    model_name: str
    num_keys_values: list[int]
    baseline_run_ids: list[str]
    query_aware_run_ids: list[str]


def build_prompt_comparison_tables(
    *,
    baseline_position_rows: Iterable[Mapping[str, Any]],
    query_aware_position_rows: Iterable[Mapping[str, Any]],
    baseline_prompt_rows: Iterable[Mapping[str, Any]],
    query_aware_prompt_rows: Iterable[Mapping[str, Any]],
) -> PromptComparisonTables:
    """Build merged tables for a cross-run prompt comparison.

    This helper is intentionally strict: it expects a true like-for-like
    comparison where baseline and query-aware runs share the same provider,
    model, context lengths, and positional grid.
    """
    baseline_position = _normalize_rows(baseline_position_rows)
    query_position = _normalize_rows(query_aware_position_rows)
    baseline_prompt = _normalize_rows(baseline_prompt_rows)
    query_prompt = _normalize_rows(query_aware_prompt_rows)

    _ensure_non_empty(baseline_position, label="baseline position rows")
    _ensure_non_empty(query_position, label="query-aware position rows")
    _ensure_non_empty(baseline_prompt, label="baseline prompt rows")
    _ensure_non_empty(query_prompt, label="query-aware prompt rows")

    _require_fields(baseline_position, required_fields=_POSITION_REQUIRED_FIELDS, label="baseline position rows")
    _require_fields(query_position, required_fields=_POSITION_REQUIRED_FIELDS, label="query-aware position rows")
    _require_fields(baseline_prompt, required_fields=_PROMPT_REQUIRED_FIELDS, label="baseline prompt rows")
    _require_fields(query_prompt, required_fields=_PROMPT_REQUIRED_FIELDS, label="query-aware prompt rows")

    _validate_single_prompt_mode(baseline_position, expected="baseline", label="baseline position rows")
    _validate_single_prompt_mode(query_position, expected="query_aware", label="query-aware position rows")
    _validate_single_prompt_mode(baseline_prompt, expected="baseline", label="baseline prompt rows")
    _validate_single_prompt_mode(query_prompt, expected="query_aware", label="query-aware prompt rows")

    provider = _validate_matching_single_value(
        baseline_prompt,
        query_prompt,
        field="provider",
        mismatch_label="provider",
    )
    model_name = _validate_matching_single_value(
        baseline_prompt,
        query_prompt,
        field="model_name",
        mismatch_label="model",
    )

    baseline_num_keys = _sorted_int_set(baseline_prompt, field="num_keys")
    query_num_keys = _sorted_int_set(query_prompt, field="num_keys")
    if baseline_num_keys != query_num_keys:
        raise ValueError(
            "Prompt comparison requires matching num_keys values, "
            f"got baseline={baseline_num_keys} query_aware={query_num_keys}."
        )

    baseline_position_grid = _position_grid(baseline_position)
    query_position_grid = _position_grid(query_position)
    if baseline_position_grid != query_position_grid:
        raise ValueError(
            "Prompt comparison requires the same position grid for both runs, "
            f"got baseline={sorted(baseline_position_grid)} query_aware={sorted(query_position_grid)}."
        )

    merged_position_rows = sorted(
        [*baseline_position, *query_position],
        key=lambda row: (
            int(row["num_keys"]),
            int(row["gold_index"]),
            str(row["prompt_mode"]),
            str(row["run_id"]),
        ),
    )
    merged_prompt_rows = sorted(
        [*baseline_prompt, *query_prompt],
        key=lambda row: (
            int(row["num_keys"]),
            str(row["prompt_mode"]),
            str(row["run_id"]),
        ),
    )

    return PromptComparisonTables(
        position_rows=merged_position_rows,
        prompt_rows=merged_prompt_rows,
        provider=provider,
        model_name=model_name,
        num_keys_values=baseline_num_keys,
        baseline_run_ids=_sorted_string_set(baseline_position, field="run_id"),
        query_aware_run_ids=_sorted_string_set(query_position, field="run_id"),
    )


def _normalize_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert row mappings to mutable dictionaries."""
    return [dict(row) for row in rows]


def _ensure_non_empty(rows: list[dict[str, Any]], *, label: str) -> None:
    """Fail fast when required input rows are missing."""
    if not rows:
        raise ValueError(f"{label} are empty.")


def _require_fields(
    rows: list[dict[str, Any]],
    *,
    required_fields: set[str],
    label: str,
) -> None:
    """Require a minimum field contract for every row."""
    missing = sorted(field for field in required_fields if any(field not in row for row in rows))
    if missing:
        raise ValueError(f"{label} are missing required fields: {missing}.")


def _validate_single_prompt_mode(
    rows: list[dict[str, Any]],
    *,
    expected: str,
    label: str,
) -> None:
    """Require that all rows use the expected prompt mode."""
    actual_values = _sorted_string_set(rows, field="prompt_mode")
    if actual_values != [expected]:
        raise ValueError(f"{label} must contain only prompt_mode={expected!r}, got {actual_values}.")


def _validate_matching_single_value(
    baseline_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    *,
    field: str,
    mismatch_label: str,
) -> str:
    """Validate that both sides contain the same single field value."""
    baseline_values = _sorted_string_set(baseline_rows, field=field)
    query_values = _sorted_string_set(query_rows, field=field)
    if len(baseline_values) != 1 or len(query_values) != 1 or baseline_values != query_values:
        raise ValueError(
            f"Prompt comparison requires matching {mismatch_label} values, "
            f"got baseline={baseline_values} query_aware={query_values}."
        )
    return baseline_values[0]


def _sorted_string_set(rows: list[dict[str, Any]], *, field: str) -> list[str]:
    """Return sorted unique string values for one field."""
    return sorted({str(row[field]) for row in rows})


def _sorted_int_set(rows: list[dict[str, Any]], *, field: str) -> list[int]:
    """Return sorted unique integer values for one field."""
    return sorted({int(row[field]) for row in rows})


def _position_grid(rows: list[dict[str, Any]]) -> set[tuple[int, int]]:
    """Return the set of ``(num_keys, gold_index)`` pairs covered by rows."""
    return {(int(row["num_keys"]), int(row["gold_index"])) for row in rows}
