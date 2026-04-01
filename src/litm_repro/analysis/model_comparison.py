"""Cross-run helpers for like-for-like model comparisons."""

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
class ModelComparisonTables:
    """Merged cross-run tables and shared comparison metadata."""

    position_rows: list[dict[str, Any]]
    prompt_rows: list[dict[str, Any]]
    prompt_mode: str
    num_keys_values: list[int]
    model_names: list[str]
    providers: list[str]
    run_ids: list[str]


def build_model_comparison_tables(
    *,
    left_position_rows: Iterable[Mapping[str, Any]],
    right_position_rows: Iterable[Mapping[str, Any]],
    left_prompt_rows: Iterable[Mapping[str, Any]],
    right_prompt_rows: Iterable[Mapping[str, Any]],
) -> ModelComparisonTables:
    """Build merged tables for a cross-run model comparison.

    This helper is strict: it expects a like-for-like comparison where both
    runs use the same prompt mode, same context length(s), and same positional
    grid, while differing by model name.
    """
    left_position = _normalize_rows(left_position_rows)
    right_position = _normalize_rows(right_position_rows)
    left_prompt = _normalize_rows(left_prompt_rows)
    right_prompt = _normalize_rows(right_prompt_rows)

    _ensure_non_empty(left_position, label="left position rows")
    _ensure_non_empty(right_position, label="right position rows")
    _ensure_non_empty(left_prompt, label="left prompt rows")
    _ensure_non_empty(right_prompt, label="right prompt rows")

    _require_fields(left_position, required_fields=_POSITION_REQUIRED_FIELDS, label="left position rows")
    _require_fields(right_position, required_fields=_POSITION_REQUIRED_FIELDS, label="right position rows")
    _require_fields(left_prompt, required_fields=_PROMPT_REQUIRED_FIELDS, label="left prompt rows")
    _require_fields(right_prompt, required_fields=_PROMPT_REQUIRED_FIELDS, label="right prompt rows")

    prompt_mode = _validate_matching_single_value(
        left_prompt,
        right_prompt,
        field="prompt_mode",
        mismatch_label="prompt_mode",
    )

    left_num_keys = _sorted_int_set(left_prompt, field="num_keys")
    right_num_keys = _sorted_int_set(right_prompt, field="num_keys")
    if left_num_keys != right_num_keys:
        raise ValueError(
            "Model comparison requires matching num_keys values, "
            f"got left={left_num_keys} right={right_num_keys}."
        )

    left_position_grid = _position_grid(left_position)
    right_position_grid = _position_grid(right_position)
    if left_position_grid != right_position_grid:
        raise ValueError(
            "Model comparison requires the same position grid for both runs, "
            f"got left={sorted(left_position_grid)} right={sorted(right_position_grid)}."
        )

    left_model = _validate_single_value(left_prompt, field="model_name", label="left model")
    right_model = _validate_single_value(right_prompt, field="model_name", label="right model")
    if left_model == right_model:
        raise ValueError(f"Model comparison requires distinct model_name values, got {left_model!r}.")

    merged_position_rows = sorted(
        [*left_position, *right_position],
        key=lambda row: (
            int(row["num_keys"]),
            int(row["gold_index"]),
            str(row["model_name"]),
            str(row["run_id"]),
        ),
    )
    merged_prompt_rows = sorted(
        [*left_prompt, *right_prompt],
        key=lambda row: (
            int(row["num_keys"]),
            str(row["model_name"]),
            str(row["run_id"]),
        ),
    )

    return ModelComparisonTables(
        position_rows=merged_position_rows,
        prompt_rows=merged_prompt_rows,
        prompt_mode=prompt_mode,
        num_keys_values=left_num_keys,
        model_names=sorted([left_model, right_model]),
        providers=sorted({str(row["provider"]) for row in [*left_prompt, *right_prompt]}),
        run_ids=sorted({str(row["run_id"]) for row in [*left_position, *right_position]}),
    )


def _normalize_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def _ensure_non_empty(rows: list[dict[str, Any]], *, label: str) -> None:
    if not rows:
        raise ValueError(f"{label} are empty.")


def _require_fields(
    rows: list[dict[str, Any]],
    *,
    required_fields: set[str],
    label: str,
) -> None:
    missing = sorted(field for field in required_fields if any(field not in row for row in rows))
    if missing:
        raise ValueError(f"{label} are missing required fields: {missing}.")


def _validate_matching_single_value(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    *,
    field: str,
    mismatch_label: str,
) -> str:
    left_values = _sorted_string_set(left_rows, field=field)
    right_values = _sorted_string_set(right_rows, field=field)
    if len(left_values) != 1 or len(right_values) != 1 or left_values != right_values:
        raise ValueError(
            f"Model comparison requires matching {mismatch_label} values, "
            f"got left={left_values} right={right_values}."
        )
    return left_values[0]


def _validate_single_value(rows: list[dict[str, Any]], *, field: str, label: str) -> str:
    values = _sorted_string_set(rows, field=field)
    if len(values) != 1:
        raise ValueError(f"Model comparison requires a single {label}, got {values}.")
    return values[0]


def _sorted_string_set(rows: list[dict[str, Any]], *, field: str) -> list[str]:
    return sorted({str(row[field]) for row in rows})


def _sorted_int_set(rows: list[dict[str, Any]], *, field: str) -> list[int]:
    return sorted({int(row[field]) for row in rows})


def _position_grid(rows: list[dict[str, Any]]) -> set[tuple[int, int]]:
    return {(int(row["num_keys"]), int(row["gold_index"])) for row in rows}
