"""Aggregation helpers for scored KV prediction artifacts."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from litm_repro.metrics import (
    classify_failure,
    compute_parse_success,
    exact_match,
    normalized_exact_match,
)

_ERROR_FAILURE_CATEGORIES = {
    "provider_error",
    "parser_error",
    "empty_response",
    "truncated_response",
    "multiple_candidates",
}

_POSITION_GROUP_FIELDS = (
    "run_id",
    "provider",
    "model_name",
    "prompt_mode",
    "num_keys",
    "gold_index",
)
_PROMPT_GROUP_FIELDS = (
    "run_id",
    "provider",
    "model_name",
    "prompt_mode",
    "num_keys",
)


@dataclass(frozen=True, slots=True)
class AggregationTables:
    """Bundled aggregation outputs for scored records.

    Attributes:
        position_rows: Position-slice table rows.
        prompt_rows: Prompt/length-slice table rows.
        run_rows: Run-level summary rows.
    """

    position_rows: list[dict[str, Any]]
    prompt_rows: list[dict[str, Any]]
    run_rows: list[dict[str, Any]]


def aggregate_all(scored_records: Iterable[Mapping[str, Any]]) -> AggregationTables:
    """Aggregate scored records into all standard tables.

    Args:
        scored_records: Iterable of scored prediction records.

    Returns:
        AggregationTables: Position, prompt-slice, and run summary tables.
    """
    normalized = [_normalize_scored_record(record) for record in scored_records]
    return AggregationTables(
        position_rows=aggregate_position_slices(normalized),
        prompt_rows=aggregate_prompt_slices(normalized),
        run_rows=aggregate_run_summaries(normalized),
    )


def aggregate_position_slices(scored_records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate scored records by position slice.

    Each row is grouped by ``(run_id, provider, model_name, prompt_mode, num_keys, gold_index)``
    and includes accuracy, latency, token, cost, parse success, and error-rate metrics.

    Args:
        scored_records: Iterable of scored prediction records.

    Returns:
        list[dict[str, Any]]: Deterministically sorted position rows.
    """
    normalized = [_normalize_scored_record(record) for record in scored_records]
    grouped = _group_records(normalized, _POSITION_GROUP_FIELDS)

    rows: list[dict[str, Any]] = []
    for key, group_records in grouped.items():
        row = _aggregate_metric_fields(group_records)
        row.update(dict(zip(_POSITION_GROUP_FIELDS, key, strict=True)))
        rows.append(row)

    return sorted(
        rows,
        key=lambda row: (
            str(row["run_id"]),
            str(row["provider"]),
            str(row["model_name"]),
            str(row["prompt_mode"]),
            int(row["num_keys"]),
            int(row["gold_index"]),
        ),
    )


def compute_edge_middle_metrics(position_rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute edge-versus-middle gap metrics from position rows.

    Edge positions are defined as the minimum and maximum available position indices.
    Middle positions include all non-edge indices. If no non-edge indices are present,
    the median available position is used as a middle fallback.

    Args:
        position_rows: Position-level rows with at least group fields plus
            ``gold_index`` and ``accuracy_em``.

    Returns:
        list[dict[str, Any]]: Gap metric rows grouped by
            ``(run_id, provider, model_name, prompt_mode, num_keys)``.
    """
    grouped: dict[tuple[str, str, str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in position_rows:
        key = (
            _as_str(row.get("run_id"), default="unknown_run"),
            _as_str(row.get("provider"), default="unknown_provider"),
            _as_str(row.get("model_name"), default="unknown_model"),
            _as_str(row.get("prompt_mode"), default="unknown_prompt"),
            _as_int(row.get("num_keys"), default=-1),
        )
        grouped[key].append(row)

    output: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        run_id, provider, model_name, prompt_mode, num_keys = key
        pairs = sorted(
            (_as_int(row.get("gold_index"), default=-1), _as_float(row.get("accuracy_em"), default=0.0))
            for row in rows
        )
        if not pairs:
            continue

        positions = [position for position, _ in pairs]
        accuracy_by_position = {position: accuracy for position, accuracy in pairs}

        first_position = positions[0]
        last_position = positions[-1]
        edge_positions = [first_position] if first_position == last_position else [first_position, last_position]

        middle_positions = [position for position in positions if position not in {first_position, last_position}]
        if not middle_positions:
            middle_positions = [positions[len(positions) // 2]]

        edge_mean_accuracy = _mean(accuracy_by_position[position] for position in edge_positions)
        middle_mean_accuracy = _mean(accuracy_by_position[position] for position in middle_positions)
        all_accuracies = list(accuracy_by_position.values())
        best_minus_worst_gap = max(all_accuracies) - min(all_accuracies)

        output.append(
            {
                "run_id": run_id,
                "provider": provider,
                "model_name": model_name,
                "prompt_mode": prompt_mode,
                "num_keys": num_keys,
                "n_positions": len(positions),
                "edge_positions": edge_positions,
                "middle_positions": middle_positions,
                "edge_mean_accuracy": edge_mean_accuracy,
                "middle_mean_accuracy": middle_mean_accuracy,
                "edge_minus_middle_gap": edge_mean_accuracy - middle_mean_accuracy,
                "best_minus_worst_gap": best_minus_worst_gap,
            }
        )

    return sorted(
        output,
        key=lambda row: (
            str(row["run_id"]),
            str(row["provider"]),
            str(row["model_name"]),
            str(row["prompt_mode"]),
            int(row["num_keys"]),
        ),
    )


def aggregate_prompt_slices(scored_records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate scored records by prompt/length slice and attach gap metrics.

    Rows are grouped by ``(run_id, provider, model_name, prompt_mode, num_keys)``.

    Args:
        scored_records: Iterable of scored prediction records.

    Returns:
        list[dict[str, Any]]: Deterministically sorted prompt-slice rows.
    """
    normalized = [_normalize_scored_record(record) for record in scored_records]
    grouped = _group_records(normalized, _PROMPT_GROUP_FIELDS)

    rows: list[dict[str, Any]] = []
    for key, group_records in grouped.items():
        row = _aggregate_metric_fields(group_records)
        row.update(dict(zip(_PROMPT_GROUP_FIELDS, key, strict=True)))
        rows.append(row)

    position_rows = aggregate_position_slices(normalized)
    gap_rows = compute_edge_middle_metrics(position_rows)
    gap_by_key = {
        (
            row["run_id"],
            row["provider"],
            row["model_name"],
            row["prompt_mode"],
            row["num_keys"],
        ): row
        for row in gap_rows
    }

    merged: list[dict[str, Any]] = []
    for row in rows:
        key = (
            row["run_id"],
            row["provider"],
            row["model_name"],
            row["prompt_mode"],
            row["num_keys"],
        )
        gap = gap_by_key.get(key)
        if gap is not None:
            row = dict(row)
            row.update(
                {
                    "n_positions": gap["n_positions"],
                    "edge_positions": gap["edge_positions"],
                    "middle_positions": gap["middle_positions"],
                    "edge_mean_accuracy": gap["edge_mean_accuracy"],
                    "middle_mean_accuracy": gap["middle_mean_accuracy"],
                    "edge_minus_middle_gap": gap["edge_minus_middle_gap"],
                    "best_minus_worst_gap": gap["best_minus_worst_gap"],
                }
            )
        merged.append(row)

    return sorted(
        merged,
        key=lambda row: (
            str(row["run_id"]),
            str(row["provider"]),
            str(row["model_name"]),
            str(row["prompt_mode"]),
            int(row["num_keys"]),
        ),
    )


def aggregate_run_summaries(scored_records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate scored records to run-level summary rows.

    Args:
        scored_records: Iterable of scored prediction records.

    Returns:
        list[dict[str, Any]]: Deterministically sorted run summary rows.
    """
    normalized = [_normalize_scored_record(record) for record in scored_records]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in normalized:
        grouped[record["run_id"]].append(record)

    rows: list[dict[str, Any]] = []
    for run_id, group_records in grouped.items():
        metrics = _aggregate_metric_fields(group_records)
        providers = sorted({record["provider"] for record in group_records})
        model_names = sorted({record["model_name"] for record in group_records})
        prompt_modes = sorted({record["prompt_mode"] for record in group_records})
        num_keys_values = sorted({record["num_keys"] for record in group_records})

        row = {
            "run_id": run_id,
            "provider": _single_or_mixed(providers),
            "model_name": _single_or_mixed(model_names),
            "prompt_mode": _single_or_mixed(prompt_modes),
            "num_keys": _single_or_mixed([str(value) for value in num_keys_values]),
        }
        row.update(metrics)
        rows.append(row)

    return sorted(rows, key=lambda row: str(row["run_id"]))


def _normalize_scored_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one scored record into typed fields used by aggregation.

    Args:
        record: Raw scored record payload.

    Returns:
        dict[str, Any]: Typed and normalized record.
    """
    status = _as_str(record.get("status"), default="ok")
    parsed_prediction = _optional_str(record.get("parsed_prediction"))
    gold_value = _optional_str(record.get("gold_value"))
    parser_notes = _normalize_notes(record.get("parser_notes"))

    parse_success = _as_bool(
        record.get("parse_success"),
        default=compute_parse_success(
            parsed_prediction=parsed_prediction,
            status=status,
            parser_notes=parser_notes,
        ),
    )
    exact = _as_bool(
        record.get("is_exact_match"),
        default=exact_match(parsed_prediction, gold_value),
    )
    normalized_exact = _as_bool(
        record.get("is_normalized_exact_match"),
        default=normalized_exact_match(parsed_prediction, gold_value),
    )

    failure_category = _as_str(
        record.get("failure_category"),
        default=classify_failure(
            status=status,
            parse_success=parse_success,
            parser_notes=parser_notes,
            parsed_prediction=parsed_prediction,
            gold_value=gold_value,
        ),
    )

    usage = record.get("usage")
    usage_payload = usage if isinstance(usage, Mapping) else {}
    input_tokens = _optional_int(usage_payload.get("input_tokens"))
    output_tokens = _optional_int(usage_payload.get("output_tokens"))
    total_tokens = _optional_int(usage_payload.get("total_tokens"))
    cost_usd = _extract_cost_usd(usage_payload)

    return {
        "run_id": _as_str(record.get("run_id"), default="unknown_run"),
        "provider": _as_str(record.get("provider"), default="unknown_provider"),
        "model_name": _as_str(record.get("model_name"), default="unknown_model"),
        "prompt_mode": _as_str(record.get("prompt_mode"), default="unknown_prompt"),
        "num_keys": _as_int(record.get("num_keys"), default=-1),
        "gold_index": _as_int(record.get("gold_index"), default=-1),
        "is_exact_match": exact,
        "is_normalized_exact_match": normalized_exact,
        "parse_success": parse_success,
        "failure_category": failure_category,
        "is_provider_failure": failure_category == "provider_error",
        "latency_ms": _optional_float(record.get("latency_ms")),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
    }


def _group_records(
    records: Iterable[dict[str, Any]],
    fields: tuple[str, ...],
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    """Group normalized records by selected fields.

    Args:
        records: Normalized records.
        fields: Grouping field names.

    Returns:
        dict[tuple[Any, ...], list[dict[str, Any]]]: Grouped records.
    """
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = tuple(record[field] for field in fields)
        grouped[key].append(record)
    return grouped


def _aggregate_metric_fields(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metric fields for a normalized record group.

    Args:
        records: Record group.

    Returns:
        dict[str, Any]: Aggregated metric values.
    """
    n_examples = len(records)
    provider_failures = sum(1 for record in records if record["is_provider_failure"])
    provider_successes = max(0, n_examples - provider_failures)
    exact_matches = sum(1 for record in records if record["is_exact_match"])
    normalized_matches = sum(1 for record in records if record["is_normalized_exact_match"])
    parse_successes = sum(1 for record in records if record["parse_success"])
    error_count = sum(1 for record in records if record["failure_category"] in _ERROR_FAILURE_CATEGORIES)

    latencies = [record["latency_ms"] for record in records if record["latency_ms"] is not None]
    input_tokens = [record["input_tokens"] for record in records if record["input_tokens"] is not None]
    output_tokens = [record["output_tokens"] for record in records if record["output_tokens"] is not None]
    total_tokens = [record["total_tokens"] for record in records if record["total_tokens"] is not None]
    costs = [record["cost_usd"] for record in records if record["cost_usd"] is not None]

    return {
        "n_examples": n_examples,
        "n_provider_successes": provider_successes,
        "n_provider_failures": provider_failures,
        "provider_success_rate": _safe_rate(provider_successes, n_examples),
        "accuracy_em": _safe_rate(exact_matches, provider_successes),
        "accuracy_em_all_examples": _safe_rate(exact_matches, n_examples),
        "accuracy_normalized_em": _safe_rate(normalized_matches, provider_successes),
        "accuracy_normalized_em_all_examples": _safe_rate(normalized_matches, n_examples),
        "parse_success_rate": _safe_rate(parse_successes, provider_successes),
        "parse_success_rate_all_examples": _safe_rate(parse_successes, n_examples),
        "error_rate": _safe_rate(error_count, n_examples),
        "mean_latency_ms": _mean(latencies),
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "mean_input_tokens": _mean(input_tokens),
        "mean_output_tokens": _mean(output_tokens),
        "sum_total_tokens": float(sum(total_tokens)),
        "sum_estimated_cost_usd": float(sum(costs)),
    }


def _extract_cost_usd(usage_payload: Mapping[str, Any]) -> float | None:
    """Extract cost value from usage payload.

    Args:
        usage_payload: Usage mapping payload.

    Returns:
        float | None: Parsed cost value, if present.
    """
    if "cost_usd" in usage_payload:
        return _optional_float(usage_payload.get("cost_usd"))
    if "estimated_cost_usd" in usage_payload:
        return _optional_float(usage_payload.get("estimated_cost_usd"))
    return None


def _normalize_notes(raw_notes: Any) -> list[str]:
    """Normalize parser notes to a lowercase string list.

    Args:
        raw_notes: Raw parser notes payload.

    Returns:
        list[str]: Normalized note list.
    """
    if raw_notes is None:
        return []
    if isinstance(raw_notes, str):
        note = raw_notes.strip().lower()
        return [note] if note else []
    if not isinstance(raw_notes, Iterable):
        return []

    notes: list[str] = []
    for value in raw_notes:
        if not isinstance(value, str):
            continue
        note = value.strip().lower()
        if note:
            notes.append(note)
    return notes


def _single_or_mixed(values: list[str]) -> str:
    """Return single value or ``mixed`` label.

    Args:
        values: Sorted unique values.

    Returns:
        str: Single value when unique, otherwise ``mixed``.
    """
    if not values:
        return "unknown"
    if len(values) == 1:
        return values[0]
    return "mixed"


def _safe_rate(numerator: int, denominator: int) -> float:
    """Compute safe ratio with zero-denominator guard.

    Args:
        numerator: Numerator value.
        denominator: Denominator value.

    Returns:
        float: Ratio value or ``0.0`` when denominator is zero.
    """
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _mean(values: Iterable[float | int]) -> float:
    """Compute arithmetic mean with empty-sequence guard.

    Args:
        values: Numeric values.

    Returns:
        float: Mean value or ``0.0`` when input is empty.
    """
    sequence = [float(value) for value in values]
    if not sequence:
        return 0.0
    return sum(sequence) / len(sequence)


def _percentile(values: Iterable[float | int], quantile: float) -> float:
    """Compute linear-interpolated percentile for numeric values.

    Args:
        values: Numeric values.
        quantile: Percentile in ``[0, 1]``.

    Returns:
        float: Percentile value or ``0.0`` when input is empty.
    """
    sequence = sorted(float(value) for value in values)
    if not sequence:
        return 0.0
    if len(sequence) == 1:
        return sequence[0]

    q = min(max(float(quantile), 0.0), 1.0)
    position = (len(sequence) - 1) * q
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sequence[lower_index]
    lower_value = sequence[lower_index]
    upper_value = sequence[upper_index]
    weight = position - lower_index
    return lower_value + (upper_value - lower_value) * weight


def _as_bool(value: Any, *, default: bool) -> bool:
    """Convert value to bool with fallback.

    Args:
        value: Input value.
        default: Default value when input is null.

    Returns:
        bool: Converted boolean value.
    """
    if value is None:
        return default
    return bool(value)


def _as_int(value: Any, *, default: int) -> int:
    """Convert value to integer with fallback.

    Args:
        value: Input value.
        default: Default fallback.

    Returns:
        int: Converted integer.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _optional_int(value: Any) -> int | None:
    """Convert value to optional integer.

    Args:
        value: Input value.

    Returns:
        int | None: Parsed integer or ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any, *, default: float) -> float:
    """Convert value to float with fallback.

    Args:
        value: Input value.
        default: Default fallback.

    Returns:
        float: Converted float.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _optional_float(value: Any) -> float | None:
    """Convert value to optional float.

    Args:
        value: Input value.

    Returns:
        float | None: Converted float or ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any, *, default: str) -> str:
    """Convert value to string with fallback.

    Args:
        value: Input value.
        default: Default fallback.

    Returns:
        str: Converted string.
    """
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)


def _optional_str(value: Any) -> str | None:
    """Convert value to optional string.

    Args:
        value: Input value.

    Returns:
        str | None: Converted string or ``None``.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)
