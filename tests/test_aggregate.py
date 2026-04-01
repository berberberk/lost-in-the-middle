"""Tests for aggregation helpers over scored KV prediction records."""

from __future__ import annotations

import pytest

from litm_repro.analysis.aggregate import (
    aggregate_position_slices,
    aggregate_prompt_slices,
    aggregate_run_summaries,
    compute_edge_middle_metrics,
)


def _build_scored_record(
    *,
    run_id: str,
    prompt_mode: str,
    num_keys: int,
    gold_index: int,
    is_exact_match: bool,
    is_normalized_exact_match: bool,
    parse_success: bool,
    failure_category: str,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
) -> dict[str, object]:
    total_tokens = input_tokens + output_tokens
    return {
        "run_id": run_id,
        "provider": "openrouter",
        "model_name": "test/model",
        "prompt_mode": prompt_mode,
        "num_keys": num_keys,
        "gold_index": gold_index,
        "is_exact_match": is_exact_match,
        "is_normalized_exact_match": is_normalized_exact_match,
        "parse_success": parse_success,
        "failure_category": failure_category,
        "latency_ms": latency_ms,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
        },
    }


def test_aggregate_position_slices_computes_required_metrics() -> None:
    records = [
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=0,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=100.0,
            input_tokens=1000,
            output_tokens=10,
            cost_usd=0.01,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=0,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=100.0,
            input_tokens=1200,
            output_tokens=12,
            cost_usd=0.02,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=69,
            is_exact_match=False,
            is_normalized_exact_match=False,
            parse_success=True,
            failure_category="wrong_value",
            latency_ms=300.0,
            input_tokens=900,
            output_tokens=9,
            cost_usd=0.03,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=69,
            is_exact_match=False,
            is_normalized_exact_match=False,
            parse_success=False,
            failure_category="parser_error",
            latency_ms=300.0,
            input_tokens=950,
            output_tokens=8,
            cost_usd=0.04,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=139,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=500.0,
            input_tokens=1100,
            output_tokens=11,
            cost_usd=0.05,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=139,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=500.0,
            input_tokens=1300,
            output_tokens=13,
            cost_usd=0.06,
        ),
    ]

    rows = aggregate_position_slices(records)
    assert [row["gold_index"] for row in rows] == [0, 69, 139]

    required_columns = {
        "run_id",
        "provider",
        "model_name",
        "prompt_mode",
        "num_keys",
        "gold_index",
        "n_examples",
        "accuracy_em",
        "accuracy_normalized_em",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "mean_input_tokens",
        "mean_output_tokens",
        "sum_total_tokens",
        "sum_estimated_cost_usd",
        "error_rate",
        "parse_success_rate",
    }
    assert required_columns.issubset(rows[0].keys())

    row_edge = rows[0]
    assert row_edge["n_examples"] == 2
    assert row_edge["accuracy_em"] == pytest.approx(1.0)
    assert row_edge["accuracy_normalized_em"] == pytest.approx(1.0)
    assert row_edge["mean_latency_ms"] == pytest.approx(100.0)
    assert row_edge["p50_latency_ms"] == pytest.approx(100.0)
    assert row_edge["p95_latency_ms"] == pytest.approx(100.0)
    assert row_edge["error_rate"] == pytest.approx(0.0)

    row_middle = rows[1]
    assert row_middle["n_examples"] == 2
    assert row_middle["accuracy_em"] == pytest.approx(0.0)
    assert row_middle["accuracy_normalized_em"] == pytest.approx(0.0)
    assert row_middle["parse_success_rate"] == pytest.approx(0.5)
    assert row_middle["error_rate"] == pytest.approx(0.5)


def test_aggregate_prompt_slices_adds_edge_middle_gap_metrics() -> None:
    records = [
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=0,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=100.0,
            input_tokens=1000,
            output_tokens=10,
            cost_usd=0.01,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=69,
            is_exact_match=False,
            is_normalized_exact_match=False,
            parse_success=False,
            failure_category="parser_error",
            latency_ms=300.0,
            input_tokens=900,
            output_tokens=9,
            cost_usd=0.03,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=139,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=500.0,
            input_tokens=1100,
            output_tokens=11,
            cost_usd=0.05,
        ),
    ]

    rows = aggregate_prompt_slices(records)
    assert len(rows) == 1

    row = rows[0]
    assert row["run_id"] == "run_a"
    assert row["prompt_mode"] == "baseline"
    assert row["num_keys"] == 140
    assert row["n_examples"] == 3
    assert row["accuracy_em"] == pytest.approx(2 / 3)
    assert row["edge_mean_accuracy"] == pytest.approx(1.0)
    assert row["middle_mean_accuracy"] == pytest.approx(0.0)
    assert row["edge_minus_middle_gap"] == pytest.approx(1.0)
    assert row["best_minus_worst_gap"] == pytest.approx(1.0)


def test_aggregate_run_summaries_produces_per_run_rows() -> None:
    records = [
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=0,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=100.0,
            input_tokens=1000,
            output_tokens=10,
            cost_usd=0.01,
        ),
        _build_scored_record(
            run_id="run_a",
            prompt_mode="baseline",
            num_keys=140,
            gold_index=69,
            is_exact_match=False,
            is_normalized_exact_match=False,
            parse_success=False,
            failure_category="parser_error",
            latency_ms=300.0,
            input_tokens=900,
            output_tokens=9,
            cost_usd=0.03,
        ),
        _build_scored_record(
            run_id="run_b",
            prompt_mode="query_aware",
            num_keys=300,
            gold_index=0,
            is_exact_match=False,
            is_normalized_exact_match=False,
            parse_success=True,
            failure_category="wrong_value",
            latency_ms=120.0,
            input_tokens=800,
            output_tokens=8,
            cost_usd=0.02,
        ),
        _build_scored_record(
            run_id="run_b",
            prompt_mode="query_aware",
            num_keys=300,
            gold_index=299,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=140.0,
            input_tokens=850,
            output_tokens=7,
            cost_usd=0.03,
        ),
    ]

    rows = aggregate_run_summaries(records)
    assert [row["run_id"] for row in rows] == ["run_a", "run_b"]

    run_a = rows[0]
    assert run_a["n_examples"] == 2
    assert run_a["accuracy_em"] == pytest.approx(0.5)
    assert run_a["error_rate"] == pytest.approx(0.5)

    run_b = rows[1]
    assert run_b["n_examples"] == 2
    assert run_b["accuracy_em"] == pytest.approx(0.5)
    assert run_b["error_rate"] == pytest.approx(0.0)
    assert run_b["prompt_mode"] == "query_aware"


def test_aggregate_position_slices_excludes_provider_failures_from_accuracy_denominator() -> None:
    records = [
        _build_scored_record(
            run_id="run_provider_clean",
            prompt_mode="baseline",
            num_keys=300,
            gold_index=149,
            is_exact_match=True,
            is_normalized_exact_match=True,
            parse_success=True,
            failure_category="none",
            latency_ms=100.0,
            input_tokens=1000,
            output_tokens=10,
            cost_usd=0.01,
        ),
        _build_scored_record(
            run_id="run_provider_clean",
            prompt_mode="baseline",
            num_keys=300,
            gold_index=149,
            is_exact_match=False,
            is_normalized_exact_match=False,
            parse_success=True,
            failure_category="wrong_value",
            latency_ms=120.0,
            input_tokens=1010,
            output_tokens=10,
            cost_usd=0.01,
        ),
        _build_scored_record(
            run_id="run_provider_clean",
            prompt_mode="baseline",
            num_keys=300,
            gold_index=149,
            is_exact_match=False,
            is_normalized_exact_match=False,
            parse_success=False,
            failure_category="provider_error",
            latency_ms=130.0,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
        ),
    ]

    row = aggregate_position_slices(records)[0]
    assert row["n_examples"] == 3
    assert row["n_provider_successes"] == 2
    assert row["n_provider_failures"] == 1
    assert row["provider_success_rate"] == pytest.approx(2 / 3)
    assert row["accuracy_em"] == pytest.approx(0.5)
    assert row["accuracy_em_all_examples"] == pytest.approx(1 / 3)


def test_compute_edge_middle_metrics_uses_all_non_edge_positions_as_middle() -> None:
    position_rows = [
        {
            "run_id": "run_x",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "num_keys": 140,
            "gold_index": 0,
            "accuracy_em": 1.0,
        },
        {
            "run_id": "run_x",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "num_keys": 140,
            "gold_index": 34,
            "accuracy_em": 0.6,
        },
        {
            "run_id": "run_x",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "num_keys": 140,
            "gold_index": 69,
            "accuracy_em": 0.4,
        },
        {
            "run_id": "run_x",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "num_keys": 140,
            "gold_index": 104,
            "accuracy_em": 0.5,
        },
        {
            "run_id": "run_x",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "num_keys": 140,
            "gold_index": 139,
            "accuracy_em": 0.9,
        },
    ]

    rows = compute_edge_middle_metrics(position_rows)
    assert len(rows) == 1
    row = rows[0]
    assert row["edge_positions"] == [0, 139]
    assert row["middle_positions"] == [34, 69, 104]
    assert row["edge_mean_accuracy"] == pytest.approx(0.95)
    assert row["middle_mean_accuracy"] == pytest.approx(0.5)
    assert row["edge_minus_middle_gap"] == pytest.approx(0.45)
    assert row["best_minus_worst_gap"] == pytest.approx(0.6)
