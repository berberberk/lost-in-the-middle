"""Tests for cross-run baseline vs query-aware prompt comparison helpers."""

from __future__ import annotations

import pytest

from litm_repro.analysis.prompt_comparison import build_prompt_comparison_tables


def _position_row(
    *,
    run_id: str,
    prompt_mode: str,
    gold_index: int,
    accuracy_em: float,
    num_keys: int = 1200,
    provider: str = "openrouter",
    model_name: str = "test/model",
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "provider": provider,
        "model_name": model_name,
        "prompt_mode": prompt_mode,
        "num_keys": num_keys,
        "gold_index": gold_index,
        "accuracy_em": accuracy_em,
    }


def _prompt_row(
    *,
    run_id: str,
    prompt_mode: str,
    accuracy_em: float,
    mean_latency_ms: float,
    sum_estimated_cost_usd: float,
    num_keys: int = 1200,
    provider: str = "openrouter",
    model_name: str = "test/model",
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "provider": provider,
        "model_name": model_name,
        "prompt_mode": prompt_mode,
        "num_keys": num_keys,
        "accuracy_em": accuracy_em,
        "mean_latency_ms": mean_latency_ms,
        "sum_estimated_cost_usd": sum_estimated_cost_usd,
    }


def test_build_prompt_comparison_tables_merges_two_compatible_runs() -> None:
    bundle = build_prompt_comparison_tables(
        baseline_position_rows=[
            _position_row(run_id="run_base", prompt_mode="baseline", gold_index=0, accuracy_em=0.91),
            _position_row(run_id="run_base", prompt_mode="baseline", gold_index=599, accuracy_em=0.33),
        ],
        query_aware_position_rows=[
            _position_row(run_id="run_query", prompt_mode="query_aware", gold_index=0, accuracy_em=0.95),
            _position_row(run_id="run_query", prompt_mode="query_aware", gold_index=599, accuracy_em=0.61),
        ],
        baseline_prompt_rows=[
            _prompt_row(
                run_id="run_base",
                prompt_mode="baseline",
                accuracy_em=0.62,
                mean_latency_ms=3000.0,
                sum_estimated_cost_usd=0.31,
            )
        ],
        query_aware_prompt_rows=[
            _prompt_row(
                run_id="run_query",
                prompt_mode="query_aware",
                accuracy_em=0.74,
                mean_latency_ms=3200.0,
                sum_estimated_cost_usd=0.36,
            )
        ],
    )

    assert bundle.provider == "openrouter"
    assert bundle.model_name == "test/model"
    assert bundle.num_keys_values == [1200]
    assert bundle.baseline_run_ids == ["run_base"]
    assert bundle.query_aware_run_ids == ["run_query"]
    assert [row["prompt_mode"] for row in bundle.position_rows] == [
        "baseline",
        "query_aware",
        "baseline",
        "query_aware",
    ]
    assert [row["prompt_mode"] for row in bundle.prompt_rows] == ["baseline", "query_aware"]


def test_build_prompt_comparison_tables_rejects_mismatched_position_grid() -> None:
    with pytest.raises(ValueError, match="position grid"):
        build_prompt_comparison_tables(
            baseline_position_rows=[
                _position_row(run_id="run_base", prompt_mode="baseline", gold_index=0, accuracy_em=0.91),
                _position_row(run_id="run_base", prompt_mode="baseline", gold_index=599, accuracy_em=0.33),
            ],
            query_aware_position_rows=[
                _position_row(run_id="run_query", prompt_mode="query_aware", gold_index=0, accuracy_em=0.95),
                _position_row(run_id="run_query", prompt_mode="query_aware", gold_index=899, accuracy_em=0.61),
            ],
            baseline_prompt_rows=[
                _prompt_row(
                    run_id="run_base",
                    prompt_mode="baseline",
                    accuracy_em=0.62,
                    mean_latency_ms=3000.0,
                    sum_estimated_cost_usd=0.31,
                )
            ],
            query_aware_prompt_rows=[
                _prompt_row(
                    run_id="run_query",
                    prompt_mode="query_aware",
                    accuracy_em=0.74,
                    mean_latency_ms=3200.0,
                    sum_estimated_cost_usd=0.36,
                )
            ],
        )
