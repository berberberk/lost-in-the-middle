"""Tests for cross-run model-comparison helpers."""

from __future__ import annotations

import pytest

from litm_repro.analysis.model_comparison import build_model_comparison_tables


def _position_row(
    *,
    run_id: str,
    model_name: str,
    gold_index: int,
    accuracy_em: float,
    num_keys: int = 300,
    prompt_mode: str = "baseline",
    provider: str = "openrouter",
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
    model_name: str,
    accuracy_em: float,
    mean_latency_ms: float,
    sum_estimated_cost_usd: float,
    num_keys: int = 300,
    prompt_mode: str = "baseline",
    provider: str = "openrouter",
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


def test_build_model_comparison_tables_merges_compatible_runs() -> None:
    bundle = build_model_comparison_tables(
        left_position_rows=[
            _position_row(
                run_id="run_gemini",
                model_name="google/gemini-2.0-flash-lite-001",
                gold_index=0,
                accuracy_em=0.97,
            ),
            _position_row(
                run_id="run_gemini",
                model_name="google/gemini-2.0-flash-lite-001",
                gold_index=149,
                accuracy_em=0.92,
            ),
        ],
        right_position_rows=[
            _position_row(
                run_id="run_qwen",
                model_name="qwen/qwen-2.5-72b-instruct",
                gold_index=0,
                accuracy_em=0.95,
            ),
            _position_row(
                run_id="run_qwen",
                model_name="qwen/qwen-2.5-72b-instruct",
                gold_index=149,
                accuracy_em=0.84,
            ),
        ],
        left_prompt_rows=[
            _prompt_row(
                run_id="run_gemini",
                model_name="google/gemini-2.0-flash-lite-001",
                accuracy_em=0.945,
                mean_latency_ms=1200.0,
                sum_estimated_cost_usd=0.81,
            )
        ],
        right_prompt_rows=[
            _prompt_row(
                run_id="run_qwen",
                model_name="qwen/qwen-2.5-72b-instruct",
                accuracy_em=0.895,
                mean_latency_ms=2400.0,
                sum_estimated_cost_usd=1.28,
            )
        ],
    )

    assert len(bundle.position_rows) == 4
    assert len(bundle.prompt_rows) == 2
    assert bundle.prompt_mode == "baseline"
    assert bundle.num_keys_values == [300]
    assert bundle.model_names == [
        "google/gemini-2.0-flash-lite-001",
        "qwen/qwen-2.5-72b-instruct",
    ]


def test_build_model_comparison_tables_rejects_mismatched_prompt_mode() -> None:
    with pytest.raises(ValueError, match="matching prompt_mode"):
        build_model_comparison_tables(
            left_position_rows=[
                _position_row(
                    run_id="run_gemini",
                    model_name="google/gemini-2.0-flash-lite-001",
                    gold_index=0,
                    accuracy_em=0.97,
                    prompt_mode="baseline",
                )
            ],
            right_position_rows=[
                _position_row(
                    run_id="run_qwen",
                    model_name="qwen/qwen-2.5-72b-instruct",
                    gold_index=0,
                    accuracy_em=0.95,
                    prompt_mode="query_aware",
                )
            ],
            left_prompt_rows=[
                _prompt_row(
                    run_id="run_gemini",
                    model_name="google/gemini-2.0-flash-lite-001",
                    accuracy_em=0.97,
                    mean_latency_ms=1200.0,
                    sum_estimated_cost_usd=0.81,
                    prompt_mode="baseline",
                )
            ],
            right_prompt_rows=[
                _prompt_row(
                    run_id="run_qwen",
                    model_name="qwen/qwen-2.5-72b-instruct",
                    accuracy_em=0.95,
                    mean_latency_ms=2400.0,
                    sum_estimated_cost_usd=1.28,
                    prompt_mode="query_aware",
                )
            ],
        )


def test_build_model_comparison_tables_accepts_gemini_and_llama_runs() -> None:
    bundle = build_model_comparison_tables(
        left_position_rows=[
            _position_row(
                run_id="run_gemini",
                model_name="google/gemini-2.0-flash-lite-001",
                gold_index=0,
                accuracy_em=0.97,
            ),
            _position_row(
                run_id="run_gemini",
                model_name="google/gemini-2.0-flash-lite-001",
                gold_index=149,
                accuracy_em=0.92,
            ),
        ],
        right_position_rows=[
            _position_row(
                run_id="run_llama",
                model_name="meta-llama/llama-3.3-70b-instruct:nitro",
                gold_index=0,
                accuracy_em=0.95,
            ),
            _position_row(
                run_id="run_llama",
                model_name="meta-llama/llama-3.3-70b-instruct:nitro",
                gold_index=149,
                accuracy_em=0.88,
            ),
        ],
        left_prompt_rows=[
            _prompt_row(
                run_id="run_gemini",
                model_name="google/gemini-2.0-flash-lite-001",
                accuracy_em=0.945,
                mean_latency_ms=1200.0,
                sum_estimated_cost_usd=0.81,
            )
        ],
        right_prompt_rows=[
            _prompt_row(
                run_id="run_llama",
                model_name="meta-llama/llama-3.3-70b-instruct:nitro",
                accuracy_em=0.905,
                mean_latency_ms=1800.0,
                sum_estimated_cost_usd=1.05,
            )
        ],
    )

    assert bundle.model_names == [
        "google/gemini-2.0-flash-lite-001",
        "meta-llama/llama-3.3-70b-instruct:nitro",
    ]
