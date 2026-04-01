"""Tests for scoring-layer response handling."""

from __future__ import annotations

import pytest

from litm_repro.analysis.scoring import score_prediction_record, score_prediction_records


def _prediction_record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "run_id": "run_x",
        "example_id": "ex_1",
        "provider": "openrouter",
        "model_name": "test/model",
        "prompt_mode": "baseline",
        "prompt_template_version": "kv_baseline_v1",
        "prompt_hash": "a" * 64,
        "num_keys": 140,
        "gold_index": 69,
        "gold_value": "123e4567-e89b-12d3-a456-426614174000",
        "raw_response": "123e4567-e89b-12d3-a456-4266141740",
        "parsed_prediction": "123e4567-e89b-12d3-a456-4266141740",
        "parse_method": "raw_strip",
        "parse_success": True,
        "parser_notes": [],
        "latency_ms": 123.4,
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 32,
            "total_tokens": 1032,
            "estimated": False,
            "cost_usd": 0.1,
        },
        "status": "ok",
        "error": None,
        "provider_http_status": 200,
        "provider_finish_reason": "length",
        "timestamp_utc": "2026-03-31T12:00:00Z",
    }
    record.update(overrides)
    return record


def test_score_prediction_record_marks_length_stopped_uuid_prefix_as_truncated() -> None:
    scored = score_prediction_record(_prediction_record())

    assert scored["parse_success"] is False
    assert scored["failure_category"] == "truncated_response"
    assert "truncated_response" in scored["parser_notes"]


def test_score_prediction_record_preserves_exact_match_even_when_finish_reason_is_length() -> None:
    gold = "123e4567-e89b-12d3-a456-426614174000"
    scored = score_prediction_record(
        _prediction_record(
            raw_response=gold,
            parsed_prediction=gold,
        )
    )

    assert scored["parse_success"] is True
    assert scored["is_exact_match"] is True
    assert scored["failure_category"] == "none"


def test_score_prediction_record_keeps_unrelated_length_stopped_answer_as_wrong_value() -> None:
    scored = score_prediction_record(
        _prediction_record(
            raw_response="999e4567-e89b-12d3-a456-426614174999",
            parsed_prediction="999e4567-e89b-12d3-a456-426614174999",
        )
    )

    assert scored["parse_success"] is True
    assert scored["failure_category"] == "wrong_value"


def test_score_prediction_records_excludes_provider_failures_from_primary_accuracy() -> None:
    records = [
        _prediction_record(
            example_id="ex_ok_exact",
            raw_response="123e4567-e89b-12d3-a456-426614174000",
            parsed_prediction="123e4567-e89b-12d3-a456-426614174000",
            provider_finish_reason="stop",
        ),
        _prediction_record(
            example_id="ex_ok_wrong",
            raw_response="999e4567-e89b-12d3-a456-426614174999",
            parsed_prediction="999e4567-e89b-12d3-a456-426614174999",
            provider_finish_reason="stop",
        ),
        _prediction_record(
            example_id="ex_provider_failure",
            status="provider_error",
            raw_response=None,
            parsed_prediction=None,
            parse_success=False,
            parser_notes=[],
            provider_http_status=None,
            provider_finish_reason=None,
        ),
    ]

    _, summary = score_prediction_records(records)

    assert summary.n_examples == 3
    assert summary.n_provider_successes == 2
    assert summary.n_provider_failures == 1
    assert summary.provider_success_rate == pytest.approx(2 / 3)
    assert summary.accuracy_em == pytest.approx(0.5)
    assert summary.accuracy_em_all_examples == pytest.approx(1 / 3)
