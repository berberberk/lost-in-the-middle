"""Tests for scoring and failure classification helpers."""

from __future__ import annotations

from litm_repro.metrics import (
    classify_failure,
    compute_parse_success,
    exact_match,
    normalize_text,
    normalized_exact_match,
)


def test_normalize_text_strips_and_canonicalizes_whitespace_case_and_wrappers() -> None:
    assert normalize_text('  " VALUE_1 "  ') == "value_1"
    assert normalize_text("A   B\tC\nD") == "a b c d"
    assert normalize_text("`Hello, world!`") == "hello, world"


def test_exact_match_requires_strict_identity() -> None:
    assert exact_match("value_1", "value_1") is True
    assert exact_match("Value_1", "value_1") is False
    assert exact_match(None, "value_1") is False
    assert exact_match("value_1", None) is False


def test_normalized_exact_match_is_more_tolerant() -> None:
    assert normalized_exact_match(' "Value_1" ', "value_1") is True
    assert normalized_exact_match("  hello   world ", "hello world") is True
    assert normalized_exact_match("value_2", "value_1") is False


def test_compute_parse_success_respects_status_notes_and_prediction_presence() -> None:
    assert compute_parse_success(
        parsed_prediction="value_1",
        status="ok",
        parser_notes=[],
    ) is True
    assert compute_parse_success(
        parsed_prediction="value_1",
        status="provider_error",
        parser_notes=[],
    ) is False
    assert compute_parse_success(
        parsed_prediction="value_1",
        status="ok",
        parser_notes=["multiple_candidates"],
    ) is False
    assert compute_parse_success(
        parsed_prediction="",
        status="ok",
        parser_notes=[],
    ) is False


def test_classify_failure_provider_and_parser_errors() -> None:
    assert classify_failure(
        status="provider_error",
        parse_success=False,
        parser_notes=[],
        parsed_prediction=None,
        gold_value="v1",
    ) == "provider_error"
    assert classify_failure(
        status="ok",
        parse_success=False,
        parser_notes=["empty_response"],
        parsed_prediction=None,
        gold_value="v1",
    ) == "empty_response"
    assert classify_failure(
        status="ok",
        parse_success=False,
        parser_notes=["multiple_candidates"],
        parsed_prediction=None,
        gold_value="v1",
    ) == "multiple_candidates"
    assert classify_failure(
        status="ok",
        parse_success=False,
        parser_notes=["truncated_response"],
        parsed_prediction=None,
        gold_value="v1",
    ) == "truncated_response"
    assert classify_failure(
        status="ok",
        parse_success=False,
        parser_notes=["malformed_answer"],
        parsed_prediction=None,
        gold_value="v1",
    ) == "parser_error"


def test_classify_failure_distinguishes_wrong_value_and_formatting_noise() -> None:
    assert classify_failure(
        status="ok",
        parse_success=True,
        parser_notes=[],
        parsed_prediction="v2",
        gold_value="v1",
    ) == "wrong_value"
    assert classify_failure(
        status="ok",
        parse_success=True,
        parser_notes=["formatting_noise"],
        parsed_prediction="The value is v2.",
        gold_value="v1",
    ) == "formatting_noise"
    assert classify_failure(
        status="ok",
        parse_success=True,
        parser_notes=[],
        parsed_prediction="v1",
        gold_value="v1",
    ) == "none"
