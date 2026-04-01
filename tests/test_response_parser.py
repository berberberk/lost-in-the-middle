"""Tests for layered response parsing in KV retrieval runs."""

from __future__ import annotations

from litm_repro.inference.response_parser import ParseResult, parse_response


def test_parse_clean_single_token_output() -> None:
    result = parse_response("v2")

    assert isinstance(result, ParseResult)
    assert result.parsed_prediction == "v2"
    assert result.parse_method == "raw_strip"
    assert result.parse_success is True
    assert result.parser_notes == []


def test_parse_output_with_extra_explanation_uses_first_non_empty_line() -> None:
    result = parse_response("v2\nThe value is taken from the key-value object.")

    assert result.parsed_prediction == "v2"
    assert result.parse_method == "first_non_empty_line"
    assert result.parse_success is True


def test_parse_quoted_output_extracts_value() -> None:
    result = parse_response('The value is "v2".')

    assert result.parsed_prediction == "v2"
    assert result.parse_method == "quoted_token"
    assert result.parse_success is True


def test_parse_multiline_output_uses_first_non_empty_line() -> None:
    text = "\n\nv2\n\nThis is additional context."
    result = parse_response(text)

    assert result.parsed_prediction == "v2"
    assert result.parse_method == "first_non_empty_line"
    assert result.parse_success is True


def test_parse_uuid_output_extracts_single_uuid_candidate() -> None:
    text = "The answer appears to be 123e4567-e89b-12d3-a456-426614174000 according to the records."
    result = parse_response(text)

    assert result.parsed_prediction == "123e4567-e89b-12d3-a456-426614174000"
    assert result.parse_method == "uuid_pattern"
    assert result.parse_success is True


def test_parse_malformed_output_returns_failure() -> None:
    result = parse_response("I cannot determine the value from the provided context.")

    assert result.parsed_prediction is None
    assert result.parse_method == "fallback_cleaned"
    assert result.parse_success is False
    assert "malformed_answer" in result.parser_notes


def test_parse_empty_output_returns_empty_failure() -> None:
    result = parse_response(" \n\t ")

    assert result.parsed_prediction is None
    assert result.parse_method == "empty"
    assert result.parse_success is False
    assert "empty_response" in result.parser_notes


def test_parse_multiple_quoted_candidates_returns_failure() -> None:
    result = parse_response('Possible values are "v1" and "v2".')

    assert result.parsed_prediction is None
    assert result.parse_method == "quoted_token"
    assert result.parse_success is False
    assert "multiple_candidates" in result.parser_notes


def test_parse_none_output_returns_empty_failure() -> None:
    result = parse_response(None)

    assert result.parsed_prediction is None
    assert result.parse_method == "empty"
    assert result.parse_success is False
    assert "empty_response" in result.parser_notes


def test_parse_truncated_output_returns_truncated_failure() -> None:
    result = parse_response("The value seems to be v123...")

    assert result.parsed_prediction is None
    assert result.parse_success is False
    assert "truncated_response" in result.parser_notes
