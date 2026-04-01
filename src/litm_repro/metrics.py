"""Scoring and failure classification helpers for KV retrieval evaluation."""

from __future__ import annotations

from collections.abc import Iterable

_PARSE_FAILURE_NOTES = {
    "empty_response",
    "multiple_candidates",
    "truncated_response",
    "malformed_answer",
    "parser_error",
}

_PARSER_ERROR_LABEL = "parser_error"


def normalize_text(value: str) -> str:
    """Normalize text for tolerant exact-match comparisons.

    Args:
        value: Raw text value to normalize.

    Returns:
        str: Canonicalized lowercase value with collapsed whitespace and
            lightweight wrapper/punctuation cleanup.
    """
    cleaned = value.strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'", "`"}:
        cleaned = cleaned[1:-1].strip()

    cleaned = " ".join(cleaned.split())
    cleaned = cleaned.strip(".,;:!?")
    return cleaned.lower()


def exact_match(pred: str | None, gold: str | None) -> bool:
    """Compute strict exact match between prediction and gold value.

    Args:
        pred: Parsed prediction value.
        gold: Gold target value.

    Returns:
        bool: ``True`` only when both values are present and strictly equal.
    """
    if pred is None or gold is None:
        return False
    return pred == gold


def normalized_exact_match(pred: str | None, gold: str | None) -> bool:
    """Compute normalized exact match using tolerant text normalization.

    Args:
        pred: Parsed prediction value.
        gold: Gold target value.

    Returns:
        bool: ``True`` when normalized values are equal.
    """
    if pred is None or gold is None:
        return False
    return normalize_text(pred) == normalize_text(gold)


def compute_parse_success(
    *,
    parsed_prediction: str | None,
    status: str,
    parser_notes: Iterable[str],
) -> bool:
    """Compute parser success flag from status, prediction, and parser notes.

    Args:
        parsed_prediction: Parsed prediction value.
        status: Provider status.
        parser_notes: Parser diagnostic notes.

    Returns:
        bool: ``True`` when prediction is usable for scoring.
    """
    if status != "ok":
        return False
    if parsed_prediction is None or not parsed_prediction.strip():
        return False

    notes = {note.strip().lower() for note in parser_notes if note and note.strip()}
    return notes.isdisjoint(_PARSE_FAILURE_NOTES)


def classify_failure(
    *,
    status: str,
    parse_success: bool,
    parser_notes: Iterable[str],
    parsed_prediction: str | None,
    gold_value: str | None,
) -> str:
    """Classify prediction outcome into stable failure taxonomy labels.

    Args:
        status: Provider status for the example.
        parse_success: Parser success flag for the example.
        parser_notes: Parser diagnostic notes.
        parsed_prediction: Parsed prediction value.
        gold_value: Gold target value.

    Returns:
        str: One of taxonomy labels: ``none``, ``provider_error``,
            ``empty_response``, ``multiple_candidates``, ``truncated_response``,
            ``parser_error``, ``formatting_noise``, or ``wrong_value``.
    """
    if status != "ok":
        return "provider_error"

    notes = [note.strip().lower() for note in parser_notes if note and note.strip()]
    note_set = set(notes)

    if not parse_success:
        if "empty_response" in note_set:
            return "empty_response"
        if "multiple_candidates" in note_set:
            return "multiple_candidates"
        if "truncated_response" in note_set:
            return "truncated_response"
        return _PARSER_ERROR_LABEL

    if exact_match(parsed_prediction, gold_value):
        return "none"

    if "formatting_noise" in note_set:
        return "formatting_noise"
    if normalized_exact_match(parsed_prediction, gold_value):
        return "formatting_noise"
    return "wrong_value"

