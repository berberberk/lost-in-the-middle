"""Scoring helpers for KV prediction records."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from litm_repro.inference.response_parser import parse_response
from litm_repro.metrics import (
    classify_failure,
    compute_parse_success,
    exact_match,
    normalize_text,
    normalized_exact_match,
)

_ERROR_FAILURE_CATEGORIES = {
    "provider_error",
    "parser_error",
    "empty_response",
    "truncated_response",
    "multiple_candidates",
}


@dataclass(frozen=True, slots=True)
class ScoreSummary:
    """Aggregate summary of scored prediction records.

    Attributes:
        run_id: Run identifier when present.
        n_examples: Total number of examples.
        n_provider_successes: Number of examples with successful provider output.
        n_provider_failures: Number of examples that failed at provider level.
        n_exact_matches: Number of exact matches.
        n_normalized_matches: Number of normalized exact matches.
        n_substring_matches: Number of substring matches.
        n_parse_success: Number of parser-success examples.
        n_error: Number of provider/parser error examples.
        provider_success_rate: Share of examples with successful provider output.
        accuracy_em: Exact-match accuracy over provider-successful examples.
        accuracy_em_all_examples: Exact-match accuracy over all examples.
        accuracy_normalized_em: Normalized exact-match accuracy over provider-successful examples.
        accuracy_normalized_em_all_examples: Normalized exact-match accuracy over all examples.
        parse_success_rate: Parse success rate over provider-successful examples.
        parse_success_rate_all_examples: Parse success rate over all examples.
        error_rate: Provider/parser error rate.
        failure_counts: Count by failure category.
    """

    run_id: str
    n_examples: int
    n_provider_successes: int
    n_provider_failures: int
    n_exact_matches: int
    n_normalized_matches: int
    n_substring_matches: int
    n_parse_success: int
    n_error: int
    provider_success_rate: float
    accuracy_em: float
    accuracy_em_all_examples: float
    accuracy_normalized_em: float
    accuracy_normalized_em_all_examples: float
    parse_success_rate: float
    parse_success_rate_all_examples: float
    error_rate: float
    failure_counts: dict[str, int]


def score_prediction_record(
    record: Mapping[str, Any],
    *,
    reparse_missing: bool = True,
) -> dict[str, Any]:
    """Score a single prediction record with match and failure fields.

    Args:
        record: Raw prediction record from inference output.
        reparse_missing: Whether to re-parse raw responses when parsed fields
            are missing or empty.

    Returns:
        dict[str, Any]: Scored prediction record with added evaluation fields.
    """
    output = dict(record)

    status = _to_string(record.get("status"), default="ok")
    raw_response = _to_optional_string(record.get("raw_response"))
    parsed_prediction = _to_optional_string(record.get("parsed_prediction"))
    parser_notes = _normalize_notes(record.get("parser_notes"))
    parse_method = _to_string(record.get("parse_method"), default="unknown")
    provider_finish_reason = _to_optional_string(record.get("provider_finish_reason"))
    reparsed = False

    if reparse_missing and _should_reparse(
        status=status,
        parsed_prediction=parsed_prediction,
        parser_notes=parser_notes,
        raw_response=raw_response,
    ):
        parse_result = parse_response(raw_response)
        parsed_prediction = parse_result.parsed_prediction
        parse_method = parse_result.parse_method
        parser_notes = list(parse_result.parser_notes)
        reparsed = True

    gold_value = _to_optional_string(record.get("gold_value"))
    if _should_mark_length_truncation(
        status=status,
        provider_finish_reason=provider_finish_reason,
        parsed_prediction=parsed_prediction,
        gold_value=gold_value,
    ):
        parser_notes = _append_note(parser_notes, "truncated_response")

    parse_success = compute_parse_success(
        parsed_prediction=parsed_prediction,
        status=status,
        parser_notes=parser_notes,
    )
    is_exact = parse_success and exact_match(parsed_prediction, gold_value)
    is_normalized = parse_success and normalized_exact_match(parsed_prediction, gold_value)
    is_substring = parse_success and _substring_match(parsed_prediction, gold_value)
    match_type = _build_match_type(
        is_exact=is_exact,
        is_substring=is_substring,
        is_normalized=is_normalized,
    )

    failure_category = classify_failure(
        status=status,
        parse_success=parse_success,
        parser_notes=parser_notes,
        parsed_prediction=parsed_prediction,
        gold_value=gold_value,
    )
    if parse_success and match_type in {"substring", "normalized_exact"} and failure_category == "wrong_value":
        failure_category = "formatting_noise"

    notes = _build_notes(
        parser_notes=parser_notes,
        reparsed=reparsed,
        match_type=match_type,
    )

    output["status"] = status
    output["parsed_prediction"] = parsed_prediction
    output["parse_method"] = parse_method
    output["parse_success"] = parse_success
    output["parser_notes"] = parser_notes
    output["parsed_clean"] = normalize_text(parsed_prediction) if parsed_prediction is not None else ""
    output["gold_clean"] = normalize_text(gold_value) if gold_value is not None else ""
    output["is_exact_match"] = is_exact
    output["is_normalized_exact_match"] = is_normalized
    output["is_substring_match"] = is_substring
    output["match_type"] = match_type
    output["failure_category"] = failure_category
    output["reparsed"] = reparsed
    output["notes"] = notes
    return output


def score_prediction_records(
    records: Iterable[Mapping[str, Any]],
    *,
    reparse_missing: bool = True,
) -> tuple[list[dict[str, Any]], ScoreSummary]:
    """Score multiple prediction records and compute summary metrics.

    Args:
        records: Iterable of prediction records.
        reparse_missing: Whether to re-parse responses for legacy/missing
            parsed fields.

    Returns:
        tuple[list[dict[str, Any]], ScoreSummary]: Scored records and summary.
    """
    scored_records: list[dict[str, Any]] = []
    failure_counts: Counter[str] = Counter()

    n_examples = 0
    n_provider_failures = 0
    n_exact = 0
    n_normalized = 0
    n_substring = 0
    n_parse_success = 0
    n_error = 0
    run_id = ""

    for record in records:
        scored = score_prediction_record(record, reparse_missing=reparse_missing)
        scored_records.append(scored)
        n_examples += 1

        if not run_id:
            run_id = _to_string(scored.get("run_id"), default="")

        if bool(scored.get("is_exact_match")):
            n_exact += 1
        if bool(scored.get("is_normalized_exact_match")):
            n_normalized += 1
        if bool(scored.get("is_substring_match")):
            n_substring += 1
        if bool(scored.get("parse_success")):
            n_parse_success += 1

        failure_category = _to_string(scored.get("failure_category"), default="parser_error")
        failure_counts[failure_category] += 1
        if failure_category == "provider_error":
            n_provider_failures += 1
        if failure_category in _ERROR_FAILURE_CATEGORIES:
            n_error += 1

    if not run_id:
        run_id = "unknown_run"

    n_provider_successes = max(0, n_examples - n_provider_failures)
    provider_success_rate = _safe_rate(n_provider_successes, n_examples)
    accuracy_em = _safe_rate(n_exact, n_provider_successes)
    accuracy_em_all_examples = _safe_rate(n_exact, n_examples)
    accuracy_normalized_em = _safe_rate(n_normalized, n_provider_successes)
    accuracy_normalized_em_all_examples = _safe_rate(n_normalized, n_examples)
    parse_success_rate = _safe_rate(n_parse_success, n_provider_successes)
    parse_success_rate_all_examples = _safe_rate(n_parse_success, n_examples)
    error_rate = _safe_rate(n_error, n_examples)

    summary = ScoreSummary(
        run_id=run_id,
        n_examples=n_examples,
        n_provider_successes=n_provider_successes,
        n_provider_failures=n_provider_failures,
        n_exact_matches=n_exact,
        n_normalized_matches=n_normalized,
        n_substring_matches=n_substring,
        n_parse_success=n_parse_success,
        n_error=n_error,
        provider_success_rate=provider_success_rate,
        accuracy_em=accuracy_em,
        accuracy_em_all_examples=accuracy_em_all_examples,
        accuracy_normalized_em=accuracy_normalized_em,
        accuracy_normalized_em_all_examples=accuracy_normalized_em_all_examples,
        parse_success_rate=parse_success_rate,
        parse_success_rate_all_examples=parse_success_rate_all_examples,
        error_rate=error_rate,
        failure_counts=dict(sorted(failure_counts.items())),
    )
    return scored_records, summary


def _normalize_notes(raw_notes: Any) -> list[str]:
    """Normalize parser notes to a clean string list.

    Args:
        raw_notes: Raw notes payload.

    Returns:
        list[str]: Normalized and non-empty note labels.
    """
    if raw_notes is None:
        return []
    if isinstance(raw_notes, str):
        note = raw_notes.strip()
        return [note] if note else []
    if not isinstance(raw_notes, Iterable):
        return []

    notes: list[str] = []
    for value in raw_notes:
        if not isinstance(value, str):
            continue
        note = value.strip()
        if note:
            notes.append(note)
    return notes


def _to_optional_string(value: Any) -> str | None:
    """Convert value to optional string.

    Args:
        value: Input value.

    Returns:
        str | None: String value or ``None``.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def _to_string(value: Any, *, default: str) -> str:
    """Convert value to string with fallback.

    Args:
        value: Input value.
        default: Default value when input is null.

    Returns:
        str: String value.
    """
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)


def _should_reparse(
    *,
    status: str,
    parsed_prediction: str | None,
    parser_notes: list[str],
    raw_response: str | None,
) -> bool:
    """Determine whether the record should be re-parsed from raw response.

    Args:
        status: Provider status.
        parsed_prediction: Parsed prediction field.
        parser_notes: Existing parser notes.
        raw_response: Raw response field.

    Returns:
        bool: ``True`` when re-parsing should be attempted.
    """
    if status != "ok" or raw_response is None:
        return False
    if parsed_prediction is None:
        return True
    if isinstance(parsed_prediction, str) and not parsed_prediction.strip():
        return True
    return False


def _build_match_type(
    *,
    is_exact: bool,
    is_substring: bool,
    is_normalized: bool,
) -> str:
    """Build match type label from metric flags.

    Args:
        is_exact: Exact match flag.
        is_substring: Substring match flag.
        is_normalized: Normalized exact match flag.

    Returns:
        str: Match type label.
    """
    if is_exact:
        return "exact"
    if is_substring:
        return "substring"
    if is_normalized:
        return "normalized_exact"
    return "none"


def _substring_match(pred: str | None, gold: str | None) -> bool:
    """Check whether cleaned gold appears as a strict substring of prediction.

    Args:
        pred: Parsed prediction.
        gold: Gold value.

    Returns:
        bool: ``True`` for strict substring-only matches.
    """
    if pred is None or gold is None:
        return False
    pred_clean = normalize_text(pred)
    gold_clean = normalize_text(gold)
    if not pred_clean or not gold_clean:
        return False
    return pred_clean != gold_clean and gold_clean in pred_clean


def _build_notes(*, parser_notes: list[str], reparsed: bool, match_type: str) -> list[str]:
    """Build scored notes list with deterministic ordering and deduplication.

    Args:
        parser_notes: Parser notes payload.
        reparsed: Whether record was re-parsed.
        match_type: Computed match type.

    Returns:
        list[str]: Deterministic note list.
    """
    notes: list[str] = []
    notes.extend(parser_notes)
    if reparsed:
        notes.append("reparsed_response")
    if match_type == "substring":
        notes.append("substring_match")
    if match_type == "normalized_exact":
        notes.append("normalized_match_only")

    deduped: list[str] = []
    seen: set[str] = set()
    for note in notes:
        if note in seen:
            continue
        deduped.append(note)
        seen.add(note)
    return deduped


def _should_mark_length_truncation(
    *,
    status: str,
    provider_finish_reason: str | None,
    parsed_prediction: str | None,
    gold_value: str | None,
) -> bool:
    """Detect likely provider truncation that slipped through parsing."""
    if status != "ok":
        return False
    if provider_finish_reason is None or provider_finish_reason.strip().lower() != "length":
        return False
    if parsed_prediction is None:
        return True
    if gold_value is None:
        return False

    pred_clean = normalize_text(parsed_prediction)
    gold_clean = normalize_text(gold_value)
    if not pred_clean or not gold_clean:
        return False
    if pred_clean == gold_clean:
        return False
    return gold_clean.startswith(pred_clean)


def _append_note(notes: list[str], note: str) -> list[str]:
    """Append a parser note once while preserving order."""
    if note in notes:
        return notes
    return [*notes, note]


def _safe_rate(numerator: int, denominator: int) -> float:
    """Compute safe fraction with zero-denominator guard.

    Args:
        numerator: Numerator value.
        denominator: Denominator value.

    Returns:
        float: Ratio in [0, 1] or ``0.0`` when denominator is zero.
    """
    if denominator <= 0:
        return 0.0
    return numerator / denominator
