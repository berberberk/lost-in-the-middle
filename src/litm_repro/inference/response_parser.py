"""Layered parser for model responses in KV retrieval runs."""

from __future__ import annotations

import re
from dataclasses import dataclass

_QUOTED_CANDIDATE_PATTERN = re.compile(r'"([^"\n]+)"|\'([^\'\n]+)\'|`([^`\n]+)`')
_UUID_PATTERN = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_REFUSAL_PATTERN = re.compile(
    r"\b(cannot|can't|unable|unknown|insufficient|do not know|don't know|not sure)\b",
    flags=re.IGNORECASE,
)
_TRUNCATED_ENDING_PATTERN = re.compile(r"(\.\.\.|…)\s*$")


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Structured parser output used by downstream scoring.

    Attributes:
        parsed_prediction: Parsed candidate value or ``None`` if parsing failed.
        parse_method: Name of the parser stage that produced final output.
        parse_success: ``True`` when a valid candidate answer was extracted.
        parser_notes: Diagnostic parser notes.
    """

    parsed_prediction: str | None
    parse_method: str
    parse_success: bool
    parser_notes: list[str]


def _clean_inline_candidate(value: str) -> str:
    """Normalize inline token candidate from model output.

    Args:
        value: Raw candidate text.

    Returns:
        str: Normalized candidate with wrappers removed.
    """
    cleaned = value.strip()
    cleaned = cleaned.strip("`")
    cleaned = cleaned.strip('"')
    cleaned = cleaned.strip("'")
    cleaned = cleaned.strip(".,;:!?()[]{}")
    return cleaned.strip()


def _extract_first_non_empty_line(text: str) -> str | None:
    """Return first non-empty output line.

    Args:
        text: Raw response text.

    Returns:
        str | None: First non-empty line or ``None`` when unavailable.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _is_single_token(value: str) -> bool:
    """Check whether value looks like one answer token.

    Args:
        value: Candidate value.

    Returns:
        bool: ``True`` when candidate has no inner whitespace.
    """
    return bool(value) and len(value.split()) == 1


def _unique_preserving_order(values: list[str]) -> list[str]:
    """Deduplicate values while preserving input order.

    Args:
        values: Candidate list.

    Returns:
        list[str]: Deduplicated candidate list.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _extract_quoted_candidates(text: str) -> list[str]:
    """Extract quoted single-token candidates.

    Args:
        text: Raw response text.

    Returns:
        list[str]: Unique single-token candidates found in quotes.
    """
    candidates: list[str] = []
    for match in _QUOTED_CANDIDATE_PATTERN.finditer(text):
        raw = next(group for group in match.groups() if group is not None)
        candidate = _clean_inline_candidate(raw)
        if _is_single_token(candidate):
            candidates.append(candidate)
    return _unique_preserving_order(candidates)


def _extract_uuid_candidates(text: str) -> list[str]:
    """Extract UUID-like candidates from text.

    Args:
        text: Raw response text.

    Returns:
        list[str]: Unique UUID-like candidates.
    """
    matches = _UUID_PATTERN.findall(text)
    return _unique_preserving_order(matches)


def _looks_malformed_answer(cleaned_text: str) -> bool:
    """Heuristically detect malformed fallback answers.

    Args:
        cleaned_text: Whitespace-normalized response text.

    Returns:
        bool: ``True`` when response looks like refusal or non-answer.
    """
    if not cleaned_text:
        return True
    if _REFUSAL_PATTERN.search(cleaned_text):
        return True
    return len(cleaned_text.split()) > 16


def _looks_truncated_response(text: str) -> bool:
    """Heuristically detect potentially truncated responses.

    Args:
        text: Stripped response text.

    Returns:
        bool: ``True`` when response likely ended prematurely.
    """
    if _TRUNCATED_ENDING_PATTERN.search(text):
        return True
    if text.count('"') % 2 == 1:
        return True
    if text.count("`") % 2 == 1:
        return True
    return False


def parse_response(raw_text: str | None) -> ParseResult:
    """Parse model response into a single candidate answer.

    The parser follows the layered strategy from the reproduction plan:

    1. Strip raw text and use it if it is a single token.
    2. Use the first non-empty line if it is a single token.
    3. Extract quoted token candidate.
    4. Extract UUID candidate.
    5. Fall back to cleaned whole response.

    Args:
        raw_text: Raw model response body.

    Returns:
        ParseResult: Structured parser output with diagnostics.
    """
    if raw_text is None:
        return ParseResult(
            parsed_prediction=None,
            parse_method="empty",
            parse_success=False,
            parser_notes=["empty_response"],
        )

    stripped_text = raw_text.strip()
    if not stripped_text:
        return ParseResult(
            parsed_prediction=None,
            parse_method="empty",
            parse_success=False,
            parser_notes=["empty_response"],
        )

    if _looks_truncated_response(stripped_text):
        return ParseResult(
            parsed_prediction=None,
            parse_method="truncated_detection",
            parse_success=False,
            parser_notes=["truncated_response"],
        )

    raw_candidate = _clean_inline_candidate(stripped_text)
    if _is_single_token(raw_candidate):
        return ParseResult(
            parsed_prediction=raw_candidate,
            parse_method="raw_strip",
            parse_success=True,
            parser_notes=[],
        )

    first_line = _extract_first_non_empty_line(stripped_text)
    if first_line is not None:
        first_line_candidate = _clean_inline_candidate(first_line)
        if _is_single_token(first_line_candidate):
            notes: list[str] = []
            if "\n" in stripped_text:
                notes.append("formatting_noise")
            return ParseResult(
                parsed_prediction=first_line_candidate,
                parse_method="first_non_empty_line",
                parse_success=True,
                parser_notes=notes,
            )

    quoted_candidates = _extract_quoted_candidates(stripped_text)
    if len(quoted_candidates) == 1:
        return ParseResult(
            parsed_prediction=quoted_candidates[0],
            parse_method="quoted_token",
            parse_success=True,
            parser_notes=["formatting_noise"],
        )
    if len(quoted_candidates) > 1:
        return ParseResult(
            parsed_prediction=None,
            parse_method="quoted_token",
            parse_success=False,
            parser_notes=["multiple_candidates"],
        )

    uuid_candidates = _extract_uuid_candidates(stripped_text)
    if len(uuid_candidates) == 1:
        return ParseResult(
            parsed_prediction=uuid_candidates[0],
            parse_method="uuid_pattern",
            parse_success=True,
            parser_notes=["formatting_noise"],
        )
    if len(uuid_candidates) > 1:
        return ParseResult(
            parsed_prediction=None,
            parse_method="uuid_pattern",
            parse_success=False,
            parser_notes=["multiple_candidates"],
        )

    fallback_cleaned = " ".join(stripped_text.split())
    if _looks_malformed_answer(fallback_cleaned):
        return ParseResult(
            parsed_prediction=None,
            parse_method="fallback_cleaned",
            parse_success=False,
            parser_notes=["malformed_answer"],
        )

    return ParseResult(
        parsed_prediction=fallback_cleaned,
        parse_method="fallback_cleaned",
        parse_success=True,
        parser_notes=["formatting_noise"],
    )
