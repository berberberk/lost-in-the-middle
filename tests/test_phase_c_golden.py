"""Golden tests for Phase C prompt and parser stability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.inference.response_parser import parse_response
from litm_repro.prompts import PromptMode, build_prompt

GOLDEN_ROOT = Path(__file__).resolve().parent / "golden"
PROMPTS_GOLDEN_ROOT = GOLDEN_ROOT / "prompts"
PARSER_GOLDEN_ROOT = GOLDEN_ROOT / "parser"


def _build_prompt_golden_example() -> CanonicalKvExample:
    """Create deterministic canonical example used by prompt golden tests.

    Returns:
        CanonicalKvExample: Canonical prompt example with stable pair ordering.
    """
    return build_canonical_example(
        {
            "ordered_kv_records": [
                ("k0", "v0"),
                ("k1", "v1"),
                ("k2", "v2"),
                ("k3", "v3"),
            ],
            "key": "k2",
            "value": "v2",
        },
        source="generated",
        metadata={"generator": "test"},
    )


def _read_json_fixture(path: Path) -> dict[str, Any]:
    """Read JSON fixture from disk.

    Args:
        path: Path to the JSON fixture file.

    Returns:
        dict[str, Any]: Parsed JSON payload.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def test_prompt_golden_files_exist() -> None:
    expected_files = [
        PROMPTS_GOLDEN_ROOT / "kv_baseline_v1_example_small.txt",
        PROMPTS_GOLDEN_ROOT / "kv_query_aware_v1_example_small.txt",
    ]
    missing = [str(path) for path in expected_files if not path.exists()]
    assert not missing, f"Missing prompt golden files: {missing}"


@pytest.mark.parametrize(
    ("fixture_name", "mode", "template_version"),
    [
        ("kv_baseline_v1_example_small.txt", PromptMode.BASELINE, "kv_baseline_v1"),
        ("kv_query_aware_v1_example_small.txt", PromptMode.QUERY_AWARE, "kv_query_aware_v1"),
    ],
)
def test_prompt_golden_outputs_are_stable(
    fixture_name: str,
    mode: PromptMode,
    template_version: str,
) -> None:
    example = _build_prompt_golden_example()
    actual_prompt = build_prompt(example, mode=mode, template_version=template_version)
    expected_prompt = (PROMPTS_GOLDEN_ROOT / fixture_name).read_text(encoding="utf-8").rstrip("\n")
    assert actual_prompt == expected_prompt


def test_parser_golden_files_exist() -> None:
    files = sorted(PARSER_GOLDEN_ROOT.glob("*.json"))
    assert files, f"No parser golden files found under {PARSER_GOLDEN_ROOT}."


@pytest.mark.parametrize(
    "fixture_path",
    sorted(PARSER_GOLDEN_ROOT.glob("*.json")),
    ids=lambda path: path.stem,
)
def test_parser_golden_behavior_is_stable(fixture_path: Path) -> None:
    fixture = _read_json_fixture(fixture_path)
    result = parse_response(fixture.get("raw_text"))

    expected = fixture["expected"]
    assert result.parsed_prediction == expected["parsed_prediction"]
    assert result.parse_method == expected["parse_method"]
    assert result.parse_success is expected["parse_success"]
    assert result.parser_notes == expected["parser_notes"]
