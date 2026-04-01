"""Tests for manual review slice builders."""

from __future__ import annotations

from litm_repro.analysis.slices import build_manual_review_sets


def _record(
    *,
    example_id: str,
    gold_index: int,
    num_keys: int,
    is_exact_match: bool,
    failure_category: str,
) -> dict[str, object]:
    return {
        "example_id": example_id,
        "gold_index": gold_index,
        "num_keys": num_keys,
        "is_exact_match": is_exact_match,
        "failure_category": failure_category,
        "parsed_prediction": "pred",
        "gold_value": "gold",
        "raw_response": "raw",
    }


def test_build_manual_review_sets_returns_expected_keys_and_sizes() -> None:
    records = [
        _record(example_id="c1", gold_index=0, num_keys=140, is_exact_match=True, failure_category="none"),
        _record(example_id="c2", gold_index=139, num_keys=140, is_exact_match=True, failure_category="none"),
        _record(example_id="i1", gold_index=69, num_keys=140, is_exact_match=False, failure_category="wrong_value"),
        _record(example_id="i2", gold_index=69, num_keys=140, is_exact_match=False, failure_category="parser_error"),
        _record(example_id="i3", gold_index=34, num_keys=140, is_exact_match=False, failure_category="provider_error"),
    ]

    sets = build_manual_review_sets(records, sample_size=2, seed=7)
    assert set(sets.keys()) == {
        "correct_examples",
        "incorrect_examples",
        "middle_position_failures",
        "edge_position_successes",
    }
    assert len(sets["correct_examples"]) == 2
    assert len(sets["incorrect_examples"]) == 2
    assert len(sets["middle_position_failures"]) == 2
    assert len(sets["edge_position_successes"]) == 2


def test_build_manual_review_sets_is_deterministic_for_seed() -> None:
    records = [
        _record(example_id=f"e{index}", gold_index=69, num_keys=140, is_exact_match=False, failure_category="wrong_value")
        for index in range(10)
    ]
    first = build_manual_review_sets(records, sample_size=4, seed=123)
    second = build_manual_review_sets(records, sample_size=4, seed=123)
    assert [row["example_id"] for row in first["incorrect_examples"]] == [
        row["example_id"] for row in second["incorrect_examples"]
    ]
