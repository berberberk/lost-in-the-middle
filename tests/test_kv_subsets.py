from __future__ import annotations

from collections import Counter

import pytest

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.data.kv_subsets import (
    breakpoint_positions_for_num_keys,
    build_multi_position_subset,
    build_position_slice,
    count_examples_by_position,
    default_positions_for_num_keys,
)


def _make_canonical_example(num_keys: int, gold_index: int, suffix: str) -> CanonicalKvExample:
    ordered_pairs = [(f"{suffix}_key_{idx}", f"{suffix}_value_{idx}") for idx in range(num_keys)]
    key, value = ordered_pairs[gold_index]
    return build_canonical_example(
        {
            "ordered_kv_records": ordered_pairs,
            "key": key,
            "value": value,
        },
        source="generated",
        metadata={"generator": "test"},
    )


def _build_examples(num_keys: int, positions: list[int], per_position: int) -> list[CanonicalKvExample]:
    examples: list[CanonicalKvExample] = []
    running_index = 0
    for position in positions:
        for _ in range(per_position):
            examples.append(
                _make_canonical_example(
                    num_keys=num_keys,
                    gold_index=position,
                    suffix=f"ex{running_index}",
                )
            )
            running_index += 1
    return examples


def test_default_positions_match_expected_stage_indices() -> None:
    assert default_positions_for_num_keys(140) == [0, 34, 69, 104, 139]
    assert default_positions_for_num_keys(300) == [0, 74, 149, 224, 299]


def test_breakpoint_positions_include_edges_and_middle() -> None:
    assert breakpoint_positions_for_num_keys(140) == [0, 69, 139]
    assert breakpoint_positions_for_num_keys(300) == [0, 149, 299]


def test_build_position_slice_is_deterministic() -> None:
    examples = _build_examples(num_keys=7, positions=[3], per_position=10)
    first = build_position_slice(examples, gold_index=3, n_examples=4, seed=7)
    second = build_position_slice(examples, gold_index=3, n_examples=4, seed=7)
    third = build_position_slice(examples, gold_index=3, n_examples=4, seed=8)

    assert [item.example_id for item in first] == [item.example_id for item in second]
    assert [item.example_id for item in first] != [item.example_id for item in third]
    assert all(item.gold_index == 3 for item in first)


def test_build_position_slice_can_reposition_when_enabled() -> None:
    examples = _build_examples(num_keys=6, positions=[1, 2], per_position=3)
    selected = build_position_slice(
        examples,
        gold_index=5,
        n_examples=4,
        seed=10,
        allow_reposition=True,
    )

    assert len(selected) == 4
    assert all(item.gold_index == 5 for item in selected)


def test_build_multi_position_subset_balances_positions() -> None:
    positions = [0, 2, 4]
    examples = _build_examples(num_keys=5, positions=positions, per_position=6)

    records = build_multi_position_subset(
        examples=examples,
        positions=positions,
        n_per_position=3,
        seed=11,
        subset_name="custom_subset",
        slice_name="num_keys_5",
        source_file="memory://test.jsonl",
    )

    assert len(records) == 9
    per_position_counter = Counter(record["gold_index"] for record in records)
    assert per_position_counter == Counter({0: 3, 2: 3, 4: 3})
    assert all(record["subset_name"] == "custom_subset" for record in records)
    assert all(record["slice_name"] == "num_keys_5" for record in records)
    assert all(record["source_file"] == "memory://test.jsonl" for record in records)


def test_build_multi_position_subset_raises_on_insufficient_examples() -> None:
    examples = _build_examples(num_keys=5, positions=[1], per_position=2)
    with pytest.raises(ValueError):
        build_multi_position_subset(
            examples=examples,
            positions=[1],
            n_per_position=3,
            seed=0,
            subset_name="bad_subset",
            slice_name="num_keys_5",
            source_file="memory://test.jsonl",
        )


def test_count_examples_by_position_returns_sorted_counts() -> None:
    examples = _build_examples(num_keys=6, positions=[0, 3, 5], per_position=2)
    counts = count_examples_by_position(examples)
    assert counts == {0: 2, 3: 2, 5: 2}
