"""Tests for inference batching utility helpers."""

from __future__ import annotations

from litm_repro.inference.batching import build_adaptive_batches, chunk_records, flatten_batches


def test_chunk_records_splits_sequence_by_fixed_size() -> None:
    chunks = chunk_records(list(range(7)), batch_size=3)
    assert chunks == [[0, 1, 2], [3, 4, 5], [6]]


def test_build_adaptive_batches_respects_target_tokens_budget() -> None:
    records = [
        {"id": "a", "tokens": 10},
        {"id": "b", "tokens": 20},
        {"id": "c", "tokens": 15},
        {"id": "d", "tokens": 25},
    ]
    batches = build_adaptive_batches(
        records,
        target_tokens_per_batch=30,
        estimate_tokens=lambda item: int(item["tokens"]),
    )

    # 10+20 fits, then 15, then 25.
    assert [[record["id"] for record in batch] for batch in batches] == [
        ["a", "b"],
        ["c"],
        ["d"],
    ]


def test_flatten_batches_restores_original_order() -> None:
    batches = [[{"id": "x"}, {"id": "y"}], [{"id": "z"}]]
    flattened = flatten_batches(batches)
    assert [item["id"] for item in flattened] == ["x", "y", "z"]
