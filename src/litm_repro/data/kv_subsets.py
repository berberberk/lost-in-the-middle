"""Subset-building helpers for KV retrieval evaluation slices."""

from __future__ import annotations

import random
from typing import Any, Iterable

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.hashing import stable_hash_json


def default_positions_for_num_keys(num_keys: int) -> list[int]:
    """Return five standard positional sweep indices for a given context size."""
    if num_keys <= 1:
        raise ValueError(f"num_keys must be > 1, got {num_keys}.")
    last = num_keys - 1
    positions = [0, last // 4, last // 2, (3 * last) // 4, last]
    return sorted(set(positions))


def breakpoint_positions_for_num_keys(num_keys: int) -> list[int]:
    """Return edge-middle-edge positions for breakpoint experiments."""
    if num_keys <= 1:
        raise ValueError(f"num_keys must be > 1, got {num_keys}.")
    last = num_keys - 1
    return [0, last // 2, last]


def _normalize_examples(examples: Iterable[CanonicalKvExample | dict[str, Any]]) -> list[CanonicalKvExample]:
    """Validate and normalize incoming examples."""
    normalized: list[CanonicalKvExample] = []
    for example in examples:
        if isinstance(example, CanonicalKvExample):
            normalized.append(example)
        else:
            normalized.append(CanonicalKvExample.model_validate(example))
    return normalized


def count_examples_by_position(examples: Iterable[CanonicalKvExample | dict[str, Any]]) -> dict[int, int]:
    """Count examples per gold index."""
    counts: dict[int, int] = {}
    for example in _normalize_examples(examples):
        counts[example.gold_index] = counts.get(example.gold_index, 0) + 1
    return dict(sorted(counts.items()))


def build_position_slice(
    examples: Iterable[CanonicalKvExample | dict[str, Any]],
    *,
    gold_index: int,
    n_examples: int,
    seed: int,
    allow_reposition: bool = False,
) -> list[CanonicalKvExample]:
    """Sample deterministic subset of examples for one target gold index."""
    if n_examples <= 0:
        raise ValueError(f"n_examples must be > 0, got {n_examples}.")
    normalized_examples = _normalize_examples(examples)
    candidates = [item for item in normalized_examples if item.gold_index == gold_index]
    if len(candidates) < n_examples:
        if not allow_reposition:
            raise ValueError(
                f"Not enough examples for gold_index={gold_index}: required {n_examples}, found {len(candidates)}."
            )
        if len(normalized_examples) < n_examples:
            raise ValueError(
                f"Not enough total examples for reposition fallback: required {n_examples}, "
                f"found {len(normalized_examples)}."
            )

        normalized_examples = sorted(normalized_examples, key=lambda item: item.example_id)
        rng = random.Random(seed)
        selected_source_examples = rng.sample(normalized_examples, n_examples)
        repositioned = [_reposition_example(example, target_index=gold_index) for example in selected_source_examples]
        repositioned.sort(key=lambda item: item.example_id)
        return repositioned

    candidates = sorted(candidates, key=lambda item: item.example_id)
    rng = random.Random(seed)
    selected = rng.sample(candidates, n_examples)
    selected.sort(key=lambda item: item.example_id)
    return selected


def build_multi_position_subset(
    *,
    examples: Iterable[CanonicalKvExample | dict[str, Any]],
    positions: list[int],
    n_per_position: int,
    seed: int,
    subset_name: str,
    slice_name: str,
    source_file: str,
    allow_reposition: bool = False,
) -> list[dict[str, Any]]:
    """Build a balanced subset across multiple positions."""
    if not positions:
        raise ValueError("positions list must not be empty.")
    if n_per_position <= 0:
        raise ValueError(f"n_per_position must be > 0, got {n_per_position}.")

    normalized_examples = _normalize_examples(examples)
    seed_rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for position in positions:
        slice_seed = seed_rng.randrange(0, 2**32)
        selected = build_position_slice(
            normalized_examples,
            gold_index=position,
            n_examples=n_per_position,
            seed=slice_seed,
            allow_reposition=allow_reposition,
        )
        for example in selected:
            payload = example.model_dump()
            payload["subset_name"] = subset_name
            payload["slice_name"] = slice_name
            payload["source_file"] = source_file
            payload["sample_seed"] = seed
            records.append(payload)

    records.sort(key=lambda item: (item["gold_index"], item["example_id"]))
    return records


def _reposition_example(example: CanonicalKvExample, *, target_index: int) -> CanonicalKvExample:
    """Rebuild one example so that the gold pair appears at target index."""
    if target_index < 0 or target_index >= example.num_keys:
        raise ValueError(
            f"target_index must be within [0, {example.num_keys - 1}], got {target_index}."
        )

    ordered_pairs = [(pair.key, pair.value) for pair in example.pairs]
    gold_pair = ordered_pairs.pop(example.gold_index)
    ordered_pairs.insert(target_index, gold_pair)

    metadata = dict(example.metadata)
    metadata["repositioned_from_index"] = example.gold_index

    new_example_id = stable_hash_json(
        {
            "base_example_id": example.example_id,
            "target_index": target_index,
        }
    )
    return build_canonical_example(
        {
            "ordered_kv_records": ordered_pairs,
            "key": example.key,
            "value": example.value,
        },
        source=example.source,
        metadata=metadata,
        example_id=new_example_id,
    )
