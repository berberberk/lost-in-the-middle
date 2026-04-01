"""Schemas and canonicalization helpers for KV retrieval data."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from litm_repro.hashing import stable_hash_json


class RawKvExample(BaseModel):
    """Raw KV example schema used by official assets."""

    ordered_kv_records: list[tuple[str, str]] = Field(min_length=1)
    key: str = Field(min_length=1)
    value: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_pairs_non_empty_strings(self) -> "RawKvExample":
        for index, (key, value) in enumerate(self.ordered_kv_records):
            if not key or not value:
                raise ValueError(f"ordered_kv_records[{index}] contains empty key or value.")
        return self

    def gold_indices(self) -> list[int]:
        """Return all indices where target key appears."""
        return [index for index, (key, _) in enumerate(self.ordered_kv_records) if key == self.key]

    def locate_gold(self) -> tuple[int, str]:
        """Locate the unique gold key and validate its value."""
        indices = self.gold_indices()
        if len(indices) != 1:
            raise ValueError(f"Expected key to appear once, found {len(indices)} occurrences.")
        gold_index = indices[0]
        found_value = self.ordered_kv_records[gold_index][1]
        if found_value != self.value:
            raise ValueError(
                "Gold key exists but mapped value does not match expected value "
                f"(expected={self.value}, found={found_value})."
            )
        return gold_index, found_value


class CanonicalKvPair(BaseModel):
    """Canonical representation of one key-value pair."""

    key: str = Field(min_length=1)
    value: str = Field(min_length=1)
    index: int = Field(ge=0)
    is_gold: bool = False


class CanonicalKvExample(BaseModel):
    """Canonical and validated KV example."""

    example_id: str = Field(min_length=1)
    source: Literal["official", "generated"]
    num_keys: int = Field(gt=0)
    gold_index: int = Field(ge=0)
    key: str = Field(min_length=1)
    value: str = Field(min_length=1)
    pairs: list[CanonicalKvPair] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_internal_consistency(self) -> "CanonicalKvExample":
        if self.num_keys != len(self.pairs):
            raise ValueError(
                f"num_keys={self.num_keys} does not match number of pairs={len(self.pairs)}."
            )
        if self.gold_index >= self.num_keys:
            raise ValueError("gold_index is out of range for num_keys.")

        gold_pairs = [pair for pair in self.pairs if pair.is_gold]
        if len(gold_pairs) != 1:
            raise ValueError(f"Expected exactly one gold pair, found {len(gold_pairs)}.")

        gold_pair = gold_pairs[0]
        if gold_pair.index != self.gold_index:
            raise ValueError("gold_index does not match the pair marked as gold.")
        if gold_pair.key != self.key or gold_pair.value != self.value:
            raise ValueError("Canonical gold pair does not match top-level key/value fields.")

        for expected_index, pair in enumerate(self.pairs):
            if pair.index != expected_index:
                raise ValueError(
                    f"Pair index mismatch at position {expected_index}: found {pair.index}."
                )
        return self


def build_canonical_example(
    raw: RawKvExample | dict[str, Any],
    *,
    source: Literal["official", "generated"] = "official",
    metadata: dict[str, Any] | None = None,
    example_id: str | None = None,
) -> CanonicalKvExample:
    """Convert raw KV example into canonical schema."""
    raw_example = raw if isinstance(raw, RawKvExample) else RawKvExample.model_validate(raw)
    gold_index, _ = raw_example.locate_gold()

    pairs: list[CanonicalKvPair] = []
    for index, (key, value) in enumerate(raw_example.ordered_kv_records):
        pairs.append(
            CanonicalKvPair(
                key=key,
                value=value,
                index=index,
                is_gold=(index == gold_index),
            )
        )

    resolved_example_id = example_id or stable_hash_json(
        {
            "source": source,
            "ordered_kv_records": raw_example.ordered_kv_records,
            "key": raw_example.key,
            "value": raw_example.value,
        }
    )

    return CanonicalKvExample(
        example_id=resolved_example_id,
        source=source,
        num_keys=len(raw_example.ordered_kv_records),
        gold_index=gold_index,
        key=raw_example.key,
        value=raw_example.value,
        pairs=pairs,
        metadata=metadata or {},
    )
