"""Tests for KV schema validation and canonicalization edge cases."""

from __future__ import annotations

import pytest

from litm_repro.data.kv_schema import RawKvExample, build_canonical_example


def test_raw_kv_example_rejects_duplicate_gold_key_occurrences() -> None:
    with pytest.raises(ValueError, match="Expected key to appear once"):
        build_canonical_example(
            RawKvExample.model_validate(
                {
                    "ordered_kv_records": [
                        ("k1", "v1"),
                        ("k2", "v2"),
                        ("k1", "v3"),
                    ],
                    "key": "k1",
                    "value": "v1",
                }
            ),
            source="official",
        )


def test_raw_kv_example_rejects_missing_gold_key() -> None:
    with pytest.raises(ValueError, match="Expected key to appear once"):
        build_canonical_example(
            {
                "ordered_kv_records": [
                    ("k1", "v1"),
                    ("k2", "v2"),
                ],
                "key": "k3",
                "value": "v3",
            },
            source="official",
        )


def test_raw_kv_example_rejects_gold_value_mismatch() -> None:
    with pytest.raises(ValueError, match="mapped value does not match"):
        build_canonical_example(
            {
                "ordered_kv_records": [
                    ("k1", "v1"),
                    ("k2", "v2"),
                ],
                "key": "k2",
                "value": "wrong",
            },
            source="official",
        )
