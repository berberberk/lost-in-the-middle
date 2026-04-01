"""Streaming loaders for KV retrieval assets."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator

from litm_repro.data.kv_schema import CanonicalKvExample, RawKvExample, build_canonical_example
from litm_repro.io_utils import iter_jsonl

NUM_KEYS_PATTERN = re.compile(r"(\d+)_keys")


def infer_num_keys_from_filename(path: Path) -> int | None:
    """Infer number of keys from standard filename pattern."""
    match = NUM_KEYS_PATTERN.search(path.name)
    if not match:
        return None
    return int(match.group(1))


def iter_raw_kv_examples(path: Path, *, strict: bool = True) -> Iterator[RawKvExample]:
    """Yield validated raw examples from JSONL/JSONL.GZ asset file."""
    for payload in iter_jsonl(path, strict=strict):
        yield RawKvExample.model_validate(payload)


def iter_canonical_kv_examples(
    path: Path,
    *,
    strict: bool = True,
    source: str = "official",
    metadata: dict[str, Any] | None = None,
) -> Iterator[CanonicalKvExample]:
    """Yield canonicalized examples from raw asset file."""
    for raw_example in iter_raw_kv_examples(path, strict=strict):
        yield build_canonical_example(
            raw_example,
            source=source,
            metadata=metadata,
        )
