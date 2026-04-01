"""Synthetic KV dataset generation utilities."""

from __future__ import annotations

import random
import uuid
from pathlib import Path
from typing import Any, Iterator, Literal

from litm_repro.data.kv_schema import CanonicalKvExample, RawKvExample, build_canonical_example
from litm_repro.hashing import sha256_file
from litm_repro.io_utils import write_jsonl
from litm_repro.logging_utils import utc_now_iso

GENERATOR_VERSION = "local_v1"


def _validate_positive_int(name: str, value: int) -> None:
    """Validate that integer argument is positive."""
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}.")


def _random_uuid(rng: random.Random) -> str:
    """Generate deterministic UUID-like token from RNG state."""
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _random_unique_uuid_list(rng: random.Random, n: int) -> list[str]:
    """Generate list of unique UUID tokens."""
    values: list[str] = []
    seen: set[str] = set()
    while len(values) < n:
        token = _random_uuid(rng)
        if token in seen:
            continue
        seen.add(token)
        values.append(token)
    return values


def generate_raw_kv_example(num_keys: int, rng: random.Random) -> RawKvExample:
    """Generate one raw KV example with exactly one gold key occurrence."""
    _validate_positive_int("num_keys", num_keys)
    keys = _random_unique_uuid_list(rng, num_keys)
    values = _random_unique_uuid_list(rng, num_keys)
    ordered_kv_records = list(zip(keys, values))
    gold_index = rng.randrange(num_keys)
    key, value = ordered_kv_records[gold_index]
    return RawKvExample(
        ordered_kv_records=ordered_kv_records,
        key=key,
        value=value,
    )


def generate_kv_examples(
    num_keys: int,
    num_examples: int,
    seed: int,
    *,
    source: Literal["generated", "official"] = "generated",
    generator_version: str = GENERATOR_VERSION,
) -> Iterator[CanonicalKvExample]:
    """Generate canonical KV examples deterministically."""
    _validate_positive_int("num_keys", num_keys)
    _validate_positive_int("num_examples", num_examples)

    rng = random.Random(seed)
    for example_number in range(num_examples):
        raw_example = generate_raw_kv_example(num_keys=num_keys, rng=rng)
        metadata: dict[str, Any] = {
            "generator": generator_version,
            "seed": seed,
            "example_number": example_number,
            "num_examples": num_examples,
            "num_keys": num_keys,
            "prompt_family": "baseline-ready",
        }
        yield build_canonical_example(
            raw_example,
            source=source,
            metadata=metadata,
        )


def write_generated_dataset(
    *,
    num_keys: int,
    num_examples: int,
    seed: int,
    output_path: Path,
    source: Literal["generated", "official"] = "generated",
    generator_version: str = GENERATOR_VERSION,
) -> dict[str, Any]:
    """Generate canonical dataset and write it to JSONL."""
    examples = generate_kv_examples(
        num_keys=num_keys,
        num_examples=num_examples,
        seed=seed,
        source=source,
        generator_version=generator_version,
    )
    records_written = write_jsonl(output_path, (example.model_dump() for example in examples))
    output_sha256 = sha256_file(output_path)
    return {
        "num_keys": num_keys,
        "num_examples": num_examples,
        "seed": seed,
        "source": source,
        "generator_version": generator_version,
        "records_written": records_written,
        "output_path": str(output_path.resolve()),
        "output_sha256": output_sha256,
        "created_at_utc": utc_now_iso(),
    }


def build_generation_manifest(
    *,
    num_keys: int,
    num_examples: int,
    seed: int,
    output_path: Path,
    output_sha256: str,
    records_written: int,
    source: Literal["generated", "official"] = "generated",
    generator_version: str = GENERATOR_VERSION,
) -> dict[str, Any]:
    """Build generation manifest payload."""
    return {
        "manifest_version": "1.0",
        "schema_version": "generation_manifest_v1",
        "stage": "stage_2_generate_kv_data",
        "created_at_utc": utc_now_iso(),
        "generator_version": generator_version,
        "source": source,
        "num_keys": num_keys,
        "num_examples": num_examples,
        "seed": seed,
        "records_written": records_written,
        "output_path": str(output_path.resolve()),
        "output_sha256": output_sha256,
    }
