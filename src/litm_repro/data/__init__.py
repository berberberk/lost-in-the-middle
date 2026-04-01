"""Data layer for KV retrieval experiments."""

from litm_repro.data.kv_generator import (
    build_generation_manifest,
    generate_kv_examples,
    write_generated_dataset,
)
from litm_repro.data.kv_loader import iter_raw_kv_examples
from litm_repro.data.kv_schema import CanonicalKvExample, RawKvExample, build_canonical_example
from litm_repro.data.kv_subsets import (
    breakpoint_positions_for_num_keys,
    build_multi_position_subset,
    build_position_slice,
    count_examples_by_position,
    default_positions_for_num_keys,
)

__all__ = [
    "CanonicalKvExample",
    "RawKvExample",
    "breakpoint_positions_for_num_keys",
    "build_generation_manifest",
    "build_canonical_example",
    "build_multi_position_subset",
    "build_position_slice",
    "count_examples_by_position",
    "default_positions_for_num_keys",
    "generate_kv_examples",
    "iter_raw_kv_examples",
    "write_generated_dataset",
]
