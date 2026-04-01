"""Batching utilities for inference scheduling and token-aware chunking."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

T = TypeVar("T")


def chunk_records(records: list[T], *, batch_size: int) -> list[list[T]]:
    """Split records into fixed-size chunks.

    Args:
        records: Input record list.
        batch_size: Maximum number of records per chunk.

    Returns:
        list[list[T]]: Ordered list of record chunks.

    Raises:
        ValueError: If ``batch_size`` is not positive.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}.")
    return [records[index : index + batch_size] for index in range(0, len(records), batch_size)]


def build_adaptive_batches(
    records: Iterable[T],
    *,
    target_tokens_per_batch: int,
    estimate_tokens: Callable[[T], int],
) -> list[list[T]]:
    """Build token-aware batches bounded by target token budget.

    Args:
        records: Input records in processing order.
        target_tokens_per_batch: Target token budget per batch.
        estimate_tokens: Function returning estimated token count per record.

    Returns:
        list[list[T]]: Ordered list of adaptive batches.

    Raises:
        ValueError: If ``target_tokens_per_batch`` is not positive.
    """
    if target_tokens_per_batch <= 0:
        raise ValueError(
            "target_tokens_per_batch must be > 0, "
            f"got {target_tokens_per_batch}."
        )

    batches: list[list[T]] = []
    current_batch: list[T] = []
    current_tokens = 0

    for record in records:
        estimated = max(0, int(estimate_tokens(record)))
        # Always keep at least one record per batch even if one record exceeds budget.
        if current_batch and current_tokens + estimated > target_tokens_per_batch:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0

        current_batch.append(record)
        current_tokens += estimated

    if current_batch:
        batches.append(current_batch)
    return batches


def flatten_batches(batches: Iterable[Iterable[T]]) -> list[T]:
    """Flatten nested batches back into one ordered list.

    Args:
        batches: Nested iterable of record batches.

    Returns:
        list[T]: Flattened records preserving order.
    """
    flattened: list[T] = []
    for batch in batches:
        flattened.extend(batch)
    return flattened

