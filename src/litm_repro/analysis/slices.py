"""Slice builders for manual review and qualitative failure analysis."""

from __future__ import annotations

import csv
from pathlib import Path
import random
from typing import Any


def build_manual_review_sets(
    scored_records: list[dict[str, Any]],
    *,
    sample_size: int = 20,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic manual-review slices from scored records.

    The output matches the reproduction-plan qualitative analysis buckets:
    random correct, random incorrect, middle failures, and edge successes.

    Args:
        scored_records: Scored record dictionaries.
        sample_size: Maximum size for each slice.
        seed: Random seed used for deterministic sampling.

    Returns:
        dict[str, list[dict[str, Any]]]: Mapping from slice name to sampled rows.
    """
    if sample_size <= 0:
        raise ValueError(f"sample_size must be > 0, got {sample_size}.")

    normalized = [dict(record) for record in scored_records]
    correct_examples = [record for record in normalized if _is_exact(record)]
    incorrect_examples = [record for record in normalized if not _is_exact(record)]
    middle_failures = [record for record in incorrect_examples if _is_middle_position(record)]
    edge_successes = [record for record in correct_examples if _is_edge_position(record)]

    rng = random.Random(seed)
    return {
        "correct_examples": _sample_records(correct_examples, sample_size=sample_size, rng=rng),
        "incorrect_examples": _sample_records(incorrect_examples, sample_size=sample_size, rng=rng),
        "middle_position_failures": _sample_records(middle_failures, sample_size=sample_size, rng=rng),
        "edge_position_successes": _sample_records(edge_successes, sample_size=sample_size, rng=rng),
    }


def write_manual_review_artifacts(
    *,
    run_id: str,
    review_sets: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> tuple[dict[str, Path], Path]:
    """Write review sets to CSV and markdown artifacts.

    Args:
        run_id: Run identifier.
        review_sets: Review-set mapping from ``build_manual_review_sets``.
        output_dir: Output directory for generated files.

    Returns:
        tuple[dict[str, Path], Path]: Mapping of CSV paths and markdown path.
    """
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_paths: dict[str, Path] = {}
    for set_name, rows in review_sets.items():
        csv_path = output_dir / f"{run_id}_{set_name}.csv"
        _write_csv(csv_path, rows)
        csv_paths[set_name] = csv_path

    markdown_path = output_dir / f"{run_id}_manual_review_sets.md"
    markdown_path.write_text(
        _build_review_markdown(run_id=run_id, review_sets=review_sets, csv_paths=csv_paths),
        encoding="utf-8",
    )
    return csv_paths, markdown_path


def _sample_records(
    records: list[dict[str, Any]],
    *,
    sample_size: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample records deterministically by stable example ordering.

    Args:
        records: Candidate records.
        sample_size: Maximum sample size.
        rng: Deterministic random generator.

    Returns:
        list[dict[str, Any]]: Sampled records.
    """
    if len(records) <= sample_size:
        return _stable_sort(records)
    sorted_records = _stable_sort(records)
    indices = sorted(rng.sample(range(len(sorted_records)), sample_size))
    return [sorted_records[index] for index in indices]


def _stable_sort(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort records by stable keys for deterministic behavior.

    Args:
        records: Record list to sort.

    Returns:
        list[dict[str, Any]]: Sorted records.
    """
    return sorted(
        records,
        key=lambda record: (
            str(record.get("run_id", "")),
            int(record.get("num_keys", -1)),
            int(record.get("gold_index", -1)),
            str(record.get("example_id", "")),
        ),
    )


def _is_exact(record: dict[str, Any]) -> bool:
    """Check exact-match flag on scored records.

    Args:
        record: Scored record.

    Returns:
        bool: ``True`` when record is exact match.
    """
    return bool(record.get("is_exact_match", False))


def _is_edge_position(record: dict[str, Any]) -> bool:
    """Check whether record belongs to edge positions for its context size.

    Args:
        record: Scored record.

    Returns:
        bool: ``True`` for first or last position.
    """
    num_keys = _as_int(record.get("num_keys"))
    gold_index = _as_int(record.get("gold_index"))
    if num_keys <= 0:
        return False
    return gold_index in {0, num_keys - 1}


def _is_middle_position(record: dict[str, Any]) -> bool:
    """Check whether record belongs to non-edge positions.

    Args:
        record: Scored record.

    Returns:
        bool: ``True`` for non-edge positions.
    """
    num_keys = _as_int(record.get("num_keys"))
    gold_index = _as_int(record.get("gold_index"))
    if num_keys <= 0:
        return False
    return gold_index not in {0, num_keys - 1}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write row dictionaries to CSV file.

    Args:
        path: Output CSV path.
        rows: Row dictionaries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _derive_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _derive_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    """Derive deterministic field order for CSV writing.

    Args:
        rows: Row dictionaries.

    Returns:
        list[str]: Fieldname list.
    """
    if not rows:
        return ["example_id"]
    ordered: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key in seen:
                continue
            ordered.append(key)
            seen.add(key)
    return ordered


def _build_review_markdown(
    *,
    run_id: str,
    review_sets: dict[str, list[dict[str, Any]]],
    csv_paths: dict[str, Path],
) -> str:
    """Build markdown text summarizing manual review sets.

    Args:
        run_id: Run identifier.
        review_sets: Sampled review sets.
        csv_paths: Written CSV artifact paths.

    Returns:
        str: Markdown report text.
    """
    lines: list[str] = []
    lines.append(f"# Manual Review Sets: {run_id}\n")
    lines.append("\nThis file lists sampled qualitative slices for manual inspection.\n")
    lines.append("\n## Inventory\n")
    for set_name, rows in review_sets.items():
        lines.append(f"- `{set_name}`: {len(rows)} rows ({csv_paths[set_name].resolve()})\n")
    lines.append("\n## Preview\n")
    for set_name, rows in review_sets.items():
        lines.append(f"\n### {set_name}\n")
        if not rows:
            lines.append("- No rows available.\n")
            continue
        lines.append("| example_id | gold_index | failure_category | is_exact_match |\n")
        lines.append("| --- | ---: | --- | --- |\n")
        for row in rows[:10]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row.get("example_id", "")),
                        str(row.get("gold_index", "")),
                        str(row.get("failure_category", "")),
                        str(bool(row.get("is_exact_match", False))),
                    ]
                )
                + " |\n"
            )
    return "".join(lines)


def _as_int(value: Any) -> int:
    """Convert value to integer with fallback.

    Args:
        value: Input value.

    Returns:
        int: Parsed integer or ``-1``.
    """
    if value is None or isinstance(value, bool):
        return -1
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1

