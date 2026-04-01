#!/usr/bin/env python3
"""Aggregate scored KV records into metrics tables for analysis and plotting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from litm_repro.analysis.aggregate import (
    aggregate_position_slices,
    aggregate_prompt_slices,
    compute_edge_middle_metrics,
)
from litm_repro.config import get_settings
from litm_repro.io_utils import iter_jsonl, write_json
from litm_repro.logging_utils import configure_logging, console_status, get_logger, log_event, utc_now_iso
from litm_repro.paths import ensure_output_dirs


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for metrics aggregation script.

    Returns:
        argparse.Namespace: Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Aggregate scored KV records into metric tables.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run identifier resolved from outputs/scored/<run_id>.jsonl.",
    )
    source_group.add_argument(
        "--scored-path",
        type=Path,
        default=None,
        help="Direct path to scored JSONL file.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Optional output root override (defaults to LITM_OUTPUT_DIR).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory for metrics tables.",
    )
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    return parser.parse_args()


def _resolve_paths(args: argparse.Namespace) -> tuple[str, Path, Path]:
    """Resolve run id, scored input path, and metrics output directory.

    Args:
        args: Parsed argument namespace.

    Returns:
        tuple[str, Path, Path]: ``(run_id, scored_path, output_dir)``.
    """
    settings = get_settings()
    output_root = (args.output_root or settings.output_root).resolve()
    ensure_output_dirs(output_root)

    if args.scored_path is not None:
        scored_path = args.scored_path.resolve()
        run_id = str(args.run_id) if args.run_id else scored_path.stem
    else:
        run_id = str(args.run_id)
        scored_path = (output_root / "scored" / f"{run_id}.jsonl").resolve()

    output_dir = (args.output_dir or (output_root / "metrics")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return run_id, scored_path, output_dir


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV with deterministic headers and value formatting.

    Args:
        path: CSV output path.
        rows: Table rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _derive_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _csv_cell(row.get(name)) for name in fieldnames})


def _derive_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    """Derive stable CSV field order from table rows.

    Args:
        rows: Table rows.

    Returns:
        list[str]: Stable fieldname sequence.
    """
    if not rows:
        return []

    ordered: list[str] = []
    seen: set[str] = set()
    for key in rows[0]:
        ordered.append(key)
        seen.add(key)
    for row in rows[1:]:
        for key in row:
            if key in seen:
                continue
            ordered.append(key)
            seen.add(key)
    return ordered


def _csv_cell(value: Any) -> Any:
    """Convert Python values into CSV-safe scalar cells.

    Args:
        value: Raw table value.

    Returns:
        Any: CSV-safe cell value.
    """
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=True, sort_keys=True)
    return value


def _write_json_mirror(path: Path, *, run_id: str, rows: list[dict[str, Any]]) -> None:
    """Write JSON mirror artifact for one table.

    Args:
        path: JSON output path.
        run_id: Run identifier.
        rows: Table rows.
    """
    write_json(
        path,
        {
            "run_id": run_id,
            "generated_at_utc": utc_now_iso(),
            "n_rows": len(rows),
            "rows": rows,
        },
    )


def main() -> int:
    """Execute metrics aggregation pipeline.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("aggregate_metrics")

    run_id, scored_path, output_dir = _resolve_paths(args)
    if not scored_path.exists():
        logger.error("Scored file not found: %s", scored_path)
        return 1

    log_event(logger, "Starting aggregation", run_id=run_id, scored_path=scored_path)
    with console_status(f"Aggregating metrics for {run_id}"):
        scored_records = list(iter_jsonl(scored_path, strict=True))
        position_rows = aggregate_position_slices(scored_records)
        breakpoint_rows = compute_edge_middle_metrics(position_rows)
        prompt_rows = aggregate_prompt_slices(scored_records)

    position_csv = (output_dir / f"{run_id}_position_curve.csv").resolve()
    breakpoint_csv = (output_dir / f"{run_id}_breakpoint_curve.csv").resolve()
    prompt_csv = (output_dir / f"{run_id}_prompt_comparison.csv").resolve()
    position_json = (output_dir / f"{run_id}_position_curve.json").resolve()
    breakpoint_json = (output_dir / f"{run_id}_breakpoint_curve.json").resolve()
    prompt_json = (output_dir / f"{run_id}_prompt_comparison.json").resolve()

    with console_status(f"Writing metric tables for {run_id}"):
        _write_csv(position_csv, position_rows)
        _write_csv(breakpoint_csv, breakpoint_rows)
        _write_csv(prompt_csv, prompt_rows)
        _write_json_mirror(position_json, run_id=run_id, rows=position_rows)
        _write_json_mirror(breakpoint_json, run_id=run_id, rows=breakpoint_rows)
        _write_json_mirror(prompt_json, run_id=run_id, rows=prompt_rows)

    payload = {
        "run_id": run_id,
        "scored_path": str(scored_path),
        "position_curve_csv_path": str(position_csv),
        "breakpoint_curve_csv_path": str(breakpoint_csv),
        "prompt_comparison_csv_path": str(prompt_csv),
        "position_curve_json_path": str(position_json),
        "breakpoint_curve_json_path": str(breakpoint_json),
        "prompt_comparison_json_path": str(prompt_json),
        "n_position_rows": len(position_rows),
        "n_breakpoint_rows": len(breakpoint_rows),
        "n_prompt_rows": len(prompt_rows),
    }
    log_event(
        logger,
        "Aggregation completed",
        run_id=run_id,
        n_position_rows=len(position_rows),
        n_breakpoint_rows=len(breakpoint_rows),
        n_prompt_rows=len(prompt_rows),
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
