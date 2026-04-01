#!/usr/bin/env python3
"""Inspect raw KV assets, validate records, and write inspection manifest."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from litm_repro.config import get_settings
from litm_repro.data.kv_schema import RawKvExample, build_canonical_example
from litm_repro.hashing import sha256_file
from litm_repro.io_utils import iter_jsonl_with_line_numbers, write_json
from litm_repro.logging_utils import configure_logging, get_logger, utc_now_iso
from litm_repro.paths import build_data_paths, ensure_data_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect and validate KV retrieval raw assets.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory with raw official assets (default: data/raw/litm/official).",
    )
    parser.add_argument(
        "--glob",
        default="kv-retrieval-*_keys.jsonl.gz",
        help="Glob pattern for files to inspect inside input directory.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Inspection manifest output path (default: data/manifests/inspection_<timestamp>.json).",
    )
    parser.add_argument(
        "--export-canonical",
        action="store_true",
        help="Write canonical normalized JSONL files for valid examples.",
    )
    parser.add_argument(
        "--canonical-dir",
        type=Path,
        default=None,
        help="Directory for canonical output files (default: data/generated/kv/official_canonical).",
    )
    parser.add_argument(
        "--max-error-examples",
        type=int,
        default=50,
        help="Maximum number of error examples stored per file.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Python logging level.",
    )
    return parser.parse_args()


def timestamp_slug() -> str:
    """Build filesystem-friendly UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def percentile(values: list[float], quantile: float) -> float | None:
    """Compute percentile using linear interpolation."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return float(ordered[lower])
    fraction = index - lower
    return float(ordered[lower] * (1 - fraction) + ordered[upper] * fraction)


def describe_distribution(values: list[float]) -> dict[str, float | int | None]:
    """Return summary statistics for numeric values."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p95": None,
        }
    return {
        "count": len(values),
        "min": float(min(values)),
        "max": float(max(values)),
        "mean": float(statistics.fmean(values)),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
    }


def estimate_context_chars(raw_example: RawKvExample) -> int:
    """Approximate context size as number of characters in serialized KV list."""
    return sum(len(key) + len(value) + 4 for key, value in raw_example.ordered_kv_records)


def canonical_filename(raw_path: Path) -> str:
    """Build canonical filename from raw asset filename."""
    name = raw_path.name
    if name.endswith(".jsonl.gz"):
        base = name[: -len(".jsonl.gz")]
    elif name.endswith(".jsonl"):
        base = name[: -len(".jsonl")]
    else:
        base = raw_path.stem
    return f"{base}.canonical.jsonl"


def inspect_one_file(
    path: Path,
    *,
    export_canonical: bool,
    canonical_dir: Path,
    max_error_examples: int,
    logger_name: str,
) -> dict[str, Any]:
    """Inspect one raw file and return summary payload."""
    logger = get_logger(logger_name)

    file_hash = sha256_file(path)
    raw_record_count = 0
    valid_record_count = 0

    top_level_union: set[str] = set()
    top_level_intersection: set[str] | None = None
    top_level_counter: Counter[str] = Counter()

    num_keys_counter: Counter[int] = Counter()
    gold_index_counter: Counter[int] = Counter()
    context_chars_values: list[float] = []
    context_token_est_values: list[float] = []
    error_examples: list[dict[str, Any]] = []
    error_type_counter: Counter[str] = Counter()

    canonical_path = canonical_dir / canonical_filename(path)
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_handle = canonical_path.open("wt", encoding="utf-8") if export_canonical else None
    canonical_written = 0

    try:
        for line_no, payload in iter_jsonl_with_line_numbers(path, strict=True):
            raw_record_count += 1
            keys = set(payload.keys())
            top_level_union.update(keys)
            top_level_counter.update(keys)
            top_level_intersection = keys if top_level_intersection is None else top_level_intersection & keys

            try:
                raw_example = RawKvExample.model_validate(payload)
                gold_index, _ = raw_example.locate_gold()
                canonical_example = build_canonical_example(
                    raw_example,
                    source="official",
                    metadata={"asset_file": path.name},
                )
            except ValidationError as exc:
                error_type = "schema_validation_error"
                error_message = str(exc)
            except ValueError as exc:
                error_type = "gold_validation_error"
                error_message = str(exc)
            except Exception as exc:
                error_type = "unexpected_error"
                error_message = str(exc)
            else:
                valid_record_count += 1
                num_keys = len(raw_example.ordered_kv_records)
                num_keys_counter[num_keys] += 1
                gold_index_counter[gold_index] += 1
                context_chars = estimate_context_chars(raw_example)
                context_chars_values.append(float(context_chars))
                context_token_est_values.append(float(context_chars) / 4.0)

                if canonical_handle is not None:
                    canonical_handle.write(
                        json.dumps(canonical_example.model_dump(), ensure_ascii=True, sort_keys=True)
                    )
                    canonical_handle.write("\n")
                    canonical_written += 1
                continue

            error_type_counter[error_type] += 1
            if len(error_examples) < max_error_examples:
                error_examples.append(
                    {
                        "line_no": line_no,
                        "error_type": error_type,
                        "error_message": error_message,
                    }
                )
    finally:
        if canonical_handle is not None:
            canonical_handle.close()

    validation_ok = raw_record_count == valid_record_count
    summary = {
        "filename": path.name,
        "path": str(path.resolve()),
        "sha256": file_hash,
        "raw_record_count": raw_record_count,
        "valid_record_count": valid_record_count,
        "validation_ok": validation_ok,
        "schema_summary": {
            "top_level_keys_union": sorted(top_level_union),
            "top_level_keys_intersection": sorted(top_level_intersection or []),
            "top_level_key_presence_count": dict(sorted(top_level_counter.items())),
        },
        "num_keys_distribution": dict(sorted(num_keys_counter.items())),
        "gold_index_distribution": dict(sorted(gold_index_counter.items())),
        "approx_context_chars": describe_distribution(context_chars_values),
        "approx_context_tokens_est": describe_distribution(context_token_est_values),
        "error_type_counts": dict(sorted(error_type_counter.items())),
        "error_examples": error_examples,
        "canonical_output_path": str(canonical_path.resolve()) if export_canonical else None,
        "canonical_records_written": canonical_written if export_canonical else 0,
    }

    logger.info(
        "Inspected %s | raw=%s valid=%s errors=%s",
        path.name,
        raw_record_count,
        valid_record_count,
        raw_record_count - valid_record_count,
    )
    return summary


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("inspect_data")
    settings = get_settings()

    ensure_data_dirs(settings.data_root)
    data_paths = build_data_paths(settings.data_root)
    input_dir = (args.input_dir or (data_paths["raw_litm"] / "official")).resolve()
    canonical_dir = (args.canonical_dir or (data_paths["generated_kv"] / "official_canonical")).resolve()
    manifests_dir = data_paths["manifests"]
    manifests_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        logger.error("Input directory does not exist: %s", input_dir)
        return 1

    files = sorted(input_dir.glob(args.glob))
    if not files:
        logger.error("No files matched pattern '%s' in %s", args.glob, input_dir)
        return 1

    logger.info("Starting data inspection | input=%s | files=%s", input_dir, len(files))
    file_summaries: list[dict[str, Any]] = []
    any_validation_failure = False
    total_raw = 0
    total_valid = 0

    for path in files:
        summary = inspect_one_file(
            path,
            export_canonical=args.export_canonical,
            canonical_dir=canonical_dir,
            max_error_examples=args.max_error_examples,
            logger_name="inspect_data",
        )
        file_summaries.append(summary)
        total_raw += summary["raw_record_count"]
        total_valid += summary["valid_record_count"]
        if not summary["validation_ok"]:
            any_validation_failure = True

    inspection_manifest = {
        "manifest_version": "1.0",
        "schema_version": "inspection_manifest_v1",
        "stage": "stage_1_inspect_data",
        "created_at_utc": utc_now_iso(),
        "input_dir": str(input_dir),
        "glob": args.glob,
        "export_canonical": args.export_canonical,
        "canonical_dir": str(canonical_dir) if args.export_canonical else None,
        "files": file_summaries,
        "totals": {
            "files_inspected": len(file_summaries),
            "raw_record_count": total_raw,
            "valid_record_count": total_valid,
            "invalid_record_count": total_raw - total_valid,
            "all_valid": not any_validation_failure,
        },
    }

    default_output = manifests_dir / f"inspection_{timestamp_slug()}.json"
    output_path = (args.output_path or default_output).resolve()
    latest_path = manifests_dir / "inspection_latest.json"
    write_json(output_path, inspection_manifest)
    write_json(latest_path, inspection_manifest)

    logger.info("Wrote inspection manifest: %s", output_path)
    logger.info("Updated latest inspection manifest: %s", latest_path)
    logger.info(
        "Inspection totals | raw=%s valid=%s invalid=%s",
        total_raw,
        total_valid,
        total_raw - total_valid,
    )

    return 0 if not any_validation_failure else 2


if __name__ == "__main__":
    raise SystemExit(main())
