#!/usr/bin/env python3
"""Generate synthetic KV datasets and write generation manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from litm_repro.config import get_settings
from litm_repro.data.kv_generator import build_generation_manifest, write_generated_dataset
from litm_repro.io_utils import write_json
from litm_repro.logging_utils import configure_logging, get_logger
from litm_repro.paths import build_data_paths, ensure_data_dirs


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic KV retrieval datasets.")
    parser.add_argument("--num-keys", type=int, required=True, help="Number of KV pairs per example.")
    parser.add_argument("--num-examples", type=int, required=True, help="Number of examples to generate.")
    parser.add_argument("--seed", type=int, required=True, help="Random seed for deterministic generation.")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output path for canonical generated JSONL dataset.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Manifest output path (default: data/manifests/generated_<timestamp>.json).",
    )
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.num_keys <= 0:
        raise ValueError(f"--num-keys must be > 0, got {args.num_keys}.")
    if args.num_examples <= 0:
        raise ValueError(f"--num-examples must be > 0, got {args.num_examples}.")


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("generate_kv_data")

    try:
        _validate_args(args)
    except ValueError as exc:
        logger.error(str(exc))
        return 1

    settings = get_settings()
    ensure_data_dirs(settings.data_root)
    data_paths = build_data_paths(settings.data_root)

    output_path = args.output_path or (
        data_paths["generated_kv"]
        / f"generated_{args.num_keys}_keys_{args.num_examples}_seed{args.seed}.jsonl"
    )
    output_path = output_path.resolve()

    logger.info(
        "Generating KV data | num_keys=%s | num_examples=%s | seed=%s | output=%s",
        args.num_keys,
        args.num_examples,
        args.seed,
        output_path,
    )
    result = write_generated_dataset(
        num_keys=args.num_keys,
        num_examples=args.num_examples,
        seed=args.seed,
        output_path=output_path,
    )

    manifest = build_generation_manifest(
        num_keys=args.num_keys,
        num_examples=args.num_examples,
        seed=args.seed,
        output_path=output_path,
        output_sha256=result["output_sha256"],
        records_written=result["records_written"],
    )

    manifest_path = (
        args.manifest_path.resolve()
        if args.manifest_path
        else (data_paths["manifests"] / f"generated_{_timestamp_slug()}.json").resolve()
    )
    latest_manifest_path = (data_paths["manifests"] / "generated_latest.json").resolve()
    write_json(manifest_path, manifest)
    write_json(latest_manifest_path, manifest)

    logger.info("Generated records: %s", result["records_written"])
    logger.info("Dataset path: %s", output_path)
    logger.info("Manifest path: %s", manifest_path)
    logger.info("Latest manifest path: %s", latest_manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
