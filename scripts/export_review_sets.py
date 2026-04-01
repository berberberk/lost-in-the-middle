#!/usr/bin/env python3
"""Export sampled manual-review sets from scored records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from litm_repro.analysis.slices import build_manual_review_sets, write_manual_review_artifacts
from litm_repro.config import get_settings
from litm_repro.io_utils import iter_jsonl
from litm_repro.logging_utils import configure_logging, console_status, get_logger, log_event
from litm_repro.paths import ensure_output_dirs


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for manual-review export.

    Returns:
        argparse.Namespace: Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Export sampled manual-review sets.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", type=str, default=None, help="Run id resolved from outputs/scored.")
    source.add_argument("--scored-path", type=Path, default=None, help="Direct scored JSONL path.")
    parser.add_argument("--output-root", type=Path, default=None, help="Optional output root override.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional review-set output directory.")
    parser.add_argument("--sample-size", type=int, default=20, help="Maximum rows per review slice.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Python logging level.")
    return parser.parse_args()


def _resolve_paths(args: argparse.Namespace) -> tuple[str, Path, Path]:
    """Resolve run id, scored path, and output directory.

    Args:
        args: Parsed CLI args.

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

    output_dir = (args.output_dir or (output_root / "reports" / "review_sets")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return run_id, scored_path, output_dir


def main() -> int:
    """Execute manual-review set export pipeline.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("export_review_sets")

    run_id, scored_path, output_dir = _resolve_paths(args)
    if not scored_path.exists():
        logger.error("Scored file not found: %s", scored_path)
        return 1

    if args.sample_size <= 0:
        logger.error("--sample-size must be > 0, got %s", args.sample_size)
        return 1

    log_event(logger, "Starting review-set export", run_id=run_id, scored_path=scored_path)
    with console_status(f"Sampling review sets for {run_id}"):
        scored_records = list(iter_jsonl(scored_path, strict=True))
        review_sets = build_manual_review_sets(
            scored_records,
            sample_size=args.sample_size,
            seed=args.seed,
        )
        csv_paths, markdown_path = write_manual_review_artifacts(
            run_id=run_id,
            review_sets=review_sets,
            output_dir=output_dir,
        )

    payload = {
        "run_id": run_id,
        "scored_path": str(scored_path),
        "sample_size": args.sample_size,
        "seed": args.seed,
        "csv_paths": {name: str(path) for name, path in csv_paths.items()},
        "markdown_path": str(markdown_path),
    }
    log_event(logger, "Review-set export completed", run_id=run_id, markdown_path=markdown_path)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
