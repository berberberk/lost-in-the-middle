#!/usr/bin/env python3
"""Score prediction artifacts and produce per-example evaluation records."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from litm_repro.analysis.scoring import score_prediction_records
from litm_repro.config import get_settings
from litm_repro.io_utils import iter_jsonl, write_jsonl
from litm_repro.logging_utils import configure_logging, console_status, get_logger, log_event
from litm_repro.paths import ensure_output_dirs


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for prediction scoring.

    Returns:
        argparse.Namespace: Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Score KV prediction records.")
    locator_group = parser.add_mutually_exclusive_group(required=True)
    locator_group.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run identifier to resolve predictions from outputs/predictions/<run_id>.jsonl.",
    )
    locator_group.add_argument(
        "--predictions-path",
        type=Path,
        default=None,
        help="Direct path to predictions JSONL file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Optional scored JSONL output path.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Optional output root override (defaults to LITM_OUTPUT_DIR).",
    )
    parser.add_argument(
        "--no-reparse",
        action="store_true",
        help="Disable re-parsing fallback for records with missing parsed values.",
    )
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    return parser.parse_args()


def _resolve_paths(args: argparse.Namespace) -> tuple[str, Path, Path, Path]:
    """Resolve run id, input, and output paths from CLI arguments.

    Args:
        args: Parsed argument namespace.

    Returns:
        tuple[str, Path, Path, Path]: ``(run_id, predictions_path, scored_path, output_root)``.
    """
    settings = get_settings()
    output_root = (args.output_root or settings.output_root).resolve()
    ensure_output_dirs(output_root)

    if args.predictions_path is not None:
        predictions_path = args.predictions_path.resolve()
        run_id = args.run_id or predictions_path.stem
    else:
        run_id = str(args.run_id)
        predictions_path = (output_root / "predictions" / f"{run_id}.jsonl").resolve()

    if args.output_path is not None:
        scored_path = args.output_path.resolve()
    else:
        scored_path = (output_root / "scored" / f"{run_id}.jsonl").resolve()
    return run_id, predictions_path, scored_path, output_root


def main() -> int:
    """Run scoring pipeline for one prediction artifact.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("score_kv_predictions")

    run_id, predictions_path, scored_path, _ = _resolve_paths(args)
    if not predictions_path.exists():
        logger.error("Predictions file not found: %s", predictions_path)
        return 1

    log_event(logger, "Starting scoring", run_id=run_id, predictions_path=predictions_path)
    with console_status(f"Scoring predictions for {run_id}"):
        records = list(iter_jsonl(predictions_path, strict=True))
        scored_records, summary = score_prediction_records(
            records,
            reparse_missing=not args.no_reparse,
        )

    for record in scored_records:
        if not record.get("run_id"):
            record["run_id"] = run_id

    with console_status(f"Writing scored records for {run_id}"):
        write_jsonl(scored_path, scored_records)

    payload = asdict(summary)
    payload.update(
        {
            "run_id": run_id,
            "predictions_path": str(predictions_path),
            "scored_path": str(scored_path),
        }
    )
    log_event(
        logger,
        "Scoring completed",
        run_id=run_id,
        n_examples=summary.n_examples,
        accuracy_em=f"{summary.accuracy_em:.3f}",
        scored_path=scored_path,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
