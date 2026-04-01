#!/usr/bin/env python3
"""Run batch inference for multiple experiment manifests."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from litm_repro.config import get_settings
from litm_repro.inference.runner import RunSummary, run_inference
from litm_repro.io_utils import write_json
from litm_repro.logging_utils import configure_logging, get_logger, utc_now_iso
from litm_repro.paths import PROJECT_ROOT, ensure_output_dirs


@dataclass(frozen=True, slots=True)
class BatchRow:
    """One batch report row.

    Attributes:
        config_path: Experiment config path.
        run_id: Produced run id or empty string on failure.
        status: Row status (for example ``completed`` or ``failed``).
        n_examples: Processed example count.
        accuracy_em: Optional accuracy value (blank until scoring stage).
        cost_usd: Estimated run cost.
        duration_sec: Row execution duration in seconds.
        error: Optional failure message.
    """

    config_path: str
    run_id: str
    status: str
    n_examples: int
    accuracy_em: str
    cost_usd: float
    duration_sec: float
    error: str


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for batch inference script.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Run multiple experiment configs in batch mode.")
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        required=True,
        help="List of experiment config paths.",
    )
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue processing remaining configs after a failure.",
    )
    parser.add_argument(
        "--stop-on-first-failure",
        action="store_true",
        help="Stop batch immediately on the first failure.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Optional output root override.",
    )
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    return parser.parse_args()


def _timestamp_slug() -> str:
    """Build UTC timestamp slug for report filenames.

    Returns:
        str: Timestamp in ``YYYYMMDDTHHMMSSZ`` format.
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _rows_to_csv(rows: list[BatchRow], path: Path) -> None:
    """Write batch rows to CSV report.

    Args:
        rows: Rows to write.
        path: CSV output path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config_path",
        "run_id",
        "status",
        "n_examples",
        "accuracy_em",
        "cost_usd",
        "duration_sec",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "config_path": row.config_path,
                    "run_id": row.run_id,
                    "status": row.status,
                    "n_examples": row.n_examples,
                    "accuracy_em": row.accuracy_em,
                    "cost_usd": f"{row.cost_usd:.8f}",
                    "duration_sec": f"{row.duration_sec:.6f}",
                    "error": row.error,
                }
            )


def _rows_to_markdown(rows: list[BatchRow], path: Path) -> None:
    """Write batch rows to markdown report.

    Args:
        rows: Rows to write.
        path: Markdown output path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Batch Inference Report\n\n"
        f"Generated at: {utc_now_iso()}\n\n"
        "| config_path | run_id | status | n_examples | accuracy_em | cost_usd | duration_sec | error |\n"
        "| --- | --- | --- | ---: | --- | ---: | ---: | --- |\n"
    )
    lines = [header]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.config_path,
                    row.run_id or "",
                    row.status,
                    str(row.n_examples),
                    row.accuracy_em,
                    f"{row.cost_usd:.8f}",
                    f"{row.duration_sec:.6f}",
                    row.error.replace("\n", " "),
                ]
            )
            + " |\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def _build_row_from_summary(config_path: Path, summary: RunSummary, duration_sec: float) -> BatchRow:
    """Convert run summary to batch report row.

    Args:
        config_path: Manifest path for row.
        summary: Run summary payload.
        duration_sec: Row duration in seconds.

    Returns:
        BatchRow: Converted row.
    """
    return BatchRow(
        config_path=str(config_path.resolve()),
        run_id=summary.run_id,
        status=summary.stop_reason,
        n_examples=summary.n_examples_processed,
        accuracy_em="",
        cost_usd=summary.total_estimated_cost_usd,
        duration_sec=duration_sec,
        error="",
    )


def _build_failed_row(config_path: Path, error: Exception, duration_sec: float) -> BatchRow:
    """Build failed row from raised exception.

    Args:
        config_path: Manifest path for row.
        error: Raised exception.
        duration_sec: Row duration in seconds.

    Returns:
        BatchRow: Failed row.
    """
    return BatchRow(
        config_path=str(config_path.resolve()),
        run_id="",
        status="failed",
        n_examples=0,
        accuracy_em="",
        cost_usd=0.0,
        duration_sec=duration_sec,
        error=str(error),
    )


def main() -> int:
    """Execute batch inference pipeline.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("run_kv_batch")

    if args.continue_on_failure and args.stop_on_first_failure:
        logger.error("--continue-on-failure and --stop-on-first-failure are mutually exclusive.")
        return 1

    should_stop_on_failure = args.stop_on_first_failure and not args.continue_on_failure
    settings = get_settings()
    output_root = (args.output_root or settings.output_root).resolve()
    ensure_output_dirs(output_root)
    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows: list[BatchRow] = []
    failures = 0
    stopped_early = False

    for config_path in args.configs:
        started_at = time.perf_counter()
        try:
            summary = run_inference(
                config_path=config_path.resolve(),
                output_root=output_root,
                project_root=PROJECT_ROOT,
            )
            row = _build_row_from_summary(
                config_path=config_path,
                summary=summary,
                duration_sec=time.perf_counter() - started_at,
            )
            rows.append(row)
            if row.status != "completed":
                failures += 1
                if should_stop_on_failure:
                    stopped_early = True
                    break
        except Exception as exc:
            logger.error("Run failed for %s: %s", config_path, exc)
            rows.append(
                _build_failed_row(
                    config_path=config_path,
                    error=exc,
                    duration_sec=time.perf_counter() - started_at,
                )
            )
            failures += 1
            if should_stop_on_failure:
                stopped_early = True
                break

    timestamp = _timestamp_slug()
    csv_path = (reports_dir / f"batch_{timestamp}.csv").resolve()
    md_path = (reports_dir / f"batch_{timestamp}.md").resolve()
    json_path = (reports_dir / f"batch_{timestamp}.json").resolve()

    _rows_to_csv(rows, csv_path)
    _rows_to_markdown(rows, md_path)
    write_json(
        json_path,
        {
            "generated_at_utc": utc_now_iso(),
            "rows": [asdict(row) for row in rows],
            "total_runs": len(rows),
            "failed_runs": failures,
            "succeeded_runs": len(rows) - failures,
            "stopped_early": stopped_early,
        },
    )

    payload = {
        "batch_csv_path": str(csv_path),
        "batch_md_path": str(md_path),
        "batch_json_path": str(json_path),
        "total_runs": len(rows),
        "failed_runs": failures,
        "succeeded_runs": len(rows) - failures,
        "stopped_early": stopped_early,
    }
    print(json.dumps(payload, sort_keys=True))
    return 1 if failures > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
