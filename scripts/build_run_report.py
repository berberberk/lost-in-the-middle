#!/usr/bin/env python3
"""Build markdown report for a run id or a batch summary artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from litm_repro.analysis.report_builder import (
    build_batch_report_markdown,
    build_run_report_markdown,
    write_report_markdown,
)
from litm_repro.config import get_settings
from litm_repro.logging_utils import configure_logging, console_status, get_logger, log_event
from litm_repro.paths import ensure_output_dirs


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for report generation.

    Returns:
        argparse.Namespace: Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Build markdown report for run or batch artifacts.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", type=str, default=None, help="Run id to build report for.")
    source.add_argument(
        "--batch-json-path",
        type=Path,
        default=None,
        help="Batch summary JSON path for batch report generation.",
    )
    parser.add_argument("--output-root", type=Path, default=None, help="Optional output root override.")
    parser.add_argument("--output-path", type=Path, default=None, help="Optional explicit report path.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Python logging level.")
    return parser.parse_args()


def _resolve_output_root(args: argparse.Namespace) -> Path:
    """Resolve output root directory from CLI args and settings.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Path: Resolved output root path.
    """
    settings = get_settings()
    output_root = (args.output_root or settings.output_root).resolve()
    ensure_output_dirs(output_root)
    return output_root


def _resolve_report_path(
    *,
    args: argparse.Namespace,
    output_root: Path,
    run_id: str | None,
    batch_json_path: Path | None,
) -> Path:
    """Resolve report output path for run or batch mode.

    Args:
        args: Parsed CLI arguments.
        output_root: Output root directory.
        run_id: Run identifier in run mode.
        batch_json_path: Batch summary path in batch mode.

    Returns:
        Path: Resolved markdown report path.
    """
    if args.output_path is not None:
        return args.output_path.resolve()

    reports_dir = (output_root / "reports").resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        return reports_dir / f"{run_id}.md"
    if batch_json_path is None:
        return reports_dir / "report.md"
    return reports_dir / f"{batch_json_path.stem}.md"


def main() -> int:
    """Execute markdown report generation flow.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("build_run_report")

    output_root = _resolve_output_root(args)
    report_mode: str
    if args.run_id is not None:
        run_id = str(args.run_id)
        log_event(logger, "Building run report", run_id=run_id, output_root=output_root)
        try:
            with console_status(f"Building run report for {run_id}"):
                markdown = build_run_report_markdown(run_id=run_id, output_root=output_root)
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            return 1
        report_path = _resolve_report_path(
            args=args,
            output_root=output_root,
            run_id=run_id,
            batch_json_path=None,
        )
        report_mode = "run"
        payload = {
            "mode": report_mode,
            "run_id": run_id,
            "report_path": str(write_report_markdown(report_path=report_path, markdown=markdown)),
        }
    else:
        batch_json_path = args.batch_json_path.resolve()
        if not batch_json_path.exists():
            logger.error("Batch summary file not found: %s", batch_json_path)
            return 1
        log_event(logger, "Building batch report", batch_json_path=batch_json_path)
        with console_status(f"Building batch report for {batch_json_path.name}"):
            markdown = build_batch_report_markdown(batch_json_path=batch_json_path)
        report_path = _resolve_report_path(
            args=args,
            output_root=output_root,
            run_id=None,
            batch_json_path=batch_json_path,
        )
        report_mode = "batch"
        payload = {
            "mode": report_mode,
            "batch_json_path": str(batch_json_path),
            "report_path": str(write_report_markdown(report_path=report_path, markdown=markdown)),
        }

    log_event(logger, "Report completed", mode=report_mode, report_path=payload["report_path"])
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
