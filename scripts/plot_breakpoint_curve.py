#!/usr/bin/env python3
"""Build breakpoint curve plots from aggregated metrics tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from litm_repro.config import get_settings
from litm_repro.logging_utils import configure_logging, console_status, get_logger, log_event
from litm_repro.paths import ensure_output_dirs
from litm_repro.plotting import save_breakpoint_curve


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for breakpoint curve plotting.

    Returns:
        argparse.Namespace: Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Plot KV breakpoint curves.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", type=str, default=None, help="Run id resolved from outputs/metrics.")
    source.add_argument("--input-table", type=Path, default=None, help="Direct breakpoint-curve CSV path.")
    parser.add_argument("--output-root", type=Path, default=None, help="Optional output root override.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for generated plot artifacts.")
    parser.add_argument("--title-suffix", type=str, default="", help="Optional suffix appended to plot title.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Python logging level.")
    return parser.parse_args()


def _resolve_paths(args: argparse.Namespace) -> tuple[str, Path, Path]:
    """Resolve run id, input table path, and output directory.

    Args:
        args: Parsed CLI arguments.

    Returns:
        tuple[str, Path, Path]: ``(run_id, input_table_path, output_dir)``.
    """
    settings = get_settings()
    output_root = (args.output_root or settings.output_root).resolve()
    ensure_output_dirs(output_root)

    if args.input_table is not None:
        input_table_path = args.input_table.resolve()
        run_id = str(args.run_id) if args.run_id else input_table_path.stem.replace("_breakpoint_curve", "")
    else:
        run_id = str(args.run_id)
        input_table_path = (output_root / "metrics" / f"{run_id}_breakpoint_curve.csv").resolve()

    output_dir = (args.output_dir or (output_root / "plots")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return run_id, input_table_path, output_dir


def _build_output_stem(run_id: str, input_table_path: Path, output_dir: Path) -> Path:
    """Build output stem path for plot artifacts.

    Args:
        run_id: Resolved run id.
        input_table_path: Input table path.
        output_dir: Output directory.

    Returns:
        Path: Artifact stem path.
    """
    if run_id:
        base = f"{run_id}_breakpoint_curve"
    else:
        stem = input_table_path.stem
        base = stem if stem.endswith("_breakpoint_curve") else f"{stem}_breakpoint_curve"
    return output_dir / base


def main() -> int:
    """Execute breakpoint curve plotting pipeline.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("plot_breakpoint_curve")

    run_id, input_table_path, output_dir = _resolve_paths(args)
    if not input_table_path.exists():
        logger.error("Input table not found: %s", input_table_path)
        return 1

    title = "Edge-Middle Accuracy Gap by Context Length"
    if args.title_suffix.strip():
        title = f"{title} - {args.title_suffix.strip()}"

    log_event(logger, "Starting breakpoint-curve plot", run_id=run_id, input_table_path=input_table_path)
    with console_status(f"Building breakpoint curve for {run_id or input_table_path.stem}"):
        rows = pd.read_csv(input_table_path).to_dict(orient="records")
        artifacts = save_breakpoint_curve(
            rows,
            output_stem=_build_output_stem(run_id, input_table_path, output_dir),
            input_table_path=input_table_path,
            title=title,
        )

    payload = {
        "run_id": run_id,
        "input_table_path": str(input_table_path),
        "png_path": str(artifacts.png_path),
        "pdf_path": str(artifacts.pdf_path),
        "csv_path": str(artifacts.csv_path),
        "meta_path": str(artifacts.meta_path),
    }
    log_event(logger, "Breakpoint-curve plot completed", run_id=run_id, png_path=artifacts.png_path)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
