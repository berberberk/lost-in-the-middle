#!/usr/bin/env python3
"""Build failure composition plots from scored records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from litm_repro.config import get_settings
from litm_repro.io_utils import iter_jsonl
from litm_repro.logging_utils import configure_logging, console_status, get_logger, log_event
from litm_repro.paths import ensure_output_dirs
from litm_repro.plotting import compute_zoomed_failure_y_limits, save_failure_composition_plot


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for error slice plotting.

    Returns:
        argparse.Namespace: Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Plot failure composition slices.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", type=str, default=None, help="Run id resolved from outputs/scored.")
    source.add_argument("--input-table", type=Path, default=None, help="Direct scored input path (CSV or JSONL).")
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
        run_id = str(args.run_id) if args.run_id else input_table_path.stem.replace("_error_slices", "")
    else:
        run_id = str(args.run_id)
        input_table_path = (output_root / "scored" / f"{run_id}.jsonl").resolve()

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
        base = f"{run_id}_error_slices"
    else:
        stem = input_table_path.stem
        base = stem if stem.endswith("_error_slices") else f"{stem}_error_slices"
    return output_dir / base


def _load_rows(path: Path) -> list[dict[str, Any]]:
    """Load rows from CSV or JSONL scored input.

    Args:
        path: Input path.

    Returns:
        list[dict[str, Any]]: Loaded record rows.

    Raises:
        ValueError: If file extension is unsupported.
    """
    suffixes = path.suffixes
    if suffixes[-2:] == [".jsonl", ".gz"] or path.suffix == ".jsonl":
        return list(iter_jsonl(path, strict=True))
    if path.suffix == ".csv":
        return pd.read_csv(path).to_dict(orient="records")
    raise ValueError(f"Unsupported input format for {path}. Expected .csv, .jsonl, or .jsonl.gz.")


def main() -> int:
    """Execute error-slice plotting pipeline.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("plot_error_slices")

    run_id, input_table_path, output_dir = _resolve_paths(args)
    if not input_table_path.exists():
        logger.error("Input table not found: %s", input_table_path)
        return 1

    title = "Error Composition by Target Position"
    if args.title_suffix.strip():
        title = f"{title} - {args.title_suffix.strip()}"

    try:
        log_event(logger, "Starting error-slice plot", run_id=run_id, input_table_path=input_table_path)
        with console_status(f"Building error slices for {run_id or input_table_path.stem}"):
            rows = _load_rows(input_table_path)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    with console_status(f"Rendering error-slice plots for {run_id or input_table_path.stem}"):
        output_stem = _build_output_stem(run_id, input_table_path, output_dir)
        artifacts = save_failure_composition_plot(
            rows,
            output_stem=output_stem,
            input_table_path=input_table_path,
            title=title,
            y_limits=(0.0, 1.0),
        )
        zoomed_artifacts = save_failure_composition_plot(
            rows,
            output_stem=output_stem.with_name(f"{output_stem.name}_zoomed"),
            input_table_path=input_table_path,
            title=f"{title} [Zoomed Y-Axis]",
            y_limits=compute_zoomed_failure_y_limits(rows),
        )

    payload = {
        "run_id": run_id,
        "input_table_path": str(input_table_path),
        "png_path": str(artifacts.png_path),
        "pdf_path": str(artifacts.pdf_path),
        "csv_path": str(artifacts.csv_path),
        "meta_path": str(artifacts.meta_path),
        "zoomed_png_path": str(zoomed_artifacts.png_path),
        "zoomed_pdf_path": str(zoomed_artifacts.pdf_path),
        "zoomed_csv_path": str(zoomed_artifacts.csv_path),
        "zoomed_meta_path": str(zoomed_artifacts.meta_path),
    }
    log_event(logger, "Error-slice plot completed", run_id=run_id, png_path=artifacts.png_path)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
