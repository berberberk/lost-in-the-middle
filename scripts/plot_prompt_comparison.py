#!/usr/bin/env python3
"""Build cross-run baseline vs query-aware comparison artifacts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from litm_repro.analysis.prompt_comparison import build_prompt_comparison_tables
from litm_repro.config import get_settings
from litm_repro.io_utils import write_json
from litm_repro.logging_utils import configure_logging, console_status, get_logger, log_event, utc_now_iso
from litm_repro.paths import ensure_output_dirs
from litm_repro.plotting import compute_zoomed_accuracy_y_limits, save_latency_cost_plots, save_prompt_comparison_curve


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for prompt-comparison plotting."""
    parser = argparse.ArgumentParser(description="Plot baseline vs query-aware comparison artifacts.")
    parser.add_argument("--baseline-run-id", required=True, help="Baseline run id resolved from outputs/metrics.")
    parser.add_argument(
        "--query-aware-run-id",
        required=True,
        help="Query-aware run id resolved from outputs/metrics.",
    )
    parser.add_argument(
        "--comparison-name",
        type=str,
        default=None,
        help="Optional slug used for merged tables and plot artifact names.",
    )
    parser.add_argument("--output-root", type=Path, default=None, help="Optional output root override.")
    parser.add_argument("--metrics-dir", type=Path, default=None, help="Optional output directory for merged tables.")
    parser.add_argument("--plots-dir", type=Path, default=None, help="Optional output directory for plots.")
    parser.add_argument("--title-suffix", type=str, default="", help="Optional suffix appended to plot titles.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Python logging level.")
    return parser.parse_args()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()
    return slug or "prompt_comparison"


def _resolve_output_dirs(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    settings = get_settings()
    output_root = (args.output_root or settings.output_root).resolve()
    ensure_output_dirs(output_root)
    metrics_dir = (args.metrics_dir or (output_root / "metrics")).resolve()
    plots_dir = (args.plots_dir or (output_root / "plots")).resolve()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return output_root, metrics_dir, plots_dir


def _resolve_input_paths(*, output_root: Path, baseline_run_id: str, query_aware_run_id: str) -> dict[str, Path]:
    return {
        "baseline_position": (output_root / "metrics" / f"{baseline_run_id}_position_curve.csv").resolve(),
        "baseline_prompt": (output_root / "metrics" / f"{baseline_run_id}_prompt_comparison.csv").resolve(),
        "query_position": (output_root / "metrics" / f"{query_aware_run_id}_position_curve.csv").resolve(),
        "query_prompt": (output_root / "metrics" / f"{query_aware_run_id}_prompt_comparison.csv").resolve(),
    }


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    return pd.read_csv(path).to_dict(orient="records")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def main() -> int:
    """Execute cross-run prompt-comparison flow."""
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("plot_prompt_comparison")

    output_root, metrics_dir, plots_dir = _resolve_output_dirs(args)
    input_paths = _resolve_input_paths(
        output_root=output_root,
        baseline_run_id=str(args.baseline_run_id),
        query_aware_run_id=str(args.query_aware_run_id),
    )

    missing = [str(path) for path in input_paths.values() if not path.exists()]
    if missing:
        logger.error("Required input tables not found: %s", ", ".join(missing))
        return 1

    log_event(
        logger,
        "Starting prompt-comparison build",
        baseline_run_id=args.baseline_run_id,
        query_aware_run_id=args.query_aware_run_id,
    )
    try:
        with console_status("Merging baseline and query-aware tables"):
            comparison = build_prompt_comparison_tables(
                baseline_position_rows=_read_csv_rows(input_paths["baseline_position"]),
                query_aware_position_rows=_read_csv_rows(input_paths["query_position"]),
                baseline_prompt_rows=_read_csv_rows(input_paths["baseline_prompt"]),
                query_aware_prompt_rows=_read_csv_rows(input_paths["query_prompt"]),
            )
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    comparison_name = _slugify(
        args.comparison_name
        or f"{args.baseline_run_id}_vs_{args.query_aware_run_id}"
    )
    merged_position_csv = (metrics_dir / f"{comparison_name}_prompt_comparison_curve.csv").resolve()
    merged_position_json = (metrics_dir / f"{comparison_name}_prompt_comparison_curve.json").resolve()
    merged_prompt_csv = (metrics_dir / f"{comparison_name}_systems_summary.csv").resolve()
    merged_prompt_json = (metrics_dir / f"{comparison_name}_systems_summary.json").resolve()

    with console_status(f"Writing merged prompt-comparison artifacts for {comparison_name}"):
        _write_csv(merged_position_csv, comparison.position_rows)
        _write_csv(merged_prompt_csv, comparison.prompt_rows)
        write_json(
            merged_position_json,
            {
                "generated_at_utc": utc_now_iso(),
                "comparison_name": comparison_name,
                "rows": comparison.position_rows,
            },
        )
        write_json(
            merged_prompt_json,
            {
                "generated_at_utc": utc_now_iso(),
                "comparison_name": comparison_name,
                "rows": comparison.prompt_rows,
            },
        )

    prompt_title = "Baseline vs Query-Aware Prompting"
    if args.title_suffix.strip():
        prompt_title = f"{prompt_title} - {args.title_suffix.strip()}"
    with console_status(f"Rendering prompt-comparison plots for {comparison_name}"):
        prompt_artifacts = save_prompt_comparison_curve(
            comparison.position_rows,
            output_stem=plots_dir / f"{comparison_name}_prompt_comparison_curve",
            input_table_path=merged_position_csv,
            title=prompt_title,
            y_limits=(0.0, 1.0),
        )
        prompt_zoomed_artifacts = save_prompt_comparison_curve(
            comparison.position_rows,
            output_stem=plots_dir / f"{comparison_name}_prompt_comparison_curve_zoomed",
            input_table_path=merged_position_csv,
            title=f"{prompt_title} [Zoomed Y-Axis]",
            y_limits=compute_zoomed_accuracy_y_limits(comparison.position_rows),
        )

        systems_artifacts = save_latency_cost_plots(
            comparison.prompt_rows,
            output_prefix=plots_dir / f"{comparison_name}_systems",
            input_table_path=merged_prompt_csv,
        )

    payload = {
        "comparison_name": comparison_name,
        "baseline_run_id": args.baseline_run_id,
        "query_aware_run_id": args.query_aware_run_id,
        "provider": comparison.provider,
        "model_name": comparison.model_name,
        "num_keys_values": comparison.num_keys_values,
        "merged_position_csv_path": str(merged_position_csv),
        "merged_position_json_path": str(merged_position_json),
        "merged_prompt_csv_path": str(merged_prompt_csv),
        "merged_prompt_json_path": str(merged_prompt_json),
        "prompt_curve_png_path": str(prompt_artifacts.png_path),
        "prompt_curve_pdf_path": str(prompt_artifacts.pdf_path),
        "prompt_curve_csv_path": str(prompt_artifacts.csv_path),
        "prompt_curve_meta_path": str(prompt_artifacts.meta_path),
        "prompt_curve_zoomed_png_path": str(prompt_zoomed_artifacts.png_path),
        "prompt_curve_zoomed_pdf_path": str(prompt_zoomed_artifacts.pdf_path),
        "prompt_curve_zoomed_csv_path": str(prompt_zoomed_artifacts.csv_path),
        "prompt_curve_zoomed_meta_path": str(prompt_zoomed_artifacts.meta_path),
        "latency_png_path": str(systems_artifacts["latency"].png_path),
        "latency_pdf_path": str(systems_artifacts["latency"].pdf_path),
        "latency_csv_path": str(systems_artifacts["latency"].csv_path),
        "latency_meta_path": str(systems_artifacts["latency"].meta_path),
        "cost_png_path": str(systems_artifacts["cost"].png_path),
        "cost_pdf_path": str(systems_artifacts["cost"].pdf_path),
        "cost_csv_path": str(systems_artifacts["cost"].csv_path),
        "cost_meta_path": str(systems_artifacts["cost"].meta_path),
    }
    log_event(logger, "Prompt-comparison build completed", comparison_name=comparison_name)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
