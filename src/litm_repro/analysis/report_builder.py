"""Markdown report builders for run-level and batch-level artifacts."""

from __future__ import annotations

import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from litm_repro.io_utils import iter_jsonl, read_json
from litm_repro.logging_utils import utc_now_iso


def build_run_report_markdown(*, run_id: str, output_root: Path) -> str:
    """Build markdown report text for one run id.

    Args:
        run_id: Run identifier.
        output_root: Root output directory containing pipeline artifacts.

    Returns:
        str: Rendered markdown report text.

    Raises:
        FileNotFoundError: If run metadata for the given run id does not exist.
    """
    output_root = output_root.resolve()
    metadata_path = output_root / "logs" / "run_metadata" / f"{run_id}.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Run metadata file not found: {metadata_path}")

    metadata = read_json(metadata_path)
    prompt_table = _read_optional_csv(output_root / "metrics" / f"{run_id}_prompt_comparison.csv")
    position_table = _read_optional_csv(output_root / "metrics" / f"{run_id}_position_curve.csv")
    breakpoint_table = _read_optional_csv(output_root / "metrics" / f"{run_id}_breakpoint_curve.csv")
    failure_counts = _read_failure_counts(output_root / "scored" / f"{run_id}.jsonl")
    inventory = _collect_artifact_inventory(run_id=run_id, output_root=output_root)

    key_metrics = _extract_key_metrics(prompt_table, position_table, breakpoint_table)
    latency_cost = _extract_latency_cost(prompt_table, metadata)

    lines: list[str] = []
    lines.append(f"# Run Report: {run_id}\n")
    lines.append(f"\nGenerated at: {utc_now_iso()}\n")

    lines.append("\n## Run Metadata\n")
    lines.append(f"- run_id: `{run_id}`\n")
    lines.append(f"- experiment_name: `{_as_str(metadata.get('experiment_name'))}`\n")
    lines.append(f"- provider: `{_as_str(metadata.get('provider'))}`\n")
    lines.append(f"- model_name: `{_as_str(metadata.get('model_name'))}`\n")
    lines.append(f"- prompt_mode: `{_as_str(metadata.get('prompt_mode'))}`\n")
    lines.append(f"- started_at_utc: `{_as_str(metadata.get('started_at_utc'))}`\n")
    lines.append(f"- completed_at_utc: `{_as_str(metadata.get('completed_at_utc'))}`\n")
    lines.append(f"- duration_sec: `{_format_float(metadata.get('duration_sec'))}`\n")

    lines.append("\n## Dataset Summary\n")
    lines.append(f"- subset_path: `{_as_str(metadata.get('subset_path'))}`\n")
    lines.append(f"- n_examples_planned: `{_as_int(metadata.get('n_examples_planned'))}`\n")
    lines.append(f"- n_examples_processed: `{_as_int(metadata.get('n_examples_processed'))}`\n")
    lines.append(f"- n_successful: `{_as_int(metadata.get('n_successful'))}`\n")
    lines.append(f"- n_provider_failures: `{_as_int(metadata.get('n_provider_failures'))}`\n")
    lines.append(f"- n_parse_failures: `{_as_int(metadata.get('n_parse_failures'))}`\n")

    lines.append("\n## Key Metrics\n")
    lines.append(
        f"- accuracy_em_provider_success_only: `{_format_float(key_metrics['accuracy_em'])}`\n"
    )
    lines.append(
        f"- accuracy_normalized_em_provider_success_only: "
        f"`{_format_float(key_metrics['accuracy_normalized_em'])}`\n"
    )
    lines.append(
        f"- provider_success_rate: `{_format_float(key_metrics['provider_success_rate'])}`\n"
    )
    lines.append(
        f"- accuracy_em_all_examples: `{_format_float(key_metrics['accuracy_em_all_examples'])}`\n"
    )
    lines.append(
        f"- system_error_rate_all_examples: `{_format_float(key_metrics['error_rate'])}`\n"
    )
    lines.append(
        f"- edge_minus_middle_gap: `{_format_float(key_metrics['edge_minus_middle_gap'])}`\n"
    )
    lines.append(f"- best_minus_worst_gap: `{_format_float(key_metrics['best_minus_worst_gap'])}`\n")
    lines.append(
        f"- worst_position: `index={key_metrics['worst_position_index']} "
        f"accuracy={_format_float(key_metrics['worst_position_accuracy'])}`\n"
    )

    lines.append("\n## Latency and Cost Summary\n")
    lines.append(f"- mean_latency_ms: `{_format_float(latency_cost['mean_latency_ms'])}`\n")
    lines.append(f"- total_estimated_cost_usd: `{_format_float(latency_cost['total_cost_usd'])}`\n")
    lines.append(f"- sum_total_tokens: `{_format_float(latency_cost['sum_total_tokens'])}`\n")

    lines.append("\n## Failure Slices\n")
    if failure_counts:
        lines.append("| failure_category | count |\n")
        lines.append("| --- | ---: |\n")
        for category, count in failure_counts:
            lines.append(f"| {category} | {count} |\n")
    else:
        lines.append("- No scored failure rows found.\n")

    lines.append("\n## Artifact Inventory\n")
    if inventory:
        for path in inventory:
            lines.append(f"- `{path}`\n")
    else:
        lines.append("- No artifacts discovered for this run id.\n")

    lines.append("\n## Reproducibility\n")
    lines.append(f"- manifest_path: `{_as_str(metadata.get('manifest_path'))}`\n")
    lines.append(f"- manifest_sha256: `{_as_str(metadata.get('manifest_sha256'))}`\n")
    lines.append(f"- subset_sha256: `{_as_str(metadata.get('subset_sha256'))}`\n")
    lines.append(f"- prompt_config_sha256: `{_as_str(metadata.get('prompt_config_sha256'))}`\n")
    lines.append(f"- model_config_sha256: `{_as_str(metadata.get('model_config_sha256'))}`\n")
    lines.append(f"- git_commit: `{_safe_git_commit()}`\n")
    lines.append(f"- python_version: `{sys.version.split()[0]}`\n")
    lines.append(f"- platform: `{platform.platform()}`\n")
    return "".join(lines)


def build_batch_report_markdown(*, batch_json_path: Path) -> str:
    """Build markdown report text for a batch summary payload.

    Args:
        batch_json_path: Path to batch summary JSON generated by batch runner.

    Returns:
        str: Rendered markdown report text.
    """
    payload = read_json(batch_json_path.resolve())
    rows = payload.get("rows", [])
    if not isinstance(rows, list):
        rows = []

    lines: list[str] = []
    lines.append("# Batch Run Report\n")
    lines.append(f"\nGenerated at: {_as_str(payload.get('generated_at_utc'))}\n")
    lines.append(f"\nBatch summary source: `{batch_json_path.resolve()}`\n")
    lines.append("\n## Summary\n")
    lines.append(f"- Total runs: {_as_int(payload.get('total_runs'))}\n")
    lines.append(f"- Succeeded runs: {_as_int(payload.get('succeeded_runs'))}\n")
    lines.append(f"- Failed runs: {_as_int(payload.get('failed_runs'))}\n")
    lines.append(f"- Stopped early: `{_as_str(payload.get('stopped_early'))}`\n")

    lines.append("\n## Runs\n")
    lines.append(
        "| config_path | run_id | status | n_examples | accuracy_em | cost_usd | duration_sec | error |\n"
    )
    lines.append("| --- | --- | --- | ---: | --- | ---: | ---: | --- |\n")
    for row in rows:
        if not isinstance(row, dict):
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    _as_str(row.get("config_path")),
                    _as_str(row.get("run_id")),
                    _as_str(row.get("status")),
                    str(_as_int(row.get("n_examples"))),
                    _as_str(row.get("accuracy_em")),
                    _format_float(row.get("cost_usd")),
                    _format_float(row.get("duration_sec")),
                    _as_str(row.get("error")).replace("\n", " "),
                ]
            )
            + " |\n"
        )
    return "".join(lines)


def write_report_markdown(*, report_path: Path, markdown: str) -> Path:
    """Write markdown text to report path.

    Args:
        report_path: Target markdown path.
        markdown: Report markdown text.

    Returns:
        Path: Resolved report path.
    """
    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")
    return report_path


def _read_optional_csv(path: Path) -> pd.DataFrame:
    """Read optional CSV into a dataframe.

    Args:
        path: CSV path.

    Returns:
        pd.DataFrame: Loaded table or empty dataframe if missing.
    """
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_failure_counts(scored_path: Path) -> list[tuple[str, int]]:
    """Read sorted failure-category counts from scored JSONL.

    Args:
        scored_path: Scored JSONL path.

    Returns:
        list[tuple[str, int]]: Sorted ``(failure_category, count)`` pairs.
    """
    if not scored_path.exists():
        return []
    counter: Counter[str] = Counter()
    for row in iter_jsonl(scored_path, strict=True):
        category = _as_str(row.get("failure_category"), default="unknown")
        counter[category] += 1
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))


def _collect_artifact_inventory(*, run_id: str, output_root: Path) -> list[str]:
    """Collect artifact inventory for a run id across output subdirectories.

    Args:
        run_id: Run identifier prefix.
        output_root: Output root path.

    Returns:
        list[str]: Sorted artifact path strings.
    """
    candidates: list[Path] = []
    for subdir in (
        output_root / "predictions",
        output_root / "scored",
        output_root / "metrics",
        output_root / "plots",
        output_root / "logs" / "run_metadata",
        output_root / "logs" / "errors",
    ):
        if not subdir.exists():
            continue
        candidates.extend(path for path in subdir.glob(f"{run_id}*") if path.is_file())
    unique_paths = sorted({str(path.resolve()) for path in candidates})
    return unique_paths


def _extract_key_metrics(
    prompt_table: pd.DataFrame,
    position_table: pd.DataFrame,
    breakpoint_table: pd.DataFrame,
) -> dict[str, Any]:
    """Extract key metric summary values from aggregate tables.

    Args:
        prompt_table: Prompt comparison table.
        position_table: Position curve table.
        breakpoint_table: Breakpoint curve table.

    Returns:
        dict[str, Any]: Key metric summary values.
    """
    accuracy_em = _series_mean(prompt_table.get("accuracy_em"))
    accuracy_em_all_examples = _series_mean(prompt_table.get("accuracy_em_all_examples"))
    accuracy_normalized_em = _series_mean(prompt_table.get("accuracy_normalized_em"))
    provider_success_rate = _series_mean(prompt_table.get("provider_success_rate"))
    error_rate = _series_mean(prompt_table.get("error_rate"))
    edge_minus_middle_gap = _series_mean(prompt_table.get("edge_minus_middle_gap"))
    best_minus_worst_gap = _series_mean(prompt_table.get("best_minus_worst_gap"))

    if pd.isna(edge_minus_middle_gap):
        edge_minus_middle_gap = _series_mean(breakpoint_table.get("edge_minus_middle_gap"))
    if pd.isna(best_minus_worst_gap):
        best_minus_worst_gap = _series_mean(breakpoint_table.get("best_minus_worst_gap"))

    worst_position_index: Any = "n/a"
    worst_position_accuracy: Any = "n/a"
    if not position_table.empty and {"gold_index", "accuracy_em"}.issubset(position_table.columns):
        position_slice = position_table[["gold_index", "accuracy_em"]].copy()
        position_slice["gold_index"] = pd.to_numeric(position_slice["gold_index"], errors="coerce")
        position_slice["accuracy_em"] = pd.to_numeric(position_slice["accuracy_em"], errors="coerce")
        position_slice = position_slice.dropna(subset=["gold_index", "accuracy_em"])
        if not position_slice.empty:
            min_row = position_slice.sort_values("accuracy_em", ascending=True).iloc[0]
            worst_position_index = int(min_row["gold_index"])
            worst_position_accuracy = float(min_row["accuracy_em"])

    return {
        "accuracy_em": accuracy_em,
        "accuracy_em_all_examples": accuracy_em_all_examples,
        "accuracy_normalized_em": accuracy_normalized_em,
        "provider_success_rate": provider_success_rate,
        "error_rate": error_rate,
        "edge_minus_middle_gap": edge_minus_middle_gap,
        "best_minus_worst_gap": best_minus_worst_gap,
        "worst_position_index": worst_position_index,
        "worst_position_accuracy": worst_position_accuracy,
    }


def _extract_latency_cost(prompt_table: pd.DataFrame, metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract latency and cost summary values.

    Args:
        prompt_table: Prompt comparison table.
        metadata: Run metadata payload.

    Returns:
        dict[str, Any]: Latency/cost summary values.
    """
    mean_latency_ms = _series_mean(prompt_table.get("mean_latency_ms"))
    if pd.isna(mean_latency_ms):
        mean_latency_ms = float("nan")
    total_cost_usd = _series_sum(prompt_table.get("sum_estimated_cost_usd"))
    if pd.isna(total_cost_usd):
        total_cost_usd = _as_float(metadata.get("total_estimated_cost_usd"))
    sum_total_tokens = _series_sum(prompt_table.get("sum_total_tokens"))
    return {
        "mean_latency_ms": mean_latency_ms,
        "total_cost_usd": total_cost_usd,
        "sum_total_tokens": sum_total_tokens,
    }


def _series_mean(series: Any) -> float:
    """Compute numeric mean for a pandas series-like object.

    Args:
        series: Series-like input.

    Returns:
        float: Mean value or ``nan``.
    """
    if series is None:
        return float("nan")
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.mean())


def _series_sum(series: Any) -> float:
    """Compute numeric sum for a pandas series-like object.

    Args:
        series: Series-like input.

    Returns:
        float: Sum value or ``nan``.
    """
    if series is None:
        return float("nan")
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.sum())


def _safe_git_commit() -> str:
    """Resolve git commit hash or return a stable fallback label.

    Returns:
        str: Git commit hash or ``unknown``.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    value = result.stdout.strip()
    return value or "unknown"


def _as_str(value: Any, default: str = "n/a") -> str:
    """Convert value to string with fallback.

    Args:
        value: Input value.
        default: Fallback string.

    Returns:
        str: Converted string value.
    """
    if value is None:
        return default
    return str(value)


def _as_int(value: Any, default: int = 0) -> int:
    """Convert value to integer with fallback.

    Args:
        value: Input value.
        default: Fallback integer.

    Returns:
        int: Converted integer value.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = float("nan")) -> float:
    """Convert value to float with fallback.

    Args:
        value: Input value.
        default: Fallback float value.

    Returns:
        float: Converted float value.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_float(value: Any) -> str:
    """Format float-like value for markdown output.

    Args:
        value: Value to format.

    Returns:
        str: Formatted string representation.
    """
    parsed = _as_float(value)
    if pd.isna(parsed):
        return "n/a"
    return f"{parsed:.6f}"
