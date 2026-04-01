"""Plotting utilities for LITM KV reproduction artifacts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from litm_repro.hashing import sha256_file, stable_hash_json
from litm_repro.io_utils import write_json
from litm_repro.logging_utils import utc_now_iso

TableInput = pd.DataFrame | Iterable[Mapping[str, Any]]

_PARSER_FAILURE_CATEGORIES = {
    "parser_error",
    "empty_response",
    "truncated_response",
    "multiple_candidates",
}
_FAILURE_BUCKET_ORDER = [
    "exact_match",
    "normalized_only_match",
    "parser_failure",
    "provider_failure",
    "wrong_value",
]
_AXIS_LABELS = {
    "gold_index": "Target Key Position",
    "num_keys": "Context Length (Key-Value Pairs)",
}
_PROMPT_MODE_LABELS = {
    "baseline": "Baseline Prompt",
    "query_aware": "Query-Aware Prompt",
}
_FAILURE_BUCKET_LABELS = {
    "exact_match": "Exact Match",
    "normalized_only_match": "Formatting Only",
    "parser_failure": "Parsing Failure",
    "provider_failure": "Provider Failure",
    "wrong_value": "Incorrect Value",
}
_MODEL_NAME_LABELS = {
    "google/gemini-2.0-flash-lite-001": "Gemini 2.0 Flash Lite",
    "qwen/qwen-2.5-72b-instruct": "Qwen 2.5 72B Instruct",
    "meta-llama/llama-3.3-70b-instruct:nitro": "Llama 3.3 70B Instruct",
}


@dataclass(frozen=True, slots=True)
class PlotArtifacts:
    """Saved artifact paths for one plot.

    Attributes:
        png_path: PNG figure path.
        pdf_path: PDF figure path.
        csv_path: CSV table path used for plotting.
        meta_path: JSON metadata path.
    """

    png_path: Path
    pdf_path: Path
    csv_path: Path
    meta_path: Path


def save_position_curve(
    rows: TableInput,
    *,
    output_stem: Path,
    input_table_path: Path | None = None,
    script_version: str = "g1_plotting_v1",
    title: str = "KV Retrieval Accuracy by Target Position",
    x_col: str = "gold_index",
    y_col: str = "accuracy_em",
    line_group_col: str | None = None,
    y_limits: tuple[float, float] | None = None,
) -> PlotArtifacts:
    """Save position curve plot and companion artifacts.

    Args:
        rows: Table rows for plotting.
        output_stem: Output file stem used for artifact names.
        input_table_path: Optional source table path for reproducibility metadata.
        script_version: Plotting script version label.
        title: Figure title.
        x_col: X-axis column name.
        y_col: Y-axis column name.
        line_group_col: Optional line grouping column.

    Returns:
        PlotArtifacts: Saved artifact paths.
    """
    df = _to_dataframe(rows)
    group_col = line_group_col or _auto_group_column(df, ("num_keys", "prompt_mode", "model_name", "run_id"))
    return _save_line_curve(
        df,
        output_stem=output_stem,
        plot_name="position_curve",
        input_table_path=input_table_path,
        script_version=script_version,
        title=title,
        x_col=x_col,
        y_col=y_col,
        y_label="Exact Match Accuracy",
        line_group_col=group_col,
        y_limits=y_limits,
    )


def save_breakpoint_curve(
    rows: TableInput,
    *,
    output_stem: Path,
    input_table_path: Path | None = None,
    script_version: str = "g1_plotting_v1",
    title: str = "Edge-Middle Accuracy Gap by Context Length",
    x_col: str = "num_keys",
    y_col: str = "edge_minus_middle_gap",
    line_group_col: str | None = None,
    y_limits: tuple[float, float] | None = None,
) -> PlotArtifacts:
    """Save breakpoint curve plot and companion artifacts.

    Args:
        rows: Table rows for plotting.
        output_stem: Output file stem used for artifact names.
        input_table_path: Optional source table path for reproducibility metadata.
        script_version: Plotting script version label.
        title: Figure title.
        x_col: X-axis column name.
        y_col: Y-axis column name.
        line_group_col: Optional line grouping column.

    Returns:
        PlotArtifacts: Saved artifact paths.
    """
    df = _to_dataframe(rows)
    group_col = line_group_col or _auto_group_column(df, ("prompt_mode", "model_name", "run_id"))
    return _save_line_curve(
        df,
        output_stem=output_stem,
        plot_name="breakpoint_curve",
        input_table_path=input_table_path,
        script_version=script_version,
        title=title,
        x_col=x_col,
        y_col=y_col,
        y_label="Edge-Middle Accuracy Gap",
        line_group_col=group_col,
        y_limits=y_limits,
    )


def save_prompt_comparison_curve(
    rows: TableInput,
    *,
    output_stem: Path,
    input_table_path: Path | None = None,
    script_version: str = "g1_plotting_v1",
    title: str = "Baseline vs Query-Aware Prompting",
    x_col: str = "gold_index",
    y_col: str = "accuracy_em",
    line_group_col: str = "prompt_mode",
    y_limits: tuple[float, float] | None = None,
) -> PlotArtifacts:
    """Save prompt comparison curve and companion artifacts.

    Args:
        rows: Table rows for plotting.
        output_stem: Output file stem used for artifact names.
        input_table_path: Optional source table path for reproducibility metadata.
        script_version: Plotting script version label.
        title: Figure title.
        x_col: X-axis column name.
        y_col: Y-axis column name.
        line_group_col: Line grouping column name.

    Returns:
        PlotArtifacts: Saved artifact paths.
    """
    df = _to_dataframe(rows)
    return _save_line_curve(
        df,
        output_stem=output_stem,
        plot_name="prompt_comparison_curve",
        input_table_path=input_table_path,
        script_version=script_version,
        title=title,
        x_col=x_col,
        y_col=y_col,
        y_label="Exact Match Accuracy",
        line_group_col=line_group_col,
        y_limits=y_limits,
    )


def save_failure_composition_plot(
    rows: TableInput,
    *,
    output_stem: Path,
    input_table_path: Path | None = None,
    script_version: str = "g1_plotting_v1",
    title: str = "Error Composition by Target Position",
    x_col: str = "gold_index",
    y_limits: tuple[float, float] | None = None,
) -> PlotArtifacts:
    """Save failure composition stacked-bar plot and companion artifacts.

    Args:
        rows: Scored per-example rows.
        output_stem: Output file stem used for artifact names.
        input_table_path: Optional source table path for reproducibility metadata.
        script_version: Plotting script version label.
        title: Figure title.
        x_col: X-axis column representing position/index slice.

    Returns:
        PlotArtifacts: Saved artifact paths.
    """
    df = _to_dataframe(rows)
    _require_columns(df, [x_col, "failure_category"])
    if "is_exact_match" not in df.columns:
        df["is_exact_match"] = False
    if "is_normalized_exact_match" not in df.columns:
        df["is_normalized_exact_match"] = False

    bucketed = df.copy()
    bucketed["failure_bucket"] = bucketed.apply(_classify_failure_bucket, axis=1)

    grouped = (
        bucketed.groupby([x_col, "failure_bucket"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    totals = grouped.groupby(x_col)["count"].transform("sum")
    grouped["fraction"] = grouped["count"] / totals

    grouped[x_col] = pd.to_numeric(grouped[x_col], errors="coerce")
    grouped = grouped.dropna(subset=[x_col]).copy()
    grouped[x_col] = grouped[x_col].astype(int)
    grouped = grouped.sort_values([x_col, "failure_bucket"]).reset_index(drop=True)

    pivot = (
        grouped.pivot(index=x_col, columns="failure_bucket", values="fraction")
        .fillna(0.0)
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    x_values = np.array(pivot.index.tolist(), dtype=float)
    bottoms = np.zeros_like(x_values, dtype=float)
    for bucket in _FAILURE_BUCKET_ORDER:
        if bucket not in pivot.columns:
            continue
        values = pivot[bucket].to_numpy(dtype=float)
        ax.bar(x_values, values, bottom=bottoms, width=0.8, label=bucket)
        bottoms = bottoms + values

    subtitle = _build_context_subtitle(df)
    x_label = _display_axis_label(x_col)
    y_label = "Share of Examples"
    bucket_display_labels = {bucket: _display_group_label(bucket, "failure_bucket") for bucket in _FAILURE_BUCKET_ORDER}
    ax.set_title(f"{title}\n{subtitle}")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    else:
        ax.set_ylim(0.0, 1.0)
    if len(pivot.columns) > 0:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, [_display_group_label(label, "failure_bucket") for label in labels], loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    artifacts = _save_plot_bundle(
        fig=fig,
        plot_df=grouped,
        output_stem=output_stem,
        plot_name="failure_composition",
        input_table_path=input_table_path,
        script_version=script_version,
        plot_params={
            "x_col": x_col,
            "x_label": x_label,
            "y_label": y_label,
            "bucket_order": _FAILURE_BUCKET_ORDER,
            "bucket_display_labels": bucket_display_labels,
            "subtitle": subtitle,
            "title": title,
            "y_limits": list(y_limits) if y_limits is not None else None,
        },
    )
    plt.close(fig)
    return artifacts


def save_latency_cost_plots(
    rows: TableInput,
    *,
    output_prefix: Path,
    input_table_path: Path | None = None,
    script_version: str = "g1_plotting_v1",
    x_col: str = "num_keys",
    latency_col: str = "mean_latency_ms",
    cost_col: str = "sum_estimated_cost_usd",
    line_group_col: str | None = None,
) -> dict[str, PlotArtifacts]:
    """Save latency and cost plots with companion artifacts.

    Args:
        rows: Aggregated metrics rows by context length.
        output_prefix: Output prefix used for two plot stems.
        input_table_path: Optional source table path for reproducibility metadata.
        script_version: Plotting script version label.
        x_col: X-axis column name.
        latency_col: Latency metric column name.
        cost_col: Cost metric column name.
        line_group_col: Optional line grouping column.

    Returns:
        dict[str, PlotArtifacts]: Artifact bundles for ``latency`` and ``cost``.
    """
    df = _to_dataframe(rows)
    group_col = line_group_col or _auto_group_column(df, ("prompt_mode", "model_name", "run_id"))
    stem_base = _normalize_stem(output_prefix)

    latency_artifacts = _save_line_curve(
        df,
        output_stem=stem_base.parent / f"{stem_base.name}_latency_vs_context_length",
        plot_name="latency_vs_context_length",
        input_table_path=input_table_path,
        script_version=script_version,
        title="Latency by Context Length",
        x_col=x_col,
        y_col=latency_col,
        y_label="Mean Latency (ms)",
        line_group_col=group_col,
        y_limits=None,
    )
    cost_artifacts = _save_line_curve(
        df,
        output_stem=stem_base.parent / f"{stem_base.name}_cost_vs_context_length",
        plot_name="cost_vs_context_length",
        input_table_path=input_table_path,
        script_version=script_version,
        title="Cost by Context Length",
        x_col=x_col,
        y_col=cost_col,
        y_label="Estimated Cost (USD)",
        line_group_col=group_col,
        y_limits=None,
    )
    return {
        "latency": latency_artifacts,
        "cost": cost_artifacts,
    }


def _save_line_curve(
    df: pd.DataFrame,
    *,
    output_stem: Path,
    plot_name: str,
    input_table_path: Path | None,
    script_version: str,
    title: str,
    x_col: str,
    y_col: str,
    y_label: str,
    line_group_col: str | None,
    y_limits: tuple[float, float] | None,
) -> PlotArtifacts:
    """Save generic grouped line curve plot and artifacts.

    Args:
        df: Input dataframe.
        output_stem: Output file stem.
        plot_name: Plot name used in metadata.
        input_table_path: Optional source table path.
        script_version: Plotting script version label.
        title: Figure title.
        x_col: X-axis column name.
        y_col: Y-axis column name.
        y_label: Y-axis label string.
        line_group_col: Optional line grouping column name.

    Returns:
        PlotArtifacts: Saved artifact paths.
    """
    _require_columns(df, [x_col, y_col])
    plot_df = df.copy()
    plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
    plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[x_col, y_col]).copy()
    plot_df = plot_df.sort_values([x_col]).reset_index(drop=True)
    if plot_df.empty:
        raise ValueError(f"No plottable rows remain after coercion for columns {x_col}, {y_col}.")

    x_label = _display_axis_label(x_col)
    subtitle = _build_context_subtitle(
        plot_df,
        excluded_fields={line_group_col} if line_group_col else None,
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    legend_labels: list[str] = []
    if line_group_col and line_group_col in plot_df.columns:
        grouped = plot_df.groupby(line_group_col)
        for group_name, group_df in grouped:
            sorted_group = group_df.sort_values(x_col)
            display_group = _display_group_label(group_name, line_group_col)
            legend_labels.append(display_group)
            ax.plot(
                sorted_group[x_col].to_numpy(dtype=float),
                sorted_group[y_col].to_numpy(dtype=float),
                marker="o",
                linewidth=2.0,
                label=display_group,
            )
        ax.legend(loc="best")
    else:
        ax.plot(
            plot_df[x_col].to_numpy(dtype=float),
            plot_df[y_col].to_numpy(dtype=float),
            marker="o",
            linewidth=2.0,
        )

    ax.set_title(f"{title}\n{subtitle}")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    ax.grid(True, linestyle="--", alpha=0.4)

    artifacts = _save_plot_bundle(
        fig=fig,
        plot_df=plot_df,
        output_stem=output_stem,
        plot_name=plot_name,
        input_table_path=input_table_path,
        script_version=script_version,
        plot_params={
            "title": title,
            "x_col": x_col,
            "x_label": x_label,
            "y_col": y_col,
            "y_label": y_label,
            "line_group_col": line_group_col,
            "legend_labels": legend_labels,
            "subtitle": subtitle,
            "y_limits": list(y_limits) if y_limits is not None else None,
        },
    )
    plt.close(fig)
    return artifacts


def _save_plot_bundle(
    *,
    fig: plt.Figure,
    plot_df: pd.DataFrame,
    output_stem: Path,
    plot_name: str,
    input_table_path: Path | None,
    script_version: str,
    plot_params: dict[str, Any],
) -> PlotArtifacts:
    """Save figure, plot table CSV, and reproducibility metadata.

    Args:
        fig: Matplotlib figure.
        plot_df: Dataframe used for plotting.
        output_stem: Output file stem.
        plot_name: Plot name used in metadata.
        input_table_path: Optional source table path.
        script_version: Plotting script version label.
        plot_params: Plot parameter payload.

    Returns:
        PlotArtifacts: Saved artifact paths.
    """
    stem = _normalize_stem(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)

    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    csv_path = stem.with_suffix(".csv")
    meta_path = stem.with_suffix(".meta.json")

    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    fig.savefig(pdf_path)
    plot_df.to_csv(csv_path, index=False)

    resolved_input_path: str | None = None
    input_hash: str
    if input_table_path is not None:
        resolved_path = input_table_path.resolve()
        resolved_input_path = str(resolved_path)
        input_hash = sha256_file(resolved_path)
    else:
        input_hash = stable_hash_json(plot_df.to_dict(orient="records"))

    write_json(
        meta_path,
        {
            "plot_name": plot_name,
            "generated_at_utc": utc_now_iso(),
            "script_version": script_version,
            "input_table_path": resolved_input_path,
            "input_sha256": input_hash,
            "plot_params": plot_params,
            "n_rows": int(len(plot_df)),
            "columns": list(plot_df.columns),
            "csv_path": str(csv_path.resolve()),
            "png_path": str(png_path.resolve()),
            "pdf_path": str(pdf_path.resolve()),
        },
    )
    return PlotArtifacts(
        png_path=png_path.resolve(),
        pdf_path=pdf_path.resolve(),
        csv_path=csv_path.resolve(),
        meta_path=meta_path.resolve(),
    )


def _to_dataframe(rows: TableInput) -> pd.DataFrame:
    """Convert table input into a pandas dataframe.

    Args:
        rows: Dataframe or row iterable.

    Returns:
        pd.DataFrame: Copied dataframe representation.
    """
    if isinstance(rows, pd.DataFrame):
        return rows.copy()
    records = [dict(row) for row in rows]
    return pd.DataFrame.from_records(records)


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Validate required dataframe columns.

    Args:
        df: Dataframe to validate.
        columns: Required column names.

    Raises:
        ValueError: If any required columns are missing.
    """
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")


def _auto_group_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Pick first available grouping column with more than one value.

    Args:
        df: Input dataframe.
        candidates: Candidate grouping columns.

    Returns:
        str | None: Selected grouping column or ``None``.
    """
    for column in candidates:
        if column not in df.columns:
            continue
        distinct = df[column].dropna().astype(str).nunique()
        if distinct > 1:
            return column
    return None


def _build_n_examples_subtitle(df: pd.DataFrame) -> str:
    """Build compact sample-count text.

    Args:
        df: Plot dataframe.

    Returns:
        str: Sample-count text.
    """
    inferred_subtitle = _infer_per_position_sample_size(df)
    if inferred_subtitle is not None:
        return inferred_subtitle
    if "n_examples" in df.columns:
        values = pd.to_numeric(df["n_examples"], errors="coerce").dropna()
        if not values.empty:
            return f"n={int(values.sum())}"
    return f"n={len(df)}"


def _infer_per_position_sample_size(df: pd.DataFrame) -> str | None:
    """Infer reader-facing per-position sample size text when possible."""
    if "gold_index" in df.columns:
        if "n_examples" in df.columns:
            values = pd.to_numeric(df["n_examples"], errors="coerce").dropna()
            if not values.empty and values.nunique() == 1 and len(values) > 1:
                return f"n={int(values.iloc[0])} per target position"
        gold_index = pd.to_numeric(df["gold_index"], errors="coerce")
        valid = df.loc[gold_index.notna()].copy()
        if not valid.empty:
            counts = valid.groupby("gold_index").size()
            if len(counts) > 1 and counts.nunique() == 1:
                return f"n={int(counts.iloc[0])} per target position"

    if "num_keys" in df.columns and "n_examples" in df.columns:
        values = pd.to_numeric(df["n_examples"], errors="coerce").dropna()
        if not values.empty and values.nunique() == 1 and len(values) > 1:
            return f"n={int(values.iloc[0])} per curve point"
    return None


def _normalize_stem(path: Path) -> Path:
    """Normalize output path to a suffix-free stem.

    Args:
        path: Input output path.

    Returns:
        Path: Normalized path stem.
    """
    if path.suffix:
        return path.with_suffix("")
    return path


def _build_context_subtitle(df: pd.DataFrame, *, excluded_fields: set[str] | None = None) -> str:
    """Build compact, reader-facing figure context subtitle."""
    excluded = {field for field in (excluded_fields or set()) if field}
    parts: list[str] = []

    if "num_keys" in df.columns and "num_keys" not in excluded:
        values = pd.to_numeric(df["num_keys"], errors="coerce").dropna().astype(int).unique().tolist()
        if len(values) == 1:
            parts.append(f"{values[0]} key-value pairs")
        elif values:
            values = sorted(values)
            parts.append(f"{len(values)} context lengths ({values[0]}-{values[-1]} key-value pairs)")

    if "prompt_mode" in df.columns and "prompt_mode" not in excluded:
        values = _unique_text_values(df["prompt_mode"])
        if len(values) == 1:
            parts.append(_display_group_label(values[0], "prompt_mode"))
        elif len(values) > 1 and len(values) <= 3:
            parts.append(" vs ".join(_display_group_label(value, "prompt_mode") for value in values))

    if "model_name" in df.columns and "model_name" not in excluded:
        values = _unique_text_values(df["model_name"])
        if len(values) == 1:
            parts.append(_display_group_label(values[0], "model_name"))

    parts.append(_build_n_examples_subtitle(df))
    return " | ".join(parts)


def _unique_text_values(series: pd.Series) -> list[str]:
    """Collect unique non-empty string values preserving first-seen order."""
    values: list[str] = []
    seen: set[str] = set()
    for raw_value in series.dropna().tolist():
        value = str(raw_value).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values


def _display_axis_label(column: str) -> str:
    """Return a reader-facing axis label for a known dataframe column."""
    return _AXIS_LABELS.get(column, _humanize_identifier(column))


def _display_group_label(value: Any, field_name: str | None = None) -> str:
    """Convert internal identifiers into publication-friendly legend labels."""
    text = str(value).strip()
    if field_name == "prompt_mode":
        return _PROMPT_MODE_LABELS.get(text, _humanize_identifier(text))
    if field_name == "failure_bucket":
        return _FAILURE_BUCKET_LABELS.get(text, _humanize_identifier(text))
    if field_name == "model_name":
        return _MODEL_NAME_LABELS.get(text, _humanize_model_name(text))
    if field_name == "num_keys":
        try:
            return f"{int(float(text))} key-value pairs"
        except ValueError:
            return text
    return _humanize_identifier(text)


def _humanize_identifier(value: str) -> str:
    """Convert snake_case and kebab-case identifiers to title-style text."""
    normalized = value.replace("_", " ").replace("-", " ").strip()
    normalized = re.sub(r"\s+", " ", normalized)
    if not normalized:
        return value
    words = normalized.split(" ")
    return " ".join(word.upper() if word.isupper() else word.capitalize() for word in words)


def _humanize_model_name(value: str) -> str:
    """Convert model ids into short reader-facing model names."""
    leaf = value.split("/")[-1].strip()
    if not leaf:
        return value
    label = leaf.replace("_", " ").replace("-", " ")
    label = re.sub(r"\b(\d+)b\b", r"\1B", label, flags=re.IGNORECASE)
    label = re.sub(r"\bqa\b", "QA", label, flags=re.IGNORECASE)
    label = re.sub(r"\s+", " ", label).strip()
    return " ".join(part.capitalize() if not part.isupper() else part for part in label.split(" "))


def compute_zoomed_accuracy_y_limits(
    rows: TableInput,
    *,
    y_col: str = "accuracy_em",
    floor: float = 0.0,
    ceiling: float = 1.0,
) -> tuple[float, float]:
    """Compute zoomed y-limits for accuracy-style curves."""
    df = _to_dataframe(rows)
    _require_columns(df, [y_col])
    values = pd.to_numeric(df[y_col], errors="coerce").dropna().to_numpy(dtype=float)
    if values.size == 0:
        return (floor, ceiling)
    return _compute_zoomed_limits_from_values(values, floor=floor, ceiling=ceiling)


def compute_zoomed_failure_y_limits(
    rows: TableInput,
    *,
    x_col: str = "gold_index",
) -> tuple[float, float]:
    """Compute zoomed y-limits for stacked error-composition plots."""
    df = _to_dataframe(rows)
    _require_columns(df, [x_col, "failure_category"])
    if "is_exact_match" not in df.columns:
        df["is_exact_match"] = False
    if "is_normalized_exact_match" not in df.columns:
        df["is_normalized_exact_match"] = False

    bucketed = df.copy()
    bucketed["failure_bucket"] = bucketed.apply(_classify_failure_bucket, axis=1)
    grouped = (
        bucketed.groupby([x_col, "failure_bucket"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    totals = grouped.groupby(x_col)["count"].transform("sum")
    grouped["fraction"] = grouped["count"] / totals
    pivot = grouped.pivot(index=x_col, columns="failure_bucket", values="fraction").fillna(0.0)
    exact_fraction = pivot["exact_match"] if "exact_match" in pivot.columns else pd.Series([0.0], dtype=float)
    values = exact_fraction.to_numpy(dtype=float)
    if values.size == 0:
        return (0.0, 1.0)
    lower, _ = _compute_zoomed_limits_from_values(values, floor=0.0, ceiling=1.0)
    return (lower, 1.0)


def _compute_zoomed_limits_from_values(
    values: np.ndarray,
    *,
    floor: float,
    ceiling: float,
) -> tuple[float, float]:
    """Compute padded zoomed limits constrained to a numeric range."""
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    span = max_value - min_value
    padding = max(0.005, span * 0.15)
    if span == 0.0:
        padding = max(padding, 0.02)
    lower = max(floor, min_value - padding)
    upper = min(ceiling, max_value + padding)
    if upper <= lower:
        upper = min(ceiling, lower + 0.02)
    return (lower, upper)


def _classify_failure_bucket(row: pd.Series) -> str:
    """Map scored record fields to failure composition bucket.

    Args:
        row: Scored record row.

    Returns:
        str: Bucket label for stacked composition plotting.
    """
    if bool(row.get("is_exact_match", False)):
        return "exact_match"
    if bool(row.get("is_normalized_exact_match", False)):
        return "normalized_only_match"

    failure_category = str(row.get("failure_category", "")).strip()
    if failure_category == "provider_error":
        return "provider_failure"
    if failure_category in _PARSER_FAILURE_CATEGORIES:
        return "parser_failure"
    return "wrong_value"
