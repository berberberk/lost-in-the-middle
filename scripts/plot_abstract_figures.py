#!/usr/bin/env python3
"""Render paper-ready figures for the EEML extended abstract."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


GEMINI_BLUE = "#1f5aa6"
LLAMA_TERRACOTTA = "#b35c37"
GRID_COLOR = "#d7dce2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render abstract-style figures from existing metrics tables.")
    parser.add_argument(
        "--breakpoint-table",
        action="append",
        dest="breakpoint_tables",
        required=True,
        help="Breakpoint-curve CSV path. Pass once per context length.",
    )
    parser.add_argument(
        "--prompt-comparison-table",
        type=Path,
        required=True,
        help="Merged prompt-comparison CSV path (for example kv1200_gemini_baseline_vs_query_aware_prompt_comparison_curve.csv).",
    )
    parser.add_argument(
        "--model-position-table",
        action="append",
        dest="model_position_tables",
        default=[],
        help="Optional model-comparison position-curve CSV path. Pass once per model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/curated/figures"),
        help="Directory for abstract-only figures.",
    )
    parser.add_argument(
        "--stem-prefix",
        type=str,
        default="eeml_abstract",
        help="Filename prefix for generated artifacts.",
    )
    return parser.parse_args()


def _apply_abstract_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, color=GRID_COLOR)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _load_breakpoint_tables(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"Breakpoint table is empty: {path}")
        frames.append(frame.iloc[[0]].copy())
    combined = pd.concat(frames, ignore_index=True)
    combined["num_keys"] = pd.to_numeric(combined["num_keys"], errors="coerce")
    combined["edge_minus_middle_pp"] = combined["edge_minus_middle_gap"] * 100.0
    combined = combined.sort_values("num_keys").reset_index(drop=True)
    return combined


def _load_prompt_comparison_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path).copy()
    frame["gold_index"] = pd.to_numeric(frame["gold_index"], errors="coerce")
    frame["accuracy_pct"] = frame["accuracy_em"] * 100.0
    frame = frame.sort_values(["prompt_mode", "gold_index"]).reset_index(drop=True)
    return frame


def _plot_gap_scaling(ax: plt.Axes, rows: pd.DataFrame) -> None:
    ax.plot(
        rows["num_keys"],
        rows["edge_minus_middle_pp"],
        color=GEMINI_BLUE,
        linewidth=2.4,
        marker="o",
        markersize=6,
    )
    for row in rows.itertuples():
        ax.annotate(
            f"{row.edge_minus_middle_pp:.1f}",
            xy=(row.num_keys, row.edge_minus_middle_pp),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_title("A. Gap Grows with Context Length", loc="left")
    ax.set_xlabel("Number of key-value pairs")
    ax.set_ylabel("Gap (percentage points)")
    ax.set_xticks(rows["num_keys"].tolist())
    ax.set_ylim(0.0, max(18.0, rows["edge_minus_middle_pp"].max() + 2.0))
    _style_axis(ax)


def _plot_prompt_comparison(ax: plt.Axes, rows: pd.DataFrame) -> None:
    style_map = {
        "baseline": {
            "label": "Baseline",
            "linestyle": "-",
            "marker": "o",
            "markerfacecolor": GEMINI_BLUE,
        },
        "query_aware": {
            "label": "Query-aware",
            "linestyle": "--",
            "marker": "s",
            "markerfacecolor": "white",
        },
    }
    for prompt_mode in ["baseline", "query_aware"]:
        group = rows[rows["prompt_mode"] == prompt_mode].sort_values("gold_index")
        if group.empty:
            continue
        style = style_map[prompt_mode]
        ax.plot(
            group["gold_index"],
            group["accuracy_pct"],
            color=GEMINI_BLUE,
            linewidth=2.4,
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=6,
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=GEMINI_BLUE,
            markeredgewidth=1.4,
            label=style["label"],
        )
    ax.set_title("B. 1200 Keys: Prompting Comparison", loc="left")
    ax.set_xlabel("Target position")
    ax.set_ylabel("Exact match accuracy")
    ax.set_xticks(sorted(rows["gold_index"].dropna().astype(int).unique().tolist()))
    ax.set_ylim(75.0, 101.5)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.legend(frameon=False, loc="lower left")
    _style_axis(ax)


def _plot_model_comparison(ax: plt.Axes, rows: pd.DataFrame) -> None:
    style_by_model = {
        "google/gemini-2.0-flash-lite-001": {
            "label": "Gemini 2.0 Flash-Lite",
            "color": GEMINI_BLUE,
            "marker": "o",
            "markerfacecolor": GEMINI_BLUE,
        },
        "meta-llama/llama-3.3-70b-instruct:nitro": {
            "label": "Llama 3.3 70B",
            "color": LLAMA_TERRACOTTA,
            "marker": "s",
            "markerfacecolor": "white",
        },
    }
    for model_name, group in rows.groupby("model_name", sort=False):
        style = style_by_model.get(
            model_name,
            {
                "label": model_name,
                "color": GEMINI_BLUE,
                "marker": "o",
                "markerfacecolor": "white",
            },
        )
        sorted_group = group.sort_values("gold_index")
        ax.plot(
            sorted_group["gold_index"],
            sorted_group["accuracy_pct"],
            color=style["color"],
            linewidth=2.4,
            linestyle="-",
            marker=style["marker"],
            markersize=6,
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=style["color"],
            markeredgewidth=1.4,
            label=style["label"],
        )
    ax.set_title("C. 300 Keys: Gemini vs Llama", loc="left")
    ax.set_xlabel("Target position")
    ax.set_ylabel("Exact match accuracy")
    ax.set_xticks(sorted(rows["gold_index"].dropna().astype(int).unique().tolist()))
    ax.set_ylim(90.0, 101.0)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.legend(frameon=False, loc="lower left")
    _style_axis(ax)


def _build_single_gap_figure(rows: pd.DataFrame, output_dir: Path, stem_prefix: str) -> None:
    fig, ax = plt.subplots(figsize=(3.3, 2.6), constrained_layout=True)
    _plot_gap_scaling(ax, rows)
    _save(fig, output_dir / f"{stem_prefix}_gap_scaling")


def _build_single_prompt_figure(rows: pd.DataFrame, output_dir: Path, stem_prefix: str) -> None:
    fig, ax = plt.subplots(figsize=(4.1, 2.8), constrained_layout=True)
    _plot_prompt_comparison(ax, rows)
    _save(fig, output_dir / f"{stem_prefix}_prompt_comparison_1200")


def _build_composite_figure(gap_rows: pd.DataFrame, prompt_rows: pd.DataFrame, output_dir: Path, stem_prefix: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1), constrained_layout=True)
    _plot_gap_scaling(axes[0], gap_rows)
    _plot_prompt_comparison(axes[1], prompt_rows)
    _save(fig, output_dir / f"{stem_prefix}_main_figure")


def _build_single_model_figure(rows: pd.DataFrame, output_dir: Path, stem_prefix: str) -> None:
    fig, ax = plt.subplots(figsize=(4.1, 2.8), constrained_layout=True)
    _plot_model_comparison(ax, rows)
    _save(fig, output_dir / f"{stem_prefix}_model_comparison_300")


def _load_model_position_tables(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path).copy()
        if frame.empty:
            raise ValueError(f"Model position table is empty: {path}")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined["gold_index"] = pd.to_numeric(combined["gold_index"], errors="coerce")
    combined["accuracy_pct"] = combined["accuracy_em_all_examples"].fillna(combined["accuracy_em"]) * 100.0
    combined = combined.sort_values(["model_name", "gold_index"]).reset_index(drop=True)
    return combined


def main() -> int:
    args = parse_args()
    _apply_abstract_style()

    breakpoint_tables = [Path(path).resolve() for path in args.breakpoint_tables]
    prompt_comparison_table = args.prompt_comparison_table.resolve()
    output_dir = args.output_dir.resolve()

    missing = [str(path) for path in [*breakpoint_tables, prompt_comparison_table] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing input table(s): " + ", ".join(missing))

    gap_rows = _load_breakpoint_tables(breakpoint_tables)
    prompt_rows = _load_prompt_comparison_table(prompt_comparison_table)

    _build_single_gap_figure(gap_rows, output_dir, args.stem_prefix)
    _build_single_prompt_figure(prompt_rows, output_dir, args.stem_prefix)
    _build_composite_figure(gap_rows, prompt_rows, output_dir, args.stem_prefix)
    if args.model_position_tables:
        model_rows = _load_model_position_tables([Path(path).resolve() for path in args.model_position_tables])
        _build_single_model_figure(model_rows, output_dir, args.stem_prefix)

    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
