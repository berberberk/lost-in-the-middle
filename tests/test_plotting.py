"""Tests for plotting utilities used in reporting stages."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from litm_repro.hashing import sha256_file
from litm_repro.plotting import (
    save_breakpoint_curve,
    save_failure_composition_plot,
    save_latency_cost_plots,
    save_position_curve,
    save_prompt_comparison_curve,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _assert_artifact_bundle(
    *,
    png_path: Path,
    pdf_path: Path,
    csv_path: Path,
    meta_path: Path,
    input_table_path: Path,
    expected_plot_name: str,
) -> None:
    assert png_path.exists()
    assert pdf_path.exists()
    assert csv_path.exists()
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["plot_name"] == expected_plot_name
    assert meta["input_table_path"] == str(input_table_path.resolve())
    assert meta["input_sha256"] == sha256_file(input_table_path)
    assert isinstance(meta["plot_params"], dict)
    assert meta["n_rows"] > 0


def test_save_position_curve_writes_png_pdf_csv_and_meta(tmp_path: Path) -> None:
    rows = [
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 140, "gold_index": 0, "accuracy_em": 1.0},
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 140, "gold_index": 69, "accuracy_em": 0.2},
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 140, "gold_index": 139, "accuracy_em": 0.9},
    ]
    input_table_path = tmp_path / "metrics" / "position_curve.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_position_curve(
        rows,
        output_stem=tmp_path / "plots" / "position_curve",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
    )

    _assert_artifact_bundle(
        png_path=artifacts.png_path,
        pdf_path=artifacts.pdf_path,
        csv_path=artifacts.csv_path,
        meta_path=artifacts.meta_path,
        input_table_path=input_table_path,
        expected_plot_name="position_curve",
    )
    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert meta["plot_params"]["title"] == "KV Retrieval Accuracy by Target Position"
    assert meta["plot_params"]["x_label"] == "Target Key Position"
    assert meta["plot_params"]["y_label"] == "Exact Match Accuracy"
    assert meta["plot_params"]["y_limits"] is None
    assert "140 key-value pairs" in meta["plot_params"]["subtitle"]
    assert "Baseline Prompt" in meta["plot_params"]["subtitle"]
    assert "n=1 per target position" in meta["plot_params"]["subtitle"]


def test_save_breakpoint_curve_writes_artifacts(tmp_path: Path) -> None:
    rows = [
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 140, "edge_minus_middle_gap": 0.20},
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 300, "edge_minus_middle_gap": 0.35},
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 600, "edge_minus_middle_gap": 0.50},
    ]
    input_table_path = tmp_path / "metrics" / "breakpoint_curve.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_breakpoint_curve(
        rows,
        output_stem=tmp_path / "plots" / "breakpoint_curve",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
    )

    _assert_artifact_bundle(
        png_path=artifacts.png_path,
        pdf_path=artifacts.pdf_path,
        csv_path=artifacts.csv_path,
        meta_path=artifacts.meta_path,
        input_table_path=input_table_path,
        expected_plot_name="breakpoint_curve",
    )
    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert meta["plot_params"]["title"] == "Edge-Middle Accuracy Gap by Context Length"
    assert meta["plot_params"]["x_label"] == "Context Length (Key-Value Pairs)"
    assert meta["plot_params"]["y_label"] == "Edge-Middle Accuracy Gap"


def test_save_prompt_comparison_curve_writes_artifacts(tmp_path: Path) -> None:
    rows = [
        {"run_id": "r1", "prompt_mode": "baseline", "gold_index": 0, "accuracy_em": 0.90},
        {"run_id": "r1", "prompt_mode": "baseline", "gold_index": 69, "accuracy_em": 0.25},
        {"run_id": "r1", "prompt_mode": "query_aware", "gold_index": 0, "accuracy_em": 0.95},
        {"run_id": "r1", "prompt_mode": "query_aware", "gold_index": 69, "accuracy_em": 0.60},
    ]
    input_table_path = tmp_path / "metrics" / "prompt_comparison.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_prompt_comparison_curve(
        rows,
        output_stem=tmp_path / "plots" / "prompt_comparison_curve",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
    )

    _assert_artifact_bundle(
        png_path=artifacts.png_path,
        pdf_path=artifacts.pdf_path,
        csv_path=artifacts.csv_path,
        meta_path=artifacts.meta_path,
        input_table_path=input_table_path,
        expected_plot_name="prompt_comparison_curve",
    )
    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert meta["plot_params"]["title"] == "Baseline vs Query-Aware Prompting"
    assert meta["plot_params"]["x_label"] == "Target Key Position"
    assert meta["plot_params"]["y_label"] == "Exact Match Accuracy"
    assert meta["plot_params"]["legend_labels"] == ["Baseline Prompt", "Query-Aware Prompt"]


def test_save_failure_composition_plot_writes_artifacts_and_bucket_table(tmp_path: Path) -> None:
    rows = [
        {
            "gold_index": 0,
            "is_exact_match": True,
            "is_normalized_exact_match": True,
            "failure_category": "none",
        },
        {
            "gold_index": 0,
            "is_exact_match": False,
            "is_normalized_exact_match": True,
            "failure_category": "formatting_noise",
        },
        {
            "gold_index": 69,
            "is_exact_match": False,
            "is_normalized_exact_match": False,
            "failure_category": "provider_error",
        },
        {
            "gold_index": 69,
            "is_exact_match": False,
            "is_normalized_exact_match": False,
            "failure_category": "wrong_value",
        },
    ]
    input_table_path = tmp_path / "metrics" / "scored.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_failure_composition_plot(
        rows,
        output_stem=tmp_path / "plots" / "failure_composition",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
    )

    _assert_artifact_bundle(
        png_path=artifacts.png_path,
        pdf_path=artifacts.pdf_path,
        csv_path=artifacts.csv_path,
        meta_path=artifacts.meta_path,
        input_table_path=input_table_path,
        expected_plot_name="failure_composition",
    )

    csv_text = artifacts.csv_path.read_text(encoding="utf-8")
    assert "failure_bucket" in csv_text
    assert "exact_match" in csv_text
    assert "provider_failure" in csv_text
    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert meta["plot_params"]["title"] == "Error Composition by Target Position"
    assert meta["plot_params"]["x_label"] == "Target Key Position"
    assert meta["plot_params"]["y_label"] == "Share of Examples"
    assert meta["plot_params"]["y_limits"] is None
    assert meta["plot_params"]["bucket_display_labels"]["exact_match"] == "Exact Match"
    assert meta["plot_params"]["bucket_display_labels"]["wrong_value"] == "Incorrect Value"


def test_save_latency_cost_plots_writes_two_plot_bundles(tmp_path: Path) -> None:
    rows = [
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 140, "mean_latency_ms": 120.0, "sum_estimated_cost_usd": 0.10},
        {"run_id": "r1", "prompt_mode": "baseline", "num_keys": 300, "mean_latency_ms": 180.0, "sum_estimated_cost_usd": 0.15},
        {"run_id": "r1", "prompt_mode": "query_aware", "num_keys": 140, "mean_latency_ms": 130.0, "sum_estimated_cost_usd": 0.12},
        {"run_id": "r1", "prompt_mode": "query_aware", "num_keys": 300, "mean_latency_ms": 200.0, "sum_estimated_cost_usd": 0.18},
    ]
    input_table_path = tmp_path / "metrics" / "prompt_comparison.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_latency_cost_plots(
        rows,
        output_prefix=tmp_path / "plots" / "systems",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
    )

    latency = artifacts["latency"]
    cost = artifacts["cost"]
    _assert_artifact_bundle(
        png_path=latency.png_path,
        pdf_path=latency.pdf_path,
        csv_path=latency.csv_path,
        meta_path=latency.meta_path,
        input_table_path=input_table_path,
        expected_plot_name="latency_vs_context_length",
    )
    _assert_artifact_bundle(
        png_path=cost.png_path,
        pdf_path=cost.pdf_path,
        csv_path=cost.csv_path,
        meta_path=cost.meta_path,
        input_table_path=input_table_path,
        expected_plot_name="cost_vs_context_length",
    )
    latency_meta = json.loads(latency.meta_path.read_text(encoding="utf-8"))
    cost_meta = json.loads(cost.meta_path.read_text(encoding="utf-8"))
    assert latency_meta["plot_params"]["title"] == "Latency by Context Length"
    assert latency_meta["plot_params"]["x_label"] == "Context Length (Key-Value Pairs)"
    assert latency_meta["plot_params"]["legend_labels"] == ["Baseline Prompt", "Query-Aware Prompt"]
    assert cost_meta["plot_params"]["title"] == "Cost by Context Length"
    assert cost_meta["plot_params"]["x_label"] == "Context Length (Key-Value Pairs)"


def test_save_position_curve_persists_explicit_y_limits(tmp_path: Path) -> None:
    rows = [
        {"run_id": "r2", "prompt_mode": "baseline", "num_keys": 140, "gold_index": 0, "accuracy_em": 1.0},
        {"run_id": "r2", "prompt_mode": "baseline", "num_keys": 140, "gold_index": 69, "accuracy_em": 0.96},
    ]
    input_table_path = tmp_path / "metrics" / "position_curve_limits.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_position_curve(
        rows,
        output_stem=tmp_path / "plots" / "position_curve_limits",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
        y_limits=(0.0, 1.0),
    )

    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert meta["plot_params"]["y_limits"] == [0.0, 1.0]


def test_save_failure_composition_plot_persists_explicit_y_limits(tmp_path: Path) -> None:
    rows = [
        {"gold_index": 0, "is_exact_match": True, "is_normalized_exact_match": True, "failure_category": "none"},
        {"gold_index": 69, "is_exact_match": False, "is_normalized_exact_match": False, "failure_category": "wrong_value"},
    ]
    input_table_path = tmp_path / "metrics" / "scored_limits.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_failure_composition_plot(
        rows,
        output_stem=tmp_path / "plots" / "failure_composition_limits",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
        y_limits=(0.95, 1.0),
    )

    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert meta["plot_params"]["y_limits"] == [0.95, 1.0]


def test_save_position_curve_uses_per_point_sample_size_for_combined_multi_run_plot(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "run_id": "gemini_run",
            "model_name": "google/gemini-2.0-flash-lite-001",
            "prompt_mode": "baseline",
            "num_keys": 300,
            "gold_index": 0,
            "n_examples": 100,
            "accuracy_em": 0.98,
        },
        {
            "run_id": "gemini_run",
            "model_name": "google/gemini-2.0-flash-lite-001",
            "prompt_mode": "baseline",
            "num_keys": 300,
            "gold_index": 149,
            "n_examples": 100,
            "accuracy_em": 0.95,
        },
        {
            "run_id": "llama_run",
            "model_name": "meta-llama/llama-3.3-70b-instruct:nitro",
            "prompt_mode": "baseline",
            "num_keys": 300,
            "gold_index": 0,
            "n_examples": 100,
            "accuracy_em": 1.0,
        },
        {
            "run_id": "llama_run",
            "model_name": "meta-llama/llama-3.3-70b-instruct:nitro",
            "prompt_mode": "baseline",
            "num_keys": 300,
            "gold_index": 149,
            "n_examples": 100,
            "accuracy_em": 0.98,
        },
    ]
    input_table_path = tmp_path / "metrics" / "model_comparison_curve.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_position_curve(
        rows,
        output_stem=tmp_path / "plots" / "model_comparison_curve",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
        line_group_col="model_name",
    )

    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert "n=100 per target position" in meta["plot_params"]["subtitle"]
    assert "n=400" not in meta["plot_params"]["subtitle"]


def test_save_failure_composition_plot_uses_per_position_sample_size(tmp_path: Path) -> None:
    rows = [
        {
            "gold_index": 0,
            "is_exact_match": True,
            "is_normalized_exact_match": True,
            "failure_category": "none",
        },
        {
            "gold_index": 0,
            "is_exact_match": False,
            "is_normalized_exact_match": False,
            "failure_category": "wrong_value",
        },
        {
            "gold_index": 69,
            "is_exact_match": False,
            "is_normalized_exact_match": False,
            "failure_category": "provider_error",
        },
        {
            "gold_index": 69,
            "is_exact_match": False,
            "is_normalized_exact_match": False,
            "failure_category": "wrong_value",
        },
    ]
    input_table_path = tmp_path / "metrics" / "failure_subtitle.csv"
    _write_csv(input_table_path, rows)

    artifacts = save_failure_composition_plot(
        rows,
        output_stem=tmp_path / "plots" / "failure_subtitle",
        input_table_path=input_table_path,
        script_version="plot_test_v1",
    )

    meta = json.loads(artifacts.meta_path.read_text(encoding="utf-8"))
    assert "n=2 per target position" in meta["plot_params"]["subtitle"]
