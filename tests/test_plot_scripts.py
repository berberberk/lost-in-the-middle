"""CLI tests for plotting entrypoint scripts."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from litm_repro.io_utils import write_jsonl


def _script_path(name: str) -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / name


def _parse_last_json_line(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        if not candidate.startswith("{"):
            continue
        return json.loads(candidate)
    raise AssertionError(f"No JSON line found in output:\n{output}")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_plot_position_curves_supports_run_id_resolution(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    input_table_path = output_root / "metrics" / "run_plot_30_position_curve.csv"
    _write_csv(
        input_table_path,
        [
            {"run_id": "run_plot_30", "prompt_mode": "baseline", "gold_index": 0, "accuracy_em": 0.9, "n_examples": 20},
            {"run_id": "run_plot_30", "prompt_mode": "baseline", "gold_index": 69, "accuracy_em": 0.4, "n_examples": 20},
            {"run_id": "run_plot_30", "prompt_mode": "baseline", "gold_index": 139, "accuracy_em": 0.85, "n_examples": 20},
        ],
    )

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path("plot_position_curves.py")),
        "--run-id",
        "run_plot_30",
        "--title-suffix",
        "Smoke",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert Path(payload["input_table_path"]) == input_table_path
    assert Path(payload["png_path"]).exists()
    assert Path(payload["pdf_path"]).exists()
    assert Path(payload["csv_path"]).exists()
    assert Path(payload["meta_path"]).exists()
    assert Path(payload["zoomed_png_path"]).exists()
    assert Path(payload["zoomed_pdf_path"]).exists()
    assert Path(payload["zoomed_csv_path"]).exists()
    assert Path(payload["zoomed_meta_path"]).exists()
    full_meta = json.loads(Path(payload["meta_path"]).read_text(encoding="utf-8"))
    zoomed_meta = json.loads(Path(payload["zoomed_meta_path"]).read_text(encoding="utf-8"))
    assert full_meta["plot_params"]["y_limits"] == [0.0, 1.0]
    assert zoomed_meta["plot_params"]["y_limits"] != [0.0, 1.0]


def test_plot_breakpoint_curve_supports_direct_input_table(tmp_path: Path) -> None:
    input_table_path = tmp_path / "tables" / "breakpoint_custom.csv"
    output_dir = tmp_path / "plots"
    _write_csv(
        input_table_path,
        [
            {"run_id": "run_plot_31", "prompt_mode": "baseline", "num_keys": 140, "edge_minus_middle_gap": 0.12, "n_examples": 50},
            {"run_id": "run_plot_31", "prompt_mode": "baseline", "num_keys": 300, "edge_minus_middle_gap": 0.28, "n_examples": 50},
            {"run_id": "run_plot_31", "prompt_mode": "baseline", "num_keys": 600, "edge_minus_middle_gap": 0.41, "n_examples": 50},
        ],
    )

    command = [
        sys.executable,
        str(_script_path("plot_breakpoint_curve.py")),
        "--input-table",
        str(input_table_path),
        "--output-dir",
        str(output_dir),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert Path(payload["input_table_path"]) == input_table_path.resolve()
    assert Path(payload["png_path"]) == output_dir / "breakpoint_custom_breakpoint_curve.png"
    assert Path(payload["pdf_path"]).exists()
    assert Path(payload["csv_path"]).exists()
    assert Path(payload["meta_path"]).exists()


def test_plot_error_slices_supports_run_id_resolution_from_scored_jsonl(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    scored_path = output_root / "scored" / "run_plot_32.jsonl"
    write_jsonl(
        scored_path,
        [
            {
                "run_id": "run_plot_32",
                "gold_index": 0,
                "is_exact_match": True,
                "is_normalized_exact_match": True,
                "failure_category": "none",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 34,
                "is_exact_match": True,
                "is_normalized_exact_match": True,
                "failure_category": "none",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 34,
                "is_exact_match": True,
                "is_normalized_exact_match": True,
                "failure_category": "none",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 34,
                "is_exact_match": False,
                "is_normalized_exact_match": True,
                "failure_category": "formatting_noise",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 69,
                "is_exact_match": True,
                "is_normalized_exact_match": True,
                "failure_category": "none",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 69,
                "is_exact_match": True,
                "is_normalized_exact_match": True,
                "failure_category": "none",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 69,
                "is_exact_match": False,
                "is_normalized_exact_match": False,
                "failure_category": "provider_error",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 139,
                "is_exact_match": True,
                "is_normalized_exact_match": True,
                "failure_category": "none",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 139,
                "is_exact_match": True,
                "is_normalized_exact_match": True,
                "failure_category": "none",
            },
            {
                "run_id": "run_plot_32",
                "gold_index": 139,
                "is_exact_match": False,
                "is_normalized_exact_match": False,
                "failure_category": "wrong_value",
            },
        ],
    )

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path("plot_error_slices.py")),
        "--run-id",
        "run_plot_32",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert Path(payload["input_table_path"]) == scored_path
    assert Path(payload["png_path"]).exists()
    assert Path(payload["pdf_path"]).exists()
    assert Path(payload["csv_path"]).exists()
    assert Path(payload["meta_path"]).exists()
    assert Path(payload["zoomed_png_path"]).exists()
    assert Path(payload["zoomed_pdf_path"]).exists()
    assert Path(payload["zoomed_csv_path"]).exists()
    assert Path(payload["zoomed_meta_path"]).exists()
    full_meta = json.loads(Path(payload["meta_path"]).read_text(encoding="utf-8"))
    zoomed_meta = json.loads(Path(payload["zoomed_meta_path"]).read_text(encoding="utf-8"))
    assert full_meta["plot_params"]["y_limits"] == [0.0, 1.0]
    assert zoomed_meta["plot_params"]["y_limits"] != [0.0, 1.0]

    csv_text = Path(payload["csv_path"]).read_text(encoding="utf-8")
    assert "failure_bucket" in csv_text


def test_plot_prompt_comparison_merges_two_run_ids_and_writes_artifacts(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    baseline_position_path = output_root / "metrics" / "run_base_position_curve.csv"
    query_position_path = output_root / "metrics" / "run_query_position_curve.csv"
    baseline_prompt_path = output_root / "metrics" / "run_base_prompt_comparison.csv"
    query_prompt_path = output_root / "metrics" / "run_query_prompt_comparison.csv"

    _write_csv(
        baseline_position_path,
        [
            {
                "run_id": "run_base",
                "provider": "openrouter",
                "model_name": "test/model",
                "prompt_mode": "baseline",
                "num_keys": 1200,
                "gold_index": 0,
                "accuracy_em": 0.92,
            },
            {
                "run_id": "run_base",
                "provider": "openrouter",
                "model_name": "test/model",
                "prompt_mode": "baseline",
                "num_keys": 1200,
                "gold_index": 599,
                "accuracy_em": 0.31,
            },
        ],
    )
    _write_csv(
        query_position_path,
        [
            {
                "run_id": "run_query",
                "provider": "openrouter",
                "model_name": "test/model",
                "prompt_mode": "query_aware",
                "num_keys": 1200,
                "gold_index": 0,
                "accuracy_em": 0.95,
            },
            {
                "run_id": "run_query",
                "provider": "openrouter",
                "model_name": "test/model",
                "prompt_mode": "query_aware",
                "num_keys": 1200,
                "gold_index": 599,
                "accuracy_em": 0.62,
            },
        ],
    )
    _write_csv(
        baseline_prompt_path,
        [
            {
                "run_id": "run_base",
                "provider": "openrouter",
                "model_name": "test/model",
                "prompt_mode": "baseline",
                "num_keys": 1200,
                "accuracy_em": 0.61,
                "mean_latency_ms": 3010.0,
                "sum_estimated_cost_usd": 0.31,
            }
        ],
    )
    _write_csv(
        query_prompt_path,
        [
            {
                "run_id": "run_query",
                "provider": "openrouter",
                "model_name": "test/model",
                "prompt_mode": "query_aware",
                "num_keys": 1200,
                "accuracy_em": 0.74,
                "mean_latency_ms": 3230.0,
                "sum_estimated_cost_usd": 0.36,
            }
        ],
    )

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path("plot_prompt_comparison.py")),
        "--baseline-run-id",
        "run_base",
        "--query-aware-run-id",
        "run_query",
        "--comparison-name",
        "hardest_length_compare",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["comparison_name"] == "hardest_length_compare"
    assert Path(payload["merged_position_csv_path"]).exists()
    assert Path(payload["merged_prompt_csv_path"]).exists()
    assert Path(payload["prompt_curve_png_path"]).exists()
    assert Path(payload["prompt_curve_pdf_path"]).exists()
    assert Path(payload["prompt_curve_meta_path"]).exists()
    assert Path(payload["prompt_curve_zoomed_png_path"]).exists()
    assert Path(payload["prompt_curve_zoomed_pdf_path"]).exists()
    assert Path(payload["prompt_curve_zoomed_meta_path"]).exists()
    assert Path(payload["latency_png_path"]).exists()
    assert Path(payload["cost_png_path"]).exists()
    prompt_meta = json.loads(Path(payload["prompt_curve_meta_path"]).read_text(encoding="utf-8"))
    prompt_zoomed_meta = json.loads(Path(payload["prompt_curve_zoomed_meta_path"]).read_text(encoding="utf-8"))
    assert prompt_meta["plot_params"]["y_limits"] == [0.0, 1.0]
    assert prompt_zoomed_meta["plot_params"]["y_limits"] != [0.0, 1.0]

    merged_csv_text = Path(payload["merged_position_csv_path"]).read_text(encoding="utf-8")
    assert "baseline" in merged_csv_text
    assert "query_aware" in merged_csv_text


def test_plot_model_comparison_merges_two_model_runs_and_writes_artifacts(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    gemini_position_path = output_root / "metrics" / "run_gemini_position_curve.csv"
    qwen_position_path = output_root / "metrics" / "run_qwen_position_curve.csv"
    gemini_prompt_path = output_root / "metrics" / "run_gemini_prompt_comparison.csv"
    qwen_prompt_path = output_root / "metrics" / "run_qwen_prompt_comparison.csv"

    _write_csv(
        gemini_position_path,
        [
            {
                "run_id": "run_gemini",
                "provider": "openrouter",
                "model_name": "google/gemini-2.0-flash-lite-001",
                "prompt_mode": "baseline",
                "num_keys": 300,
                "gold_index": 0,
                "accuracy_em": 0.98,
            },
            {
                "run_id": "run_gemini",
                "provider": "openrouter",
                "model_name": "google/gemini-2.0-flash-lite-001",
                "prompt_mode": "baseline",
                "num_keys": 300,
                "gold_index": 149,
                "accuracy_em": 0.92,
            },
        ],
    )
    _write_csv(
        qwen_position_path,
        [
            {
                "run_id": "run_qwen",
                "provider": "openrouter",
                "model_name": "qwen/qwen-2.5-72b-instruct",
                "prompt_mode": "baseline",
                "num_keys": 300,
                "gold_index": 0,
                "accuracy_em": 0.95,
            },
            {
                "run_id": "run_qwen",
                "provider": "openrouter",
                "model_name": "qwen/qwen-2.5-72b-instruct",
                "prompt_mode": "baseline",
                "num_keys": 300,
                "gold_index": 149,
                "accuracy_em": 0.84,
            },
        ],
    )
    _write_csv(
        gemini_prompt_path,
        [
            {
                "run_id": "run_gemini",
                "provider": "openrouter",
                "model_name": "google/gemini-2.0-flash-lite-001",
                "prompt_mode": "baseline",
                "num_keys": 300,
                "accuracy_em": 0.95,
                "mean_latency_ms": 1410.0,
                "sum_estimated_cost_usd": 0.81,
            }
        ],
    )
    _write_csv(
        qwen_prompt_path,
        [
            {
                "run_id": "run_qwen",
                "provider": "openrouter",
                "model_name": "qwen/qwen-2.5-72b-instruct",
                "prompt_mode": "baseline",
                "num_keys": 300,
                "accuracy_em": 0.90,
                "mean_latency_ms": 2675.0,
                "sum_estimated_cost_usd": 1.28,
            }
        ],
    )

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path("plot_model_comparison.py")),
        "--run-id-a",
        "run_gemini",
        "--run-id-b",
        "run_qwen",
        "--comparison-name",
        "kv300_gemini_vs_qwen",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["comparison_name"] == "kv300_gemini_vs_qwen"
    assert Path(payload["merged_position_csv_path"]).exists()
    assert Path(payload["merged_prompt_csv_path"]).exists()
    assert Path(payload["comparison_curve_png_path"]).exists()
    assert Path(payload["comparison_curve_pdf_path"]).exists()
    assert Path(payload["comparison_curve_meta_path"]).exists()
    assert Path(payload["comparison_curve_zoomed_png_path"]).exists()
    assert Path(payload["comparison_curve_zoomed_pdf_path"]).exists()
    assert Path(payload["comparison_curve_zoomed_meta_path"]).exists()
    assert Path(payload["latency_png_path"]).exists()
    assert Path(payload["cost_png_path"]).exists()

    curve_meta = json.loads(Path(payload["comparison_curve_meta_path"]).read_text(encoding="utf-8"))
    zoomed_meta = json.loads(Path(payload["comparison_curve_zoomed_meta_path"]).read_text(encoding="utf-8"))
    assert curve_meta["plot_params"]["line_group_col"] == "model_name"
    assert curve_meta["plot_params"]["legend_labels"] == [
        "Gemini 2.0 Flash Lite",
        "Qwen 2.5 72B Instruct",
    ]
    assert curve_meta["plot_params"]["y_limits"] == [0.0, 1.0]
    assert zoomed_meta["plot_params"]["y_limits"] != [0.0, 1.0]
