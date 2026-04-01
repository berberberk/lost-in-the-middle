"""CLI tests for `scripts/aggregate_metrics.py`."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from litm_repro.io_utils import write_jsonl


def _script_path() -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / "aggregate_metrics.py"


def _parse_last_json_line(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        if not candidate.startswith("{"):
            continue
        return json.loads(candidate)
    raise AssertionError(f"No JSON line found in output:\n{output}")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _build_scored_record(
    *,
    run_id: str,
    prompt_mode: str,
    gold_index: int,
    is_exact_match: bool,
    is_normalized_exact_match: bool,
    parse_success: bool,
    failure_category: str,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "provider": "openrouter",
        "model_name": "test/model",
        "prompt_mode": prompt_mode,
        "num_keys": 140,
        "gold_index": gold_index,
        "status": "ok",
        "parsed_prediction": "value_x",
        "gold_value": "value_x" if is_exact_match else "value_y",
        "is_exact_match": is_exact_match,
        "is_normalized_exact_match": is_normalized_exact_match,
        "parse_success": parse_success,
        "failure_category": failure_category,
        "latency_ms": latency_ms,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost_usd": cost_usd,
        },
    }


def test_aggregate_metrics_writes_position_breakpoint_and_prompt_tables(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    scored_path = output_root / "scored" / "run_agg_001.jsonl"
    write_jsonl(
        scored_path,
        [
            _build_scored_record(
                run_id="run_agg_001",
                prompt_mode="baseline",
                gold_index=0,
                is_exact_match=True,
                is_normalized_exact_match=True,
                parse_success=True,
                failure_category="none",
                latency_ms=100.0,
                input_tokens=1000,
                output_tokens=10,
                cost_usd=0.01,
            ),
            _build_scored_record(
                run_id="run_agg_001",
                prompt_mode="baseline",
                gold_index=69,
                is_exact_match=False,
                is_normalized_exact_match=False,
                parse_success=False,
                failure_category="parser_error",
                latency_ms=200.0,
                input_tokens=1200,
                output_tokens=12,
                cost_usd=0.02,
            ),
            _build_scored_record(
                run_id="run_agg_001",
                prompt_mode="baseline",
                gold_index=139,
                is_exact_match=True,
                is_normalized_exact_match=True,
                parse_success=True,
                failure_category="none",
                latency_ms=300.0,
                input_tokens=1300,
                output_tokens=13,
                cost_usd=0.03,
            ),
            _build_scored_record(
                run_id="run_agg_001",
                prompt_mode="query_aware",
                gold_index=0,
                is_exact_match=True,
                is_normalized_exact_match=True,
                parse_success=True,
                failure_category="none",
                latency_ms=110.0,
                input_tokens=900,
                output_tokens=9,
                cost_usd=0.01,
            ),
            _build_scored_record(
                run_id="run_agg_001",
                prompt_mode="query_aware",
                gold_index=69,
                is_exact_match=True,
                is_normalized_exact_match=True,
                parse_success=True,
                failure_category="none",
                latency_ms=210.0,
                input_tokens=950,
                output_tokens=10,
                cost_usd=0.01,
            ),
            _build_scored_record(
                run_id="run_agg_001",
                prompt_mode="query_aware",
                gold_index=139,
                is_exact_match=True,
                is_normalized_exact_match=True,
                parse_success=True,
                failure_category="none",
                latency_ms=310.0,
                input_tokens=1000,
                output_tokens=11,
                cost_usd=0.01,
            ),
        ],
    )

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--run-id",
        "run_agg_001",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    position_csv = Path(payload["position_curve_csv_path"])
    breakpoint_csv = Path(payload["breakpoint_curve_csv_path"])
    prompt_csv = Path(payload["prompt_comparison_csv_path"])
    position_json = Path(payload["position_curve_json_path"])
    breakpoint_json = Path(payload["breakpoint_curve_json_path"])
    prompt_json = Path(payload["prompt_comparison_json_path"])

    assert position_csv.exists()
    assert breakpoint_csv.exists()
    assert prompt_csv.exists()
    assert position_json.exists()
    assert breakpoint_json.exists()
    assert prompt_json.exists()

    assert position_csv.name == "run_agg_001_position_curve.csv"
    assert breakpoint_csv.name == "run_agg_001_breakpoint_curve.csv"
    assert prompt_csv.name == "run_agg_001_prompt_comparison.csv"

    position_rows = _read_csv_rows(position_csv)
    required_position_columns = {
        "run_id",
        "provider",
        "model_name",
        "prompt_mode",
        "num_keys",
        "gold_index",
        "n_examples",
        "n_provider_successes",
        "n_provider_failures",
        "provider_success_rate",
        "accuracy_em",
        "accuracy_em_all_examples",
        "accuracy_normalized_em",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "mean_input_tokens",
        "mean_output_tokens",
        "sum_total_tokens",
        "sum_estimated_cost_usd",
        "error_rate",
    }
    assert required_position_columns.issubset(position_rows[0].keys())

    breakpoint_rows = json.loads(breakpoint_json.read_text(encoding="utf-8"))["rows"]
    baseline_breakpoint = next(row for row in breakpoint_rows if row["prompt_mode"] == "baseline")
    assert baseline_breakpoint["edge_mean_accuracy"] == pytest.approx(1.0)
    assert baseline_breakpoint["middle_mean_accuracy"] == pytest.approx(0.0)
    assert baseline_breakpoint["edge_minus_middle_gap"] == pytest.approx(1.0)

    prompt_rows = json.loads(prompt_json.read_text(encoding="utf-8"))["rows"]
    assert len(prompt_rows) == 2
    baseline_prompt = next(row for row in prompt_rows if row["prompt_mode"] == "baseline")
    query_aware_prompt = next(row for row in prompt_rows if row["prompt_mode"] == "query_aware")
    assert baseline_prompt["accuracy_em"] == pytest.approx(2 / 3)
    assert query_aware_prompt["accuracy_em"] == pytest.approx(1.0)


def test_aggregate_metrics_accepts_direct_scored_path_and_output_dir(tmp_path: Path) -> None:
    scored_path = tmp_path / "inputs" / "custom_scored.jsonl"
    write_jsonl(
        scored_path,
        [
            _build_scored_record(
                run_id="custom_run",
                prompt_mode="baseline",
                gold_index=0,
                is_exact_match=True,
                is_normalized_exact_match=True,
                parse_success=True,
                failure_category="none",
                latency_ms=123.0,
                input_tokens=321,
                output_tokens=12,
                cost_usd=0.05,
            )
        ],
    )
    output_dir = tmp_path / "artifact_dir"

    command = [
        sys.executable,
        str(_script_path()),
        "--scored-path",
        str(scored_path),
        "--output-dir",
        str(output_dir),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert Path(payload["position_curve_csv_path"]) == output_dir / "custom_scored_position_curve.csv"
    assert Path(payload["breakpoint_curve_csv_path"]) == output_dir / "custom_scored_breakpoint_curve.csv"
    assert Path(payload["prompt_comparison_csv_path"]) == output_dir / "custom_scored_prompt_comparison.csv"
