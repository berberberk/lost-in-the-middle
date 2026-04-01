"""CLI tests for `scripts/run_kv_batch.py`."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.io_utils import write_jsonl


def _build_example(num_keys: int, gold_index: int, prefix: str) -> CanonicalKvExample:
    ordered_pairs = [(f"{prefix}_k{index}", f"{prefix}_v{index}") for index in range(num_keys)]
    key, value = ordered_pairs[gold_index]
    return build_canonical_example(
        {
            "ordered_kv_records": ordered_pairs,
            "key": key,
            "value": value,
        },
        source="generated",
        metadata={"generator": "test"},
    )


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_test_manifest(
    tmp_path: Path,
    *,
    experiment_name: str,
    subset_path: Path,
    stub_mode: str | None = None,
    stop_on_error_rate: float = 1.0,
) -> Path:
    model_config_path = tmp_path / "configs" / "models" / f"{experiment_name}_local_stub.yaml"
    prompt_config_path = tmp_path / "configs" / "prompts" / f"{experiment_name}_baseline.yaml"
    experiment_config_path = tmp_path / "configs" / "experiments" / f"{experiment_name}.yaml"

    request_payload: dict[str, Any] = {
        "max_output_tokens": 12,
        "temperature": 0.0,
        "top_p": 1.0,
        "timeout_seconds": 5.0,
    }
    if stub_mode is not None:
        request_payload["metadata"] = {"stub_mode": stub_mode}

    _write_yaml(
        model_config_path,
        {
            "config_version": 1,
            "model_name": "local_stub",
            "provider": {"type": "local", "model": "local/qwen3-3b"},
            "request": request_payload,
            "retry": {
                "max_retries": 0,
                "backoff_initial_seconds": 0.01,
                "backoff_max_seconds": 0.05,
                "jitter_ratio": 0.0,
            },
        },
    )
    _write_yaml(
        prompt_config_path,
        {
            "config_version": 1,
            "prompt_name": "baseline",
            "mode": "baseline",
            "template_name": "kv_baseline_v1",
            "template_version": "kv_baseline_v1",
            "instructions": {"task": "task", "format": "format"},
            "output_constraints": {"return_only_value": True, "forbid_explanations": True},
        },
    )
    _write_yaml(
        experiment_config_path,
        {
            "config_version": 1,
            "experiment_name": experiment_name,
            "run_group": "tests",
            "seed": 101,
            "model_config": str(model_config_path),
            "prompt_config": str(prompt_config_path),
            "subset": {
                "name": "runner_subset",
                "kind": "single",
                "num_keys": 4,
                "positions": [1, 2],
                "n_per_position": 10,
            },
            "input": {
                "path": str(subset_path),
                "num_keys": 4,
            },
            "evaluation": {
                "metric_primary": "exact_match",
                "metric_secondary": "normalized_exact_match",
            },
            "logging": {
                "save_prompts": True,
                "save_raw_responses": True,
                "save_usage": True,
                "sample_debug_examples": 1,
            },
            "cost_control": {
                "max_total_cost_usd": 100.0,
                "stop_on_error_rate": stop_on_error_rate,
            },
        },
    )
    return experiment_config_path


def _parse_last_json_line(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        if not candidate.startswith("{"):
            continue
        return json.loads(candidate)
    raise AssertionError(f"No JSON line found in output:\n{output}")


def _script_path() -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / "run_kv_batch.py"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_run_kv_batch_runs_multiple_configs_and_writes_reports(tmp_path: Path) -> None:
    subset_a_path = tmp_path / "data" / "subset_a.jsonl"
    write_jsonl(
        subset_a_path,
        (
            example.model_dump()
            for example in [
                _build_example(num_keys=4, gold_index=1, prefix="a1"),
                _build_example(num_keys=4, gold_index=2, prefix="a2"),
            ]
        ),
    )
    subset_b_path = tmp_path / "data" / "subset_b.jsonl"
    write_jsonl(
        subset_b_path,
        (
            example.model_dump()
            for example in [
                _build_example(num_keys=4, gold_index=0, prefix="b1"),
                _build_example(num_keys=4, gold_index=3, prefix="b2"),
            ]
        ),
    )
    config_a = _write_test_manifest(tmp_path, experiment_name="batch_a", subset_path=subset_a_path)
    config_b = _write_test_manifest(tmp_path, experiment_name="batch_b", subset_path=subset_b_path)
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--configs",
        str(config_a),
        str(config_b),
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["total_runs"] == 2
    assert payload["failed_runs"] == 0
    assert payload["succeeded_runs"] == 2

    csv_path = Path(payload["batch_csv_path"])
    md_path = Path(payload["batch_md_path"])
    assert csv_path.exists()
    assert md_path.exists()

    rows = _read_csv_rows(csv_path)
    assert len(rows) == 2
    assert {row["status"] for row in rows} == {"completed"}
    assert all(row["run_id"] for row in rows)
    assert all(row["n_examples"] == "2" for row in rows)
    assert all("duration_sec" in row for row in rows)

    report_text = md_path.read_text(encoding="utf-8")
    assert "batch_a" in report_text
    assert "batch_b" in report_text


def test_run_kv_batch_stop_on_first_failure_stops_early(tmp_path: Path) -> None:
    subset_path = tmp_path / "data" / "subset_stop_on_first.jsonl"
    write_jsonl(
        subset_path,
        (
            example.model_dump()
            for example in [
                _build_example(num_keys=4, gold_index=1, prefix="s1"),
                _build_example(num_keys=4, gold_index=2, prefix="s2"),
            ]
        ),
    )
    valid_config = _write_test_manifest(tmp_path, experiment_name="batch_valid", subset_path=subset_path)
    missing_config = tmp_path / "configs" / "experiments" / "missing.yaml"
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--configs",
        str(missing_config),
        str(valid_config),
        "--stop-on-first-failure",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 1, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["total_runs"] == 1
    assert payload["failed_runs"] == 1
    assert payload["stopped_early"] is True

    rows = _read_csv_rows(Path(payload["batch_csv_path"]))
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert rows[0]["run_id"] == ""


def test_run_kv_batch_continue_on_failure_processes_remaining_configs(tmp_path: Path) -> None:
    subset_path = tmp_path / "data" / "subset_continue.jsonl"
    write_jsonl(
        subset_path,
        (
            example.model_dump()
            for example in [
                _build_example(num_keys=4, gold_index=0, prefix="c1"),
                _build_example(num_keys=4, gold_index=3, prefix="c2"),
            ]
        ),
    )
    valid_config = _write_test_manifest(tmp_path, experiment_name="batch_continue", subset_path=subset_path)
    missing_config = tmp_path / "configs" / "experiments" / "missing_continue.yaml"
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--configs",
        str(missing_config),
        str(valid_config),
        "--continue-on-failure",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 1, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["total_runs"] == 2
    assert payload["failed_runs"] == 1
    assert payload["succeeded_runs"] == 1
    assert payload["stopped_early"] is False

    rows = _read_csv_rows(Path(payload["batch_csv_path"]))
    assert len(rows) == 2
    assert rows[0]["status"] == "failed"
    assert rows[1]["status"] == "completed"
    assert rows[1]["run_id"] != ""

