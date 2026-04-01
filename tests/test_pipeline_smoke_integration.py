"""End-to-end smoke integration test for the KV mini-pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.io_utils import read_json, write_jsonl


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


def _run_command(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    return _parse_last_json_line(result.stdout)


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
        metadata={"generator": "integration_test"},
    )


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_manifests(tmp_path: Path, *, subset_path: Path) -> Path:
    model_config_path = tmp_path / "configs" / "models" / "local_stub.yaml"
    prompt_config_path = tmp_path / "configs" / "prompts" / "baseline.yaml"
    experiment_config_path = tmp_path / "configs" / "experiments" / "smoke_integration.yaml"

    _write_yaml(
        model_config_path,
        {
            "config_version": 1,
            "model_name": "local_stub",
            "provider": {"type": "local", "model": "local/qwen3-3b"},
            "request": {
                "max_output_tokens": 12,
                "temperature": 0.0,
                "top_p": 1.0,
                "timeout_seconds": 5.0,
            },
            "retry": {
                "max_retries": 0,
                "backoff_initial_seconds": 0.01,
                "backoff_max_seconds": 0.05,
                "jitter_ratio": 0.0,
            },
            "pricing": {
                "input_cost_per_1k_tokens": 0.0,
                "output_cost_per_1k_tokens": 0.0,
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
            "instructions": {
                "task": "Return the value associated with the target key.",
                "format": "Return only the value string.",
            },
            "output_constraints": {
                "return_only_value": True,
                "forbid_explanations": True,
            },
        },
    )
    _write_yaml(
        experiment_config_path,
        {
            "config_version": 1,
            "experiment_name": "smoke_integration",
            "run_group": "tests",
            "seed": 101,
            "model_config": str(model_config_path),
            "prompt_config": str(prompt_config_path),
            "subset": {
                "name": "smoke_subset",
                "kind": "single",
                "num_keys": 5,
                "positions": [0, 2, 4],
                "n_per_position": 2,
            },
            "input": {
                "path": str(subset_path),
                "num_keys": 5,
            },
            "evaluation": {
                "metric_primary": "exact_match",
                "metric_secondary": "normalized_exact_match",
            },
            "logging": {
                "save_prompts": True,
                "save_raw_responses": True,
                "save_usage": True,
                "sample_debug_examples": 2,
            },
            "cost_control": {
                "max_total_cost_usd": 100.0,
                "stop_on_error_rate": 1.0,
            },
        },
    )
    return experiment_config_path


def test_pipeline_smoke_integration_end_to_end(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    subset_path = tmp_path / "data" / "subset_smoke.jsonl"
    examples = [
        _build_example(num_keys=5, gold_index=0, prefix="s1"),
        _build_example(num_keys=5, gold_index=2, prefix="s2"),
        _build_example(num_keys=5, gold_index=4, prefix="s3"),
        _build_example(num_keys=5, gold_index=0, prefix="s4"),
        _build_example(num_keys=5, gold_index=2, prefix="s5"),
        _build_example(num_keys=5, gold_index=4, prefix="s6"),
    ]
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_manifests(tmp_path, subset_path=subset_path)

    run_payload = _run_command(
        [
            sys.executable,
            str(_script_path("run_kv_inference.py")),
            "--config",
            str(experiment_config_path),
            "--output-root",
            str(output_root),
        ]
    )
    assert run_payload["mode"] == "run"
    run_id = str(run_payload["run_id"])
    run_metadata_path = Path(run_payload["run_metadata_path"])
    assert run_payload["n_examples_processed"] == 6
    assert run_payload["n_provider_failures"] == 0
    assert run_payload["n_parse_failures"] == 0
    assert run_metadata_path.exists()

    score_payload = _run_command(
        [
            sys.executable,
            str(_script_path("score_kv_predictions.py")),
            "--run-id",
            run_id,
            "--output-root",
            str(output_root),
        ]
    )
    assert Path(score_payload["scored_path"]).exists()
    assert score_payload["n_examples"] == 6

    aggregate_payload = _run_command(
        [
            sys.executable,
            str(_script_path("aggregate_metrics.py")),
            "--run-id",
            run_id,
            "--output-root",
            str(output_root),
        ]
    )
    assert Path(aggregate_payload["position_curve_csv_path"]).exists()
    assert Path(aggregate_payload["breakpoint_curve_csv_path"]).exists()
    assert Path(aggregate_payload["prompt_comparison_csv_path"]).exists()

    position_plot_payload = _run_command(
        [
            sys.executable,
            str(_script_path("plot_position_curves.py")),
            "--run-id",
            run_id,
            "--output-root",
            str(output_root),
        ]
    )
    breakpoint_plot_payload = _run_command(
        [
            sys.executable,
            str(_script_path("plot_breakpoint_curve.py")),
            "--run-id",
            run_id,
            "--output-root",
            str(output_root),
        ]
    )
    error_plot_payload = _run_command(
        [
            sys.executable,
            str(_script_path("plot_error_slices.py")),
            "--run-id",
            run_id,
            "--output-root",
            str(output_root),
        ]
    )

    assert Path(position_plot_payload["png_path"]).exists()
    assert Path(breakpoint_plot_payload["png_path"]).exists()
    assert Path(error_plot_payload["png_path"]).exists()

    report_payload = _run_command(
        [
            sys.executable,
            str(_script_path("build_run_report.py")),
            "--run-id",
            run_id,
            "--output-root",
            str(output_root),
        ]
    )
    report_path = Path(report_payload["report_path"])
    assert report_path.exists()

    report_text = report_path.read_text(encoding="utf-8")
    assert "## Run Metadata" in report_text
    assert "## Key Metrics" in report_text
    assert "## Artifact Inventory" in report_text
    assert run_id in report_text

    metadata = read_json(run_metadata_path)
    assert metadata["n_examples_processed"] == 6
    assert metadata["n_provider_failures"] == 0
    assert metadata["n_parse_failures"] == 0
