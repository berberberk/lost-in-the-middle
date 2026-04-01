"""CLI tests for `scripts/run_kv_inference.py`."""

from __future__ import annotations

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


def _write_test_manifests(
    tmp_path: Path,
    *,
    subset_path: Path,
    stub_mode: str | None = None,
    stop_on_error_rate: float = 1.0,
) -> Path:
    model_config_path = tmp_path / "configs" / "models" / "local_stub.yaml"
    prompt_config_path = tmp_path / "configs" / "prompts" / "baseline.yaml"
    experiment_config_path = tmp_path / "configs" / "experiments" / "runner_script_test.yaml"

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
            "pricing": {
                "input_cost_per_1k_tokens": 0.2,
                "output_cost_per_1k_tokens": 0.4,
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
            "experiment_name": "runner_script_test",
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
                "sample_debug_examples": 2,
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
    return Path(__file__).resolve().parents[1] / "scripts" / "run_kv_inference.py"


def test_run_kv_inference_dry_run_validates_and_prints_plan(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="dr1"),
        _build_example(num_keys=4, gold_index=2, prefix="dr2"),
        _build_example(num_keys=4, gold_index=3, prefix="dr3"),
    ]
    subset_path = tmp_path / "data" / "subset_dry_run.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(tmp_path, subset_path=subset_path)
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--config",
        str(experiment_config_path),
        "--dry-run",
        "--max-examples",
        "2",
        "--sample-random-seed",
        "7",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["n_examples_total"] == 3
    assert payload["n_examples_planned"] == 2
    assert payload["provider_type"] == "local"
    assert payload["prompt_mode"] == "baseline"

    predictions_dir = output_root / "predictions"
    assert not predictions_dir.exists() or not list(predictions_dir.glob("*.jsonl"))


def test_run_kv_inference_estimate_only_writes_budget_artifact(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=0, prefix="es1"),
        _build_example(num_keys=4, gold_index=1, prefix="es2"),
        _build_example(num_keys=4, gold_index=2, prefix="es3"),
    ]
    subset_path = tmp_path / "data" / "subset_estimate.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(tmp_path, subset_path=subset_path)
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--config",
        str(experiment_config_path),
        "--estimate-only",
        "--max-examples",
        "2",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["mode"] == "estimate_only"
    estimate_path = Path(payload["estimate_path"])
    assert estimate_path.exists()

    estimate_payload = json.loads(estimate_path.read_text(encoding="utf-8"))
    assert estimate_payload["estimated_usage"] is True
    assert estimate_payload["n_examples"] == 2
    assert estimate_payload["prompt_mode"] == "baseline"

    predictions_dir = output_root / "predictions"
    assert not predictions_dir.exists() or not list(predictions_dir.glob("*.jsonl"))


def test_run_kv_inference_continue_on_provider_error_overrides_guard(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="ce1"),
        _build_example(num_keys=4, gold_index=2, prefix="ce2"),
        _build_example(num_keys=4, gold_index=3, prefix="ce3"),
    ]
    subset_path = tmp_path / "data" / "subset_continue_errors.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        stub_mode="provider_error",
        stop_on_error_rate=0.10,
    )
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--config",
        str(experiment_config_path),
        "--continue-on-provider-error",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["mode"] == "run"
    assert payload["stop_reason"] == "completed"
    assert payload["n_examples_processed"] == 3
    assert payload["n_provider_failures"] == 3
    assert payload["effective_stop_on_error_rate"] == 1.0

    metadata_path = Path(payload["run_metadata_path"])
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["stop_reason"] == "completed"
    assert metadata["n_provider_failures"] == 3


def test_run_kv_inference_logs_human_readable_progress_to_stderr(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="lg1"),
        _build_example(num_keys=4, gold_index=2, prefix="lg2"),
    ]
    subset_path = tmp_path / "data" / "subset_logging.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(tmp_path, subset_path=subset_path)
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--config",
        str(experiment_config_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)

    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "Starting inference run" in result.stderr
    assert "Inference run completed" in result.stderr


def test_run_kv_inference_require_successful_coverage_requeues_provider_failures(
    tmp_path: Path,
) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="rc1"),
        _build_example(num_keys=4, gold_index=2, prefix="rc2"),
    ]
    subset_path = tmp_path / "data" / "subset_retry_coverage.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        stub_mode="provider_error_once",
    )
    output_root = tmp_path / "outputs"

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--config",
        str(experiment_config_path),
        "--require-successful-coverage",
        "--max-provider-requeues-per-example",
        "1",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["mode"] == "run"
    assert payload["stop_reason"] == "completed"
    assert payload["n_examples_planned"] == 2
    assert payload["n_examples_processed"] == 2
    assert payload["n_provider_successes"] == 2
    assert payload["n_provider_failures"] == 0
    assert payload["n_provider_failure_attempts"] == 2
    assert payload["require_successful_coverage"] is True

    metadata_path = Path(payload["run_metadata_path"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["n_provider_successes"] == 2
    assert metadata["n_provider_failures"] == 0
    assert metadata["n_provider_failure_attempts"] == 2
    assert metadata["require_successful_coverage"] is True
