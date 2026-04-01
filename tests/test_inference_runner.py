"""Integration-oriented tests for inference runner core orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.inference.runner import run_inference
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
    sample_debug_examples: int = 10,
    stop_on_error_rate: float = 1.0,
) -> Path:
    model_config_path = tmp_path / "configs" / "models" / "local_stub.yaml"
    prompt_config_path = tmp_path / "configs" / "prompts" / "baseline.yaml"
    experiment_config_path = tmp_path / "configs" / "experiments" / "runner_test.yaml"

    request_payload: dict[str, Any] = {
        "max_output_tokens": 16,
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
            "instructions": {
                "task": "Return the value for a target key.",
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
            "experiment_name": "runner_test",
            "run_group": "tests",
            "seed": 123,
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
                "sample_debug_examples": sample_debug_examples,
            },
            "cost_control": {
                "max_total_cost_usd": 100.0,
                "stop_on_error_rate": stop_on_error_rate,
            },
        },
    )
    return experiment_config_path


def test_run_inference_writes_predictions_errors_metadata_and_prompt_logs(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="ex1"),
        _build_example(num_keys=4, gold_index=2, prefix="ex2"),
        _build_example(num_keys=4, gold_index=3, prefix="ex3"),
    ]
    subset_path = tmp_path / "data" / "subset.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        sample_debug_examples=1,
    )

    summary = run_inference(
        config_path=experiment_config_path,
        output_root=tmp_path / "outputs",
        project_root=tmp_path,
    )

    assert summary.n_examples_planned == 3
    assert summary.n_examples_processed == 3
    assert summary.n_successful == 3
    assert summary.n_provider_failures == 0
    assert summary.n_parse_failures == 0
    assert summary.stop_reason == "completed"

    predictions_path = summary.run_paths.predictions_path
    errors_path = summary.run_paths.errors_path
    metadata_path = summary.run_paths.run_metadata_path
    prompts_dir = summary.run_paths.prompts_dir

    assert predictions_path.exists()
    assert errors_path.exists()
    assert metadata_path.exists()
    assert prompts_dir.exists()

    prediction_records = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(prediction_records) == 3
    for record in prediction_records:
        assert record["run_id"] == summary.run_id
        assert record["status"] == "ok"
        assert record["parse_success"] is True
        assert record["parsed_prediction"] == record["gold_value"]
        assert record["provider"] == "local"
        assert record["model_name"] == "local/qwen3-3b"
        assert record["prompt_mode"] == "baseline"
        assert record["prompt_template_version"] == "kv_baseline_v1"
        assert isinstance(record["prompt_hash"], str) and len(record["prompt_hash"]) == 64
        assert isinstance(record["usage"], dict)
        assert record["usage"]["estimated"] is True

    error_records = [
        json.loads(line)
        for line in errors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert error_records == []

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["run_id"] == summary.run_id
    assert metadata["stop_reason"] == "completed"
    assert metadata["n_examples_processed"] == 3
    assert metadata["n_provider_failures"] == 0
    assert metadata["n_parse_failures"] == 0
    assert metadata["manifest_path"] == str(experiment_config_path.resolve())
    assert metadata["subset_path"] == str(subset_path.resolve())

    prompt_files = list(prompts_dir.glob("*.txt"))
    assert len(prompt_files) == 1


def test_run_inference_stops_early_on_error_rate_guard(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="e1"),
        _build_example(num_keys=4, gold_index=2, prefix="e2"),
        _build_example(num_keys=4, gold_index=3, prefix="e3"),
    ]
    subset_path = tmp_path / "data" / "subset_errors.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        stub_mode="provider_error",
        sample_debug_examples=3,
        stop_on_error_rate=0.25,
    )

    summary = run_inference(
        config_path=experiment_config_path,
        output_root=tmp_path / "outputs",
        project_root=tmp_path,
    )

    assert summary.stop_reason == "error_rate_exceeded"
    assert summary.n_examples_processed == 1
    assert summary.n_provider_failures == 1
    assert summary.n_successful == 0

    error_records = [
        json.loads(line)
        for line in summary.run_paths.errors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(error_records) == 1
    assert error_records[0]["status"] == "provider_error"


def test_run_inference_honors_max_examples_override(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=0, prefix="m1"),
        _build_example(num_keys=4, gold_index=1, prefix="m2"),
        _build_example(num_keys=4, gold_index=2, prefix="m3"),
        _build_example(num_keys=4, gold_index=3, prefix="m4"),
    ]
    subset_path = tmp_path / "data" / "subset_max_examples.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        sample_debug_examples=4,
    )

    summary = run_inference(
        config_path=experiment_config_path,
        output_root=tmp_path / "outputs",
        project_root=tmp_path,
        max_examples=2,
    )

    assert summary.n_examples_planned == 2
    assert summary.n_examples_processed == 2
    assert summary.stop_reason == "completed"

    prediction_records = [
        json.loads(line)
        for line in summary.run_paths.predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(prediction_records) == 2


def test_run_inference_emits_progress_events(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=0, prefix="p1"),
        _build_example(num_keys=4, gold_index=1, prefix="p2"),
    ]
    subset_path = tmp_path / "data" / "subset_progress.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        sample_debug_examples=2,
    )

    events: list[dict[str, Any]] = []

    summary = run_inference(
        config_path=experiment_config_path,
        output_root=tmp_path / "outputs",
        project_root=tmp_path,
        progress_callback=events.append,
    )

    assert summary.n_examples_processed == 2
    assert [event["event"] for event in events] == ["start", "advance", "advance", "complete"]
    assert events[0]["total"] == 2
    assert events[-1]["processed"] == 2
    assert events[-1]["stop_reason"] == "completed"


def test_run_inference_requeues_provider_failures_until_successful_coverage(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=0, prefix="r1"),
        _build_example(num_keys=4, gold_index=1, prefix="r2"),
    ]
    subset_path = tmp_path / "data" / "subset_retry_once.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        stub_mode="provider_error_once",
        sample_debug_examples=2,
    )

    summary = run_inference(
        config_path=experiment_config_path,
        output_root=tmp_path / "outputs",
        project_root=tmp_path,
        require_successful_coverage=True,
        max_provider_requeues_per_example=1,
    )

    assert summary.stop_reason == "completed"
    assert summary.n_examples_planned == 2
    assert summary.n_examples_processed == 2
    assert summary.n_provider_successes == 2
    assert summary.n_successful == 2
    assert summary.n_provider_failures == 0
    assert summary.n_provider_failure_attempts == 2

    prediction_records = [
        json.loads(line)
        for line in summary.run_paths.predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(prediction_records) == 2
    assert all(record["status"] == "ok" for record in prediction_records)

    error_records = [
        json.loads(line)
        for line in summary.run_paths.errors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(error_records) == 2
    assert all(record["status"] == "provider_error" for record in error_records)

    metadata = json.loads(summary.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert metadata["n_examples_processed"] == 2
    assert metadata["n_provider_successes"] == 2
    assert metadata["n_provider_failures"] == 0
    assert metadata["n_provider_failure_attempts"] == 2
    assert metadata["require_successful_coverage"] is True


def test_run_inference_marks_incomplete_when_successful_coverage_cannot_be_met(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="f1"),
        _build_example(num_keys=4, gold_index=2, prefix="f2"),
    ]
    subset_path = tmp_path / "data" / "subset_retry_exhausted.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(
        tmp_path,
        subset_path=subset_path,
        stub_mode="provider_error",
        sample_debug_examples=2,
        stop_on_error_rate=0.25,
    )

    summary = run_inference(
        config_path=experiment_config_path,
        output_root=tmp_path / "outputs",
        project_root=tmp_path,
        require_successful_coverage=True,
        max_provider_requeues_per_example=1,
    )

    assert summary.stop_reason == "provider_success_target_not_met"
    assert summary.n_examples_planned == 2
    assert summary.n_examples_processed == 0
    assert summary.n_provider_successes == 0
    assert summary.n_successful == 0
    assert summary.n_provider_failures == 2
    assert summary.n_provider_failure_attempts == 4

    assert summary.run_paths.predictions_path.read_text(encoding="utf-8") == ""

    error_records = [
        json.loads(line)
        for line in summary.run_paths.errors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(error_records) == 4
    assert all(record["status"] == "provider_error" for record in error_records)
