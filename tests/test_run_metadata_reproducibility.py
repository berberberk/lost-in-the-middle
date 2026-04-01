"""Tests for reproducibility fields in run metadata."""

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


def _write_test_manifests(tmp_path: Path, *, subset_path: Path) -> Path:
    model_config_path = tmp_path / "configs" / "models" / "local_stub.yaml"
    prompt_config_path = tmp_path / "configs" / "prompts" / "baseline.yaml"
    experiment_config_path = tmp_path / "configs" / "experiments" / "runner_meta_test.yaml"

    _write_yaml(
        model_config_path,
        {
            "config_version": 1,
            "model_name": "local_stub",
            "provider": {"type": "local", "model": "local/qwen3-3b"},
            "request": {
                "max_output_tokens": 16,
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
            "experiment_name": "runner_meta_test",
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
                "save_prompts": False,
                "save_raw_responses": True,
                "save_usage": True,
                "sample_debug_examples": 1,
            },
            "cost_control": {
                "max_total_cost_usd": 100.0,
                "stop_on_error_rate": 1.0,
            },
        },
    )
    return experiment_config_path


def test_run_metadata_includes_reproducibility_environment_fields(tmp_path: Path) -> None:
    examples = [
        _build_example(num_keys=4, gold_index=1, prefix="a"),
        _build_example(num_keys=4, gold_index=2, prefix="b"),
    ]
    subset_path = tmp_path / "data" / "subset_meta.jsonl"
    write_jsonl(subset_path, (example.model_dump() for example in examples))
    experiment_config_path = _write_test_manifests(tmp_path, subset_path=subset_path)

    summary = run_inference(
        config_path=experiment_config_path,
        output_root=tmp_path / "outputs",
        project_root=tmp_path,
    )
    metadata = json.loads(summary.run_paths.run_metadata_path.read_text(encoding="utf-8"))

    assert metadata["schema_version"] == "run_metadata_v1"
    assert isinstance(metadata["git_commit"], str)
    assert isinstance(metadata["python_version"], str)
    assert isinstance(metadata["platform"], str)
    assert isinstance(metadata["host"], str)
    assert metadata["evaluation_script_version"] == "scripts/score_kv_predictions.py@v1"
