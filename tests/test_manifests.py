"""Tests for centralized manifest and record schema models."""

from __future__ import annotations

import pytest

from litm_repro.manifests import (
    BatchSummaryEntry,
    ExperimentManifest,
    PredictionRecord,
    RunMetadata,
    ScoredRecord,
    SubsetManifest,
)


def test_experiment_manifest_validates_minimal_payload() -> None:
    manifest = ExperimentManifest.model_validate(
        {
            "config_version": 1,
            "experiment_name": "kv_140_baseline",
            "run_group": "litm_repro_v1",
            "seed": 42,
            "model_config": "configs/models/gemini_flash_lite_openrouter.yaml",
            "prompt_config": "configs/prompts/baseline.yaml",
            "subset": {
                "name": "main_140_5x100",
                "kind": "single",
                "num_keys": 140,
                "positions": [0, 34, 69, 104, 139],
                "n_per_position": 100,
            },
            "input": {
                "path": "data/subsets/kv/main_140_5x100.jsonl",
                "num_keys": 140,
            },
            "evaluation": {
                "metric_primary": "exact_match",
                "metric_secondary": "normalized_exact_match",
            },
            "logging": {
                "save_prompts": True,
                "save_raw_responses": True,
                "save_usage": True,
                "sample_debug_examples": 20,
            },
            "cost_control": {
                "max_total_cost_usd": 25.0,
                "stop_on_error_rate": 0.25,
            },
        }
    )

    assert manifest.experiment_name == "kv_140_baseline"
    assert manifest.subset.kind == "single"
    assert manifest.input.num_keys == 140
    assert manifest.model_config_path.endswith("gemini_flash_lite_openrouter.yaml")


def test_prediction_record_enforces_required_contract_fields() -> None:
    record = PredictionRecord.model_validate(
        {
            "run_id": "run_x",
            "example_id": "ex_1",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "prompt_template_version": "kv_baseline_v1",
            "prompt_hash": "a" * 64,
            "num_keys": 140,
            "gold_index": 69,
            "gold_value": "v1",
            "raw_response": "v1",
            "parsed_prediction": "v1",
            "parse_method": "raw_strip",
            "parse_success": True,
            "latency_ms": 123.4,
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 12,
                "total_tokens": 1012,
                "estimated": True,
                "cost_usd": 0.1,
            },
            "status": "ok",
            "error": None,
            "timestamp_utc": "2026-03-30T12:00:00Z",
        }
    )
    assert record.gold_index == 69
    assert record.usage is not None

    with pytest.raises(ValueError):
        PredictionRecord.model_validate(
            {
                "run_id": "run_x",
                "example_id": "ex_1",
                "provider": "openrouter",
                "model_name": "test/model",
                "prompt_mode": "baseline",
                "prompt_template_version": "kv_baseline_v1",
                "prompt_hash": "a" * 64,
                "num_keys": 140,
                "gold_index": 999,
                "gold_value": "v1",
                "raw_response": "v1",
                "parsed_prediction": "v1",
                "parse_method": "raw_strip",
                "parse_success": True,
                "latency_ms": 123.4,
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 12,
                    "total_tokens": 1012,
                },
                "status": "ok",
                "error": None,
                "timestamp_utc": "2026-03-30T12:00:00Z",
            }
        )


def test_scored_record_validates_failure_taxonomy_and_match_type() -> None:
    scored = ScoredRecord.model_validate(
        {
            "run_id": "run_x",
            "example_id": "ex_1",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "prompt_template_version": "kv_baseline_v1",
            "prompt_hash": "a" * 64,
            "num_keys": 140,
            "gold_index": 69,
            "gold_value": "v1",
            "raw_response": "v2",
            "parsed_prediction": "v2",
            "parse_method": "raw_strip",
            "parse_success": True,
            "latency_ms": 123.4,
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 12,
                "total_tokens": 1012,
            },
            "status": "ok",
            "error": None,
            "timestamp_utc": "2026-03-30T12:00:00Z",
            "is_exact_match": False,
            "is_normalized_exact_match": False,
            "match_type": "none",
            "failure_category": "wrong_value",
            "parsed_clean": "v2",
            "gold_clean": "v1",
            "notes": [],
        }
    )
    assert scored.failure_category == "wrong_value"

    with pytest.raises(ValueError):
        ScoredRecord.model_validate(
            {
                **scored.model_dump(),
                "failure_category": "unsupported_category",
            }
        )


def test_run_metadata_and_batch_summary_models_validate_payloads() -> None:
    metadata = RunMetadata.model_validate(
        {
            "manifest_version": "1.0",
            "schema_version": "run_metadata_v1",
            "stage": "stage_3_inference_runner",
            "run_id": "run_x",
            "experiment_name": "kv_140_baseline",
            "manifest_path": "/tmp/exp.yaml",
            "manifest_sha256": "a" * 64,
            "model_config_path": "/tmp/model.yaml",
            "model_config_sha256": "b" * 64,
            "prompt_config_path": "/tmp/prompt.yaml",
            "prompt_config_sha256": "c" * 64,
            "subset_path": "/tmp/subset.jsonl",
            "subset_sha256": "d" * 64,
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "prompt_template_version": "kv_baseline_v1",
            "started_at_utc": "2026-03-30T12:00:00Z",
            "completed_at_utc": "2026-03-30T12:01:00Z",
            "duration_sec": 60.0,
            "n_examples_planned": 100,
            "n_examples_processed": 100,
            "n_successful": 90,
            "n_provider_failures": 5,
            "n_parse_failures": 5,
            "error_rate": 0.1,
            "total_estimated_cost_usd": 1.0,
            "stop_reason": "completed",
            "git_commit": "deadbeef",
            "python_version": "3.13.5",
            "platform": "test-platform",
            "host": "localhost",
            "evaluation_script_version": "scripts/score_kv_predictions.py@v1",
            "output_paths": {
                "predictions_path": "/tmp/pred.jsonl",
                "errors_path": "/tmp/errors.jsonl",
                "run_metadata_path": "/tmp/meta.json",
                "prompts_dir": "/tmp/prompts",
            },
        }
    )
    assert metadata.schema_version == "run_metadata_v1"

    entry = BatchSummaryEntry.model_validate(
        {
            "config_path": "/tmp/config.yaml",
            "run_id": "run_x",
            "status": "completed",
            "n_examples": 100,
            "accuracy_em": "0.75",
            "cost_usd": 1.2,
            "duration_sec": 30.1,
            "error": "",
        }
    )
    assert entry.status == "completed"

    subset_manifest = SubsetManifest.model_validate(
        {
            "manifest_version": "1.0",
            "schema_version": "subset_manifest_v1",
            "stage": "stage_2_prepare_eval_splits",
            "created_at_utc": "2026-03-30T12:00:00Z",
            "subset_name": "smoke_140_5x20",
            "subset_kind": "single",
            "output_path": "/tmp/smoke.jsonl",
            "output_sha256": "a" * 64,
            "total_examples": 100,
            "slices": [
                {
                    "slice_name": "slice_140",
                    "num_keys": 140,
                    "positions": [0, 34, 69, 104, 139],
                    "selected_by_position": {"0": 20, "34": 20, "69": 20, "104": 20, "139": 20},
                }
            ],
        }
    )
    assert subset_manifest.total_examples == 100
