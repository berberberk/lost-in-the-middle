"""Tests for markdown report builder utilities."""

from __future__ import annotations

import csv
from pathlib import Path

from litm_repro.analysis.report_builder import build_batch_report_markdown, build_run_report_markdown
from litm_repro.io_utils import write_json, write_jsonl


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_run_fixture(output_root: Path, run_id: str) -> None:
    metadata_path = output_root / "logs" / "run_metadata" / f"{run_id}.json"
    write_json(
        metadata_path,
        {
            "run_id": run_id,
            "experiment_name": "kv_140_baseline",
            "provider": "openrouter",
            "model_name": "test/model",
            "prompt_mode": "baseline",
            "subset_path": str(output_root / "subsets" / "kv" / "main_140.jsonl"),
            "subset_sha256": "subset_hash",
            "manifest_path": str(output_root / "configs" / "experiments" / "kv_140.yaml"),
            "manifest_sha256": "manifest_hash",
            "prompt_config_path": str(output_root / "configs" / "prompts" / "baseline.yaml"),
            "prompt_config_sha256": "prompt_hash",
            "model_config_path": str(output_root / "configs" / "models" / "model.yaml"),
            "model_config_sha256": "model_hash",
            "n_examples_planned": 300,
            "n_examples_processed": 300,
            "n_successful": 280,
            "n_provider_failures": 10,
            "n_parse_failures": 10,
            "error_rate": 0.0666667,
            "total_estimated_cost_usd": 1.23,
            "duration_sec": 42.5,
            "started_at_utc": "2026-03-30T10:00:00Z",
            "completed_at_utc": "2026-03-30T10:00:42Z",
            "output_paths": {
                "predictions_path": str(output_root / "predictions" / f"{run_id}.jsonl"),
                "errors_path": str(output_root / "logs" / "errors" / f"{run_id}.jsonl"),
                "run_metadata_path": str(metadata_path),
            },
        },
    )

    _write_csv(
        output_root / "metrics" / f"{run_id}_prompt_comparison.csv",
        [
            {
                "run_id": run_id,
                "prompt_mode": "baseline",
                "num_keys": 140,
                "n_examples": 300,
                "n_provider_successes": 290,
                "n_provider_failures": 10,
                "provider_success_rate": 0.9666667,
                "accuracy_em": 0.75,
                "accuracy_em_all_examples": 0.725,
                "accuracy_normalized_em": 0.79,
                "mean_latency_ms": 123.4,
                "sum_total_tokens": 123456,
                "sum_estimated_cost_usd": 1.23,
                "error_rate": 0.0666667,
                "edge_mean_accuracy": 0.90,
                "middle_mean_accuracy": 0.60,
                "edge_minus_middle_gap": 0.30,
                "best_minus_worst_gap": 0.33,
            }
        ],
    )
    _write_csv(
        output_root / "metrics" / f"{run_id}_position_curve.csv",
        [
            {"run_id": run_id, "gold_index": 0, "accuracy_em": 0.90, "n_examples": 100},
            {"run_id": run_id, "gold_index": 69, "accuracy_em": 0.60, "n_examples": 100},
            {"run_id": run_id, "gold_index": 139, "accuracy_em": 0.88, "n_examples": 100},
        ],
    )
    _write_csv(
        output_root / "metrics" / f"{run_id}_breakpoint_curve.csv",
        [
            {
                "run_id": run_id,
                "num_keys": 140,
                "edge_mean_accuracy": 0.89,
                "middle_mean_accuracy": 0.60,
                "edge_minus_middle_gap": 0.29,
                "best_minus_worst_gap": 0.30,
            }
        ],
    )
    write_jsonl(
        output_root / "scored" / f"{run_id}.jsonl",
        [
            {"run_id": run_id, "failure_category": "none"},
            {"run_id": run_id, "failure_category": "provider_error"},
            {"run_id": run_id, "failure_category": "parser_error"},
            {"run_id": run_id, "failure_category": "wrong_value"},
        ],
    )

    plots_dir = output_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    (plots_dir / f"{run_id}_position_curve.png").write_bytes(b"png")
    (plots_dir / f"{run_id}_position_curve.pdf").write_bytes(b"pdf")
    (plots_dir / f"{run_id}_position_curve.meta.json").write_text("{}", encoding="utf-8")


def test_build_run_report_markdown_contains_required_sections(tmp_path: Path) -> None:
    run_id = "run_report_mod"
    output_root = tmp_path / "outputs"
    _write_run_fixture(output_root, run_id)

    markdown = build_run_report_markdown(run_id=run_id, output_root=output_root)
    assert "# Run Report:" in markdown
    assert "## Run Metadata" in markdown
    assert "## Dataset Summary" in markdown
    assert "## Key Metrics" in markdown
    assert "## Latency and Cost Summary" in markdown
    assert "## Failure Slices" in markdown
    assert "## Artifact Inventory" in markdown
    assert "## Reproducibility" in markdown
    assert run_id in markdown
    assert "edge_minus_middle_gap" in markdown
    assert "provider_error" in markdown
    assert "provider_success_rate" in markdown


def test_build_batch_report_markdown_contains_summary_and_rows(tmp_path: Path) -> None:
    batch_json_path = tmp_path / "outputs" / "reports" / "batch_20260330T120000Z.json"
    write_json(
        batch_json_path,
        {
            "generated_at_utc": "2026-03-30T12:00:00Z",
            "total_runs": 2,
            "failed_runs": 1,
            "succeeded_runs": 1,
            "stopped_early": False,
            "rows": [
                {
                    "config_path": "/tmp/c1.yaml",
                    "run_id": "run_a",
                    "status": "completed",
                    "n_examples": 100,
                    "accuracy_em": "0.75",
                    "cost_usd": 0.12,
                    "duration_sec": 12.3,
                    "error": "",
                },
                {
                    "config_path": "/tmp/c2.yaml",
                    "run_id": "",
                    "status": "failed",
                    "n_examples": 0,
                    "accuracy_em": "",
                    "cost_usd": 0.0,
                    "duration_sec": 1.4,
                    "error": "missing config",
                },
            ],
        },
    )

    markdown = build_batch_report_markdown(batch_json_path=batch_json_path)
    assert "# Batch Run Report" in markdown
    assert "Total runs: 2" in markdown
    assert "Failed runs: 1" in markdown
    assert "run_a" in markdown
    assert "missing config" in markdown
