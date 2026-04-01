"""CLI tests for `scripts/score_kv_predictions.py`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from litm_repro.io_utils import write_jsonl


def _script_path() -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / "score_kv_predictions.py"


def _parse_last_json_line(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        if not candidate.startswith("{"):
            continue
        return json.loads(candidate)
    raise AssertionError(f"No JSON line found in output:\n{output}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_score_kv_predictions_scores_file_by_run_id(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    predictions_path = output_root / "predictions" / "run_123.jsonl"
    write_jsonl(
        predictions_path,
        [
            {
                "run_id": "run_123",
                "example_id": "ex1",
                "status": "ok",
                "parsed_prediction": "v1",
                "parse_success": True,
                "parser_notes": [],
                "gold_value": "v1",
                "raw_response": "v1",
            },
            {
                "run_id": "run_123",
                "example_id": "ex2",
                "status": "ok",
                "parsed_prediction": ' "Value_2" ',
                "parse_success": True,
                "parser_notes": [],
                "gold_value": "value_2",
                "raw_response": '"Value_2"',
            },
            {
                "run_id": "run_123",
                "example_id": "ex3",
                "status": "provider_error",
                "parsed_prediction": None,
                "parse_success": False,
                "parser_notes": [],
                "gold_value": "v3",
                "raw_response": None,
            },
        ],
    )

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--run-id",
        "run_123",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    scored_path = Path(payload["scored_path"])
    assert scored_path == output_root / "scored" / "run_123.jsonl"
    assert scored_path.exists()
    assert payload["n_examples"] == 3
    assert payload["n_exact_matches"] == 1
    assert payload["n_normalized_matches"] == 2
    assert payload["n_parse_success"] == 2
    assert payload["n_error"] == 1
    assert payload["n_provider_successes"] == 2
    assert payload["n_provider_failures"] == 1
    assert payload["provider_success_rate"] == pytest.approx(2 / 3)
    assert payload["accuracy_em"] == pytest.approx(0.5)
    assert payload["accuracy_em_all_examples"] == pytest.approx(1 / 3)

    scored_records = _read_jsonl(scored_path)
    assert [record["match_type"] for record in scored_records] == [
        "exact",
        "normalized_exact",
        "none",
    ]
    assert [record["failure_category"] for record in scored_records] == [
        "none",
        "formatting_noise",
        "provider_error",
    ]
    assert all("parsed_clean" in record for record in scored_records)
    assert all("gold_clean" in record for record in scored_records)
    assert all("notes" in record for record in scored_records)


def test_score_kv_predictions_reparses_when_prediction_is_missing(tmp_path: Path) -> None:
    predictions_path = tmp_path / "inputs" / "legacy_predictions.jsonl"
    write_jsonl(
        predictions_path,
        [
            {
                "run_id": "legacy_run",
                "example_id": "legacy_ex",
                "status": "ok",
                "parsed_prediction": None,
                "parse_success": False,
                "parser_notes": ["empty_response"],
                "gold_value": "v42",
                "raw_response": "v42",
            }
        ],
    )
    scored_path = tmp_path / "outputs" / "scored" / "legacy_scored.jsonl"

    command = [
        sys.executable,
        str(_script_path()),
        "--predictions-path",
        str(predictions_path),
        "--output-path",
        str(scored_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    scored_records = _read_jsonl(scored_path)
    assert len(scored_records) == 1
    record = scored_records[0]
    assert record["parsed_prediction"] == "v42"
    assert record["parse_success"] is True
    assert record["match_type"] == "exact"
    assert record["failure_category"] == "none"
    assert record["reparsed"] is True
    assert "reparsed_response" in record["notes"]
