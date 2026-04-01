"""CLI tests for `scripts/export_review_sets.py`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from litm_repro.io_utils import write_jsonl


def _script_path() -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / "export_review_sets.py"


def _parse_last_json_line(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        if not candidate.startswith("{"):
            continue
        return json.loads(candidate)
    raise AssertionError(f"No JSON line found in output:\n{output}")


def test_export_review_sets_builds_csv_and_markdown_outputs(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    run_id = "run_review_sets"
    scored_path = output_root / "scored" / f"{run_id}.jsonl"
    write_jsonl(
        scored_path,
        [
            {
                "run_id": run_id,
                "example_id": "c1",
                "num_keys": 140,
                "gold_index": 0,
                "is_exact_match": True,
                "failure_category": "none",
                "parsed_prediction": "v1",
                "gold_value": "v1",
                "raw_response": "v1",
            },
            {
                "run_id": run_id,
                "example_id": "c2",
                "num_keys": 140,
                "gold_index": 139,
                "is_exact_match": True,
                "failure_category": "none",
                "parsed_prediction": "v2",
                "gold_value": "v2",
                "raw_response": "v2",
            },
            {
                "run_id": run_id,
                "example_id": "i1",
                "num_keys": 140,
                "gold_index": 69,
                "is_exact_match": False,
                "failure_category": "wrong_value",
                "parsed_prediction": "x",
                "gold_value": "y",
                "raw_response": "x",
            },
        ],
    )

    env = os.environ.copy()
    env["LITM_OUTPUT_DIR"] = str(output_root)
    command = [
        sys.executable,
        str(_script_path()),
        "--run-id",
        run_id,
        "--sample-size",
        "2",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    payload = _parse_last_json_line(result.stdout)
    assert payload["run_id"] == run_id
    for key in (
        "correct_examples",
        "incorrect_examples",
        "middle_position_failures",
        "edge_position_successes",
    ):
        csv_path = Path(payload["csv_paths"][key])
        assert csv_path.exists()

    markdown_path = Path(payload["markdown_path"])
    assert markdown_path.exists()
    report_text = markdown_path.read_text(encoding="utf-8")
    assert "Manual Review Sets" in report_text
    assert "correct_examples" in report_text
