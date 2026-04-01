from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from litm_repro.data.kv_schema import CanonicalKvExample, build_canonical_example
from litm_repro.io_utils import write_jsonl


def _make_canonical_example(num_keys: int, gold_index: int, suffix: str) -> dict:
    ordered_pairs = [(f"{suffix}_key_{idx}", f"{suffix}_value_{idx}") for idx in range(num_keys)]
    key, value = ordered_pairs[gold_index]
    canonical = build_canonical_example(
        {
            "ordered_kv_records": ordered_pairs,
            "key": key,
            "value": value,
        },
        source="generated",
        metadata={"generator": "test"},
    )
    return canonical.model_dump()


def _build_dataset_file(tmp_path: Path, num_keys: int, positions: list[int], per_position: int) -> Path:
    records: list[dict] = []
    running_index = 0
    for position in positions:
        for _ in range(per_position):
            records.append(_make_canonical_example(num_keys, position, suffix=f"sample_{running_index}"))
            running_index += 1
    path = tmp_path / "input_canonical.jsonl"
    write_jsonl(path, records)
    return path


def test_prepare_eval_splits_script_creates_subset_and_manifest(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "prepare_eval_splits.py"

    input_path = _build_dataset_file(
        tmp_path=tmp_path,
        num_keys=10,
        positions=[0, 4, 9],
        per_position=4,
    )
    output_dir = tmp_path / "subsets"
    manifest_path = tmp_path / "subset_manifest.json"

    command = [
        sys.executable,
        str(script_path),
        "--subset-name",
        "custom_10_3x2",
        "--input-path",
        str(input_path),
        "--num-keys",
        "10",
        "--positions",
        "0,4,9",
        "--n-per-position",
        "2",
        "--seed",
        "19",
        "--output-dir",
        str(output_dir),
        "--manifest-path",
        str(manifest_path),
    ]
    result = subprocess.run(command, cwd=repo_root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    subset_path = output_dir / "custom_10_3x2.jsonl"
    assert subset_path.exists()
    assert manifest_path.exists()

    subset_lines = subset_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(subset_lines) == 6
    for line in subset_lines:
        payload = json.loads(line)
        assert payload["subset_name"] == "custom_10_3x2"
        assert payload["slice_name"] == "num_keys_10"
        CanonicalKvExample.model_validate(payload)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["subset_name"] == "custom_10_3x2"
    assert manifest["records_written"] == 6
    assert manifest["seed"] == 19
    assert manifest["slices"][0]["num_keys"] == 10
    assert manifest["slices"][0]["positions"] == [0, 4, 9]
    assert manifest["slices"][0]["selected_by_position"] == {"0": 2, "4": 2, "9": 2}


def test_prepare_eval_splits_dry_run_does_not_create_output(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "prepare_eval_splits.py"

    input_path = _build_dataset_file(
        tmp_path=tmp_path,
        num_keys=8,
        positions=[0, 3, 7],
        per_position=2,
    )
    output_dir = tmp_path / "subsets"

    command = [
        sys.executable,
        str(script_path),
        "--subset-name",
        "dry_run_subset",
        "--input-path",
        str(input_path),
        "--num-keys",
        "8",
        "--positions",
        "0,3,7",
        "--n-per-position",
        "1",
        "--dry-run",
        "--output-dir",
        str(output_dir),
    ]
    result = subprocess.run(command, cwd=repo_root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    subset_path = output_dir / "dry_run_subset.jsonl"
    assert not subset_path.exists()
