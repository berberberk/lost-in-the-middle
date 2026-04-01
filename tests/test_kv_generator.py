from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from litm_repro.data.kv_generator import generate_kv_examples, write_generated_dataset
from litm_repro.data.kv_schema import CanonicalKvExample
from litm_repro.hashing import sha256_file


def test_generate_kv_examples_is_deterministic() -> None:
    first = [example.model_dump() for example in generate_kv_examples(10, 5, 123)]
    second = [example.model_dump() for example in generate_kv_examples(10, 5, 123)]
    third = [example.model_dump() for example in generate_kv_examples(10, 5, 124)]

    assert first == second
    assert first != third


def test_generate_kv_examples_produce_valid_canonical_records() -> None:
    examples = list(generate_kv_examples(25, 7, 7))

    assert len(examples) == 7
    for example in examples:
        assert example.source == "generated"
        assert example.num_keys == 25
        assert len(example.pairs) == 25
        assert example.pairs[example.gold_index].is_gold
        assert example.pairs[example.gold_index].key == example.key
        assert example.pairs[example.gold_index].value == example.value
        assert len({pair.key for pair in example.pairs}) == 25
        assert len({pair.index for pair in example.pairs}) == 25


def test_write_generated_dataset_writes_jsonl_and_manifest_payload(tmp_path: Path) -> None:
    output_path = tmp_path / "generated_dataset.jsonl"
    result = write_generated_dataset(
        num_keys=12,
        num_examples=4,
        seed=99,
        output_path=output_path,
    )

    assert output_path.exists()
    assert result["num_keys"] == 12
    assert result["num_examples"] == 4
    assert result["records_written"] == 4
    assert result["output_path"] == str(output_path.resolve())
    assert result["output_sha256"] == sha256_file(output_path)

    lines = output_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4

    for line in lines:
        payload = json.loads(line)
        CanonicalKvExample.model_validate(payload)


def test_generate_kv_data_script_writes_expected_files(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "generate_kv_data.py"
    output_path = tmp_path / "cli_generated.jsonl"
    manifest_path = tmp_path / "cli_manifest.json"

    command = [
        sys.executable,
        str(script_path),
        "--num-keys",
        "9",
        "--num-examples",
        "3",
        "--seed",
        "5",
        "--output-path",
        str(output_path),
        "--manifest-path",
        str(manifest_path),
    ]
    result = subprocess.run(command, cwd=repo_root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    assert output_path.exists()
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["num_keys"] == 9
    assert manifest["num_examples"] == 3
    assert manifest["seed"] == 5
    assert manifest["records_written"] == 3
    assert manifest["output_path"] == str(output_path.resolve())
    assert manifest["output_sha256"] == sha256_file(output_path)
