#!/usr/bin/env python3
"""Prepare reproducible evaluation subsets from canonical KV datasets."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from litm_repro.config import get_settings
from litm_repro.data.kv_schema import CanonicalKvExample
from litm_repro.data.kv_subsets import (
    breakpoint_positions_for_num_keys,
    build_multi_position_subset,
    count_examples_by_position,
    default_positions_for_num_keys,
)
from litm_repro.hashing import sha256_file
from litm_repro.io_utils import iter_jsonl, write_json, write_jsonl
from litm_repro.logging_utils import configure_logging, get_logger, utc_now_iso
from litm_repro.manifests import SubsetManifest
from litm_repro.paths import build_data_paths, ensure_data_dirs

SINGLE_PRESETS: dict[str, dict[str, Any]] = {
    "smoke_140_5x20": {"num_keys": 140, "positions": [0, 34, 69, 104, 139], "n_per_position": 20},
    "main_140_5x100": {"num_keys": 140, "positions": [0, 34, 69, 104, 139], "n_per_position": 100},
    "main_300_5x100": {"num_keys": 300, "positions": [0, 74, 149, 224, 299], "n_per_position": 100},
    "main_140_5x500": {"num_keys": 140, "positions": [0, 34, 69, 104, 139], "n_per_position": 500},
    "main_300_5x500": {"num_keys": 300, "positions": [0, 74, 149, 224, 299], "n_per_position": 500},
    "query_aware_hardest_length": {"num_keys": 1200, "positions": None, "n_per_position": 100},
}
BREAKPOINT_PRESET_NAME = "breakpoint_edge_middle_140_300_600_1200"
BREAKPOINT_LENGTHS_DEFAULT = [140, 300, 600, 1200]
BREAKPOINT_N_PER_POSITION_DEFAULT = 100


@dataclass(frozen=True)
class SliceSpec:
    """One subset slice definition."""

    slice_name: str
    num_keys: int
    positions: list[int]
    n_per_position: int
    input_path: Path


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _parse_positions(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    positions = [int(token.strip()) for token in raw.split(",") if token.strip()]
    if not positions:
        raise ValueError("--positions is provided but empty.")
    return positions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare positional evaluation subsets.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument("--input-path", type=Path, default=None, help="Canonical input dataset path.")
    parser.add_argument("--subset-name", type=str, default=None, help="Subset name to build.")
    parser.add_argument("--num-keys", type=int, default=None, help="Number of keys for single-slice subset.")
    parser.add_argument("--positions", type=str, default=None, help="Comma-separated position list.")
    parser.add_argument("--n-per-position", type=int, default=None, help="Samples per position.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for subset JSONL.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Subset manifest path.")
    parser.add_argument(
        "--disable-reposition",
        action="store_true",
        help="Disable reposition fallback when source data lacks enough examples at target positions.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan only without writing files.")
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    return parser.parse_args()


def _load_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a YAML object, got {type(payload).__name__}.")
    return payload


def _resolve_default_input_path(num_keys: int, data_paths: dict[str, Path]) -> Path:
    official_path = (
        data_paths["generated_kv"] / "official_canonical" / f"kv-retrieval-{num_keys}_keys.canonical.jsonl"
    )
    if official_path.exists():
        return official_path.resolve()

    generated_candidates = sorted(
        data_paths["generated_kv"].glob(f"generated_{num_keys}_keys_*_seed*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if generated_candidates:
        return generated_candidates[0].resolve()

    raise FileNotFoundError(
        f"No canonical source found for num_keys={num_keys}. "
        f"Expected {official_path} or generated_* files in {data_paths['generated_kv']}."
    )


def _load_canonical_examples(path: Path) -> list[CanonicalKvExample]:
    examples: list[CanonicalKvExample] = []
    for payload in iter_jsonl(path, strict=True):
        examples.append(CanonicalKvExample.model_validate(payload))
    if not examples:
        raise ValueError(f"Input dataset is empty: {path}")
    return examples


def _choose_subset_name(args: argparse.Namespace, config_payload: dict[str, Any]) -> str:
    if args.subset_name:
        return args.subset_name
    subset_payload = config_payload.get("subset", {})
    if isinstance(subset_payload, dict) and subset_payload.get("name"):
        return str(subset_payload["name"])
    if config_payload.get("experiment_name"):
        return str(config_payload["experiment_name"])
    raise ValueError("--subset-name is required when config does not define subset.name.")


def _build_single_slice_spec(
    *,
    subset_name: str,
    args: argparse.Namespace,
    config_payload: dict[str, Any],
    data_paths: dict[str, Path],
) -> SliceSpec:
    preset = SINGLE_PRESETS.get(subset_name, {})
    subset_payload = config_payload.get("subset", {}) if isinstance(config_payload.get("subset", {}), dict) else {}
    input_payload = config_payload.get("input", {}) if isinstance(config_payload.get("input", {}), dict) else {}

    num_keys = args.num_keys or subset_payload.get("num_keys") or input_payload.get("num_keys") or preset.get("num_keys")
    if num_keys is None:
        raise ValueError("--num-keys is required for non-preset subset.")
    num_keys = int(num_keys)

    positions = _parse_positions(args.positions)
    if positions is None:
        positions = subset_payload.get("positions") or preset.get("positions")
    if positions is None:
        positions = default_positions_for_num_keys(num_keys)
    positions = [int(value) for value in positions]

    n_per_position = args.n_per_position or subset_payload.get("n_per_position") or preset.get("n_per_position")
    if n_per_position is None:
        raise ValueError("--n-per-position is required for non-preset subset.")
    n_per_position = int(n_per_position)

    input_path = args.input_path or (Path(str(input_payload.get("path"))) if input_payload.get("path") else None)
    resolved_input_path = input_path.resolve() if input_path else _resolve_default_input_path(num_keys, data_paths)

    return SliceSpec(
        slice_name=f"num_keys_{num_keys}",
        num_keys=num_keys,
        positions=positions,
        n_per_position=n_per_position,
        input_path=resolved_input_path,
    )


def _build_slice_specs(
    *,
    subset_name: str,
    args: argparse.Namespace,
    config_payload: dict[str, Any],
    data_paths: dict[str, Path],
) -> list[SliceSpec]:
    subset_payload = config_payload.get("subset", {}) if isinstance(config_payload.get("subset", {}), dict) else {}
    subset_kind = str(subset_payload.get("kind", "single"))

    if subset_name == BREAKPOINT_PRESET_NAME or subset_kind == "breakpoint":
        n_per_position = int(
            args.n_per_position
            or subset_payload.get("n_per_position")
            or BREAKPOINT_N_PER_POSITION_DEFAULT
        )
        lengths = subset_payload.get("lengths") or BREAKPOINT_LENGTHS_DEFAULT
        specs: list[SliceSpec] = []
        for num_keys in [int(value) for value in lengths]:
            input_path = _resolve_default_input_path(num_keys, data_paths)
            specs.append(
                SliceSpec(
                    slice_name=f"num_keys_{num_keys}",
                    num_keys=num_keys,
                    positions=breakpoint_positions_for_num_keys(num_keys),
                    n_per_position=n_per_position,
                    input_path=input_path,
                )
            )
        return specs

    return [
        _build_single_slice_spec(
            subset_name=subset_name,
            args=args,
            config_payload=config_payload,
            data_paths=data_paths,
        )
    ]


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("prepare_eval_splits")

    settings = get_settings()
    ensure_data_dirs(settings.data_root)
    data_paths = build_data_paths(settings.data_root)
    output_dir = (args.output_dir or (data_paths["subsets"] / "kv")).resolve()
    manifests_dir = data_paths["manifests"].resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    try:
        config_payload = _load_config(args.config)
        subset_name = _choose_subset_name(args, config_payload)
        subset_payload = (
            config_payload.get("subset", {})
            if isinstance(config_payload.get("subset", {}), dict)
            else {}
        )
        subset_kind = str(subset_payload.get("kind", "single"))
        specs = _build_slice_specs(
            subset_name=subset_name,
            args=args,
            config_payload=config_payload,
            data_paths=data_paths,
        )
        if args.seed < 0:
            raise ValueError("--seed must be >= 0.")
    except Exception as exc:
        logger.error("Failed to build subset plan: %s", exc)
        return 1

    plan_payload = {
        "subset_name": subset_name,
        "subset_kind": subset_kind,
        "seed": args.seed,
        "allow_reposition": not args.disable_reposition,
        "dry_run": args.dry_run,
        "slices": [
            {
                "slice_name": spec.slice_name,
                "num_keys": spec.num_keys,
                "positions": spec.positions,
                "n_per_position": spec.n_per_position,
                "input_path": str(spec.input_path),
            }
            for spec in specs
        ],
    }
    if args.dry_run:
        print(json.dumps(plan_payload, indent=2, sort_keys=True))
        return 0

    all_records: list[dict[str, Any]] = []
    slice_summaries: list[dict[str, Any]] = []
    root_seed_rng = random.Random(args.seed)

    try:
        for spec in specs:
            examples = _load_canonical_examples(spec.input_path)
            available_by_position = count_examples_by_position(examples)
            slice_seed = root_seed_rng.randrange(0, 2**32)
            records = build_multi_position_subset(
                examples=examples,
                positions=spec.positions,
                n_per_position=spec.n_per_position,
                seed=slice_seed,
                subset_name=subset_name,
                slice_name=spec.slice_name,
                source_file=str(spec.input_path),
                allow_reposition=not args.disable_reposition,
            )
            selected_by_position = count_examples_by_position(records)
            all_records.extend(records)
            slice_summaries.append(
                {
                    "slice_name": spec.slice_name,
                    "num_keys": spec.num_keys,
                    "positions": spec.positions,
                    "n_per_position": spec.n_per_position,
                    "input_path": str(spec.input_path),
                    "input_sha256": sha256_file(spec.input_path),
                    "available_by_position": available_by_position,
                    "selected_by_position": selected_by_position,
                }
            )
    except Exception as exc:
        logger.error("Failed while building subsets: %s", exc)
        return 1

    output_path = (output_dir / f"{subset_name}.jsonl").resolve()
    records_written = write_jsonl(output_path, all_records)
    output_sha256 = sha256_file(output_path)

    manifest = {
        "manifest_version": "1.0",
        "schema_version": "subset_manifest_v1",
        "stage": "stage_2_prepare_eval_splits",
        "created_at_utc": utc_now_iso(),
        "subset_name": subset_name,
        "subset_kind": subset_kind,
        "seed": args.seed,
        "allow_reposition": not args.disable_reposition,
        "output_path": str(output_path),
        "output_sha256": output_sha256,
        "total_examples": records_written,
        "records_written": records_written,
        "slices": slice_summaries,
    }
    # Validate schema contract while preserving backward-compatible extra fields.
    SubsetManifest.model_validate(manifest)
    manifest_path = (
        args.manifest_path.resolve()
        if args.manifest_path
        else (manifests_dir / f"subset_{subset_name}_{_timestamp_slug()}.json").resolve()
    )
    latest_manifest_path = (manifests_dir / f"subset_{subset_name}_latest.json").resolve()
    write_json(manifest_path, manifest)
    write_json(latest_manifest_path, manifest)

    logger.info("Subset created: %s", output_path)
    logger.info("Records written: %s", records_written)
    logger.info("Manifest path: %s", manifest_path)
    logger.info("Latest manifest path: %s", latest_manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
