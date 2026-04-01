#!/usr/bin/env python3
"""Run KV inference pipeline from experiment manifest."""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from litm_repro.config import get_settings
from litm_repro.data.kv_schema import CanonicalKvExample
from litm_repro.hashing import sha256_file
from litm_repro.inference.runner import run_inference
from litm_repro.io_utils import iter_jsonl, write_json
from litm_repro.logging_utils import (
    build_progress,
    configure_logging,
    get_logger,
    log_event,
    utc_now_iso,
)
from litm_repro.paths import PROJECT_ROOT, ensure_output_dirs
from litm_repro.prompts import PromptMode
from litm_repro.token_estimation import estimate_run_budget


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inference entrypoint.

    Returns:
        argparse.Namespace: Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Run KV inference from experiment config.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment manifest path.")
    parser.add_argument("--max-examples", type=int, default=None, help="Optional max number of examples.")
    parser.add_argument(
        "--max-total-cost-usd",
        type=float,
        default=None,
        help="Optional run cost cap override.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print planned run only.")
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Compute and persist budget estimate without provider calls.",
    )
    parser.add_argument(
        "--stop-on-error-rate",
        type=float,
        default=None,
        help="Optional error-rate stop threshold override.",
    )
    parser.add_argument(
        "--sample-random-seed",
        type=int,
        default=None,
        help="Optional random seed for subset sampling when max-examples is set.",
    )
    parser.add_argument(
        "--continue-on-provider-error",
        action="store_true",
        help="Disable provider-error early stopping by forcing stop-on-error-rate to 1.0.",
    )
    parser.add_argument(
        "--require-successful-coverage",
        action="store_true",
        help=(
            "Requeue provider-error examples until each planned example has a provider-successful "
            "response or the per-example requeue limit is exhausted."
        ),
    )
    parser.add_argument(
        "--max-provider-requeues-per-example",
        type=int,
        default=3,
        help="Maximum number of provider-error requeues per example when successful coverage is required.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Optional output root override (defaults to LITM_OUTPUT_DIR or project outputs).",
    )
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    return parser.parse_args()


def _timestamp_slug() -> str:
    """Build UTC timestamp slug.

    Returns:
        str: UTC timestamp in ``YYYYMMDDTHHMMSSZ`` format.
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _read_yaml_object(path: Path) -> dict[str, Any]:
    """Read YAML file and validate top-level mapping.

    Args:
        path: YAML path to read.

    Returns:
        dict[str, Any]: Parsed YAML mapping.

    Raises:
        ValueError: If payload is not a mapping.
    """
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML object in {path}, got {type(payload).__name__}.")
    return payload


def _resolve_path(path_value: str | Path, *, project_root: Path) -> Path:
    """Resolve manifest path value relative to project root.

    Args:
        path_value: Raw path from manifest.
        project_root: Project root directory.

    Returns:
        Path: Absolute resolved path.
    """
    raw_path = Path(path_value)
    if raw_path.is_absolute():
        return raw_path.resolve()
    return (project_root / raw_path).resolve()


def _load_subset_examples(path: Path) -> list[CanonicalKvExample]:
    """Load canonical subset examples from JSONL.

    Args:
        path: Subset JSONL path.

    Returns:
        list[CanonicalKvExample]: Loaded canonical examples.
    """
    return [CanonicalKvExample.model_validate(payload) for payload in iter_jsonl(path, strict=True)]


def _select_examples(
    *,
    examples: list[CanonicalKvExample],
    max_examples: int | None,
    sample_random_seed: int | None,
) -> list[CanonicalKvExample]:
    """Select examples based on max-examples and random sampling options.

    Args:
        examples: Loaded examples.
        max_examples: Optional maximum number of examples to keep.
        sample_random_seed: Optional random sampling seed.

    Returns:
        list[CanonicalKvExample]: Selected subset.

    Raises:
        ValueError: If max-examples is negative.
    """
    if max_examples is None:
        return examples
    if max_examples < 0:
        raise ValueError(f"--max-examples must be >= 0, got {max_examples}.")
    if max_examples >= len(examples):
        return examples
    if sample_random_seed is None:
        return examples[:max_examples]
    rng = random.Random(sample_random_seed)
    return rng.sample(examples, max_examples)


def _resolve_effective_stop_on_error_rate(args: argparse.Namespace) -> float | None:
    """Resolve effective stop-on-error-rate from CLI switches.

    Args:
        args: Parsed CLI args.

    Returns:
        float | None: Effective stop rate override.

    Raises:
        ValueError: If explicit threshold is out of ``[0, 1]`` range.
    """
    if args.continue_on_provider_error:
        return 1.0
    if args.stop_on_error_rate is None:
        return None
    if not 0.0 <= args.stop_on_error_rate <= 1.0:
        raise ValueError(
            f"--stop-on-error-rate must be within [0, 1], got {args.stop_on_error_rate}."
        )
    return float(args.stop_on_error_rate)


def _find_float(payload: dict[str, Any], keys: tuple[str, ...], default: float) -> float:
    """Find first parseable float value by alias keys.

    Args:
        payload: Source dictionary.
        keys: Candidate keys.
        default: Fallback value.

    Returns:
        float: Parsed value or default.
    """
    for key in keys:
        if key not in payload:
            continue
        raw = payload[key]
        if isinstance(raw, bool):
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return default


def _find_int(payload: dict[str, Any], keys: tuple[str, ...], default: int) -> int:
    """Find first parseable int value by alias keys.

    Args:
        payload: Source dictionary.
        keys: Candidate keys.
        default: Fallback value.

    Returns:
        int: Parsed value or default.
    """
    for key in keys:
        if key not in payload:
            continue
        raw = payload[key]
        if isinstance(raw, bool):
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            continue
    return default


def _build_provider_pricing_payload(
    *,
    model_config: dict[str, Any],
    prompt_config: dict[str, Any],
) -> dict[str, Any]:
    """Build provider pricing payload for budget estimation.

    Args:
        model_config: Parsed model config.
        prompt_config: Parsed prompt config.

    Returns:
        dict[str, Any]: Pricing payload for ``estimate_run_budget``.
    """
    pricing_config_raw = model_config.get("pricing", {})
    pricing_config = pricing_config_raw if isinstance(pricing_config_raw, dict) else {}
    request_config_raw = model_config.get("request", {})
    request_config = request_config_raw if isinstance(request_config_raw, dict) else {}

    input_cost = _find_float(
        pricing_config,
        ("input_cost_per_1k_tokens", "input_usd_per_1k_tokens", "input_price_per_1k_tokens"),
        default=0.0,
    )
    output_cost = _find_float(
        pricing_config,
        ("output_cost_per_1k_tokens", "output_usd_per_1k_tokens", "output_price_per_1k_tokens"),
        default=0.0,
    )
    max_output_tokens = _find_int(
        pricing_config,
        ("max_output_tokens_per_example", "output_tokens_per_example", "max_output_tokens"),
        default=int(request_config.get("max_output_tokens", 32)),
    )

    return {
        "input_cost_per_1k_tokens": input_cost,
        "output_cost_per_1k_tokens": output_cost,
        "max_output_tokens_per_example": max_output_tokens,
        "template_version": str(prompt_config.get("template_version", "")),
    }


def _build_plan_payload(
    *,
    config_path: Path,
    experiment_config: dict[str, Any],
    model_config: dict[str, Any],
    prompt_config: dict[str, Any],
    subset_path: Path,
    n_examples_total: int,
    n_examples_planned: int,
    args: argparse.Namespace,
    effective_stop_on_error_rate: float | None,
) -> dict[str, Any]:
    """Build dry-run plan payload.

    Args:
        config_path: Experiment config path.
        experiment_config: Parsed experiment config.
        model_config: Parsed model config.
        prompt_config: Parsed prompt config.
        subset_path: Resolved subset path.
        n_examples_total: Total available examples.
        n_examples_planned: Planned examples after selection.
        args: Parsed CLI args.
        effective_stop_on_error_rate: Effective stop rate override.

    Returns:
        dict[str, Any]: Dry-run payload.
    """
    provider_config = model_config.get("provider", {})
    request_config = model_config.get("request", {})
    return {
        "mode": "dry_run",
        "timestamp_utc": utc_now_iso(),
        "config_path": str(config_path.resolve()),
        "experiment_name": str(experiment_config.get("experiment_name")),
        "subset_path": str(subset_path.resolve()),
        "subset_sha256": sha256_file(subset_path),
        "provider_type": str(provider_config.get("type", "")),
        "provider_model": str(provider_config.get("model", "")),
        "prompt_mode": str(prompt_config.get("mode", "")),
        "prompt_template_version": str(prompt_config.get("template_version", "")),
        "n_examples_total": n_examples_total,
        "n_examples_planned": n_examples_planned,
        "max_examples": args.max_examples,
        "sample_random_seed": args.sample_random_seed,
        "max_output_tokens": request_config.get("max_output_tokens"),
        "max_total_cost_usd_override": args.max_total_cost_usd,
        "effective_stop_on_error_rate": effective_stop_on_error_rate,
        "require_successful_coverage": args.require_successful_coverage,
        "max_provider_requeues_per_example": args.max_provider_requeues_per_example,
    }


def _slugify_experiment_name(value: str) -> str:
    """Slugify experiment name for artifact naming.

    Args:
        value: Raw experiment name.

    Returns:
        str: Slugified experiment token.
    """
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()
    return slug or "experiment"


def _format_progress_status(event: dict[str, Any]) -> str:
    processed = int(event.get("processed", 0))
    total = int(event.get("total", 0))
    provider_successes = int(event.get("n_provider_successes", processed))
    successes = int(event.get("n_successful", 0))
    provider_failures = int(event.get("n_provider_failures", 0))
    provider_failure_attempts = int(event.get("n_provider_failure_attempts", provider_failures))
    parse_failures = int(event.get("n_parse_failures", 0))
    error_rate = float(event.get("error_rate", 0.0))
    total_cost_usd = float(event.get("total_cost_usd", 0.0))
    processed_label = "covered" if bool(event.get("require_successful_coverage", False)) else "processed"
    base = (
        f"{processed_label}={processed}/{total} "
        f"provider_ok={provider_successes} "
        f"ok={successes} "
        f"provider={provider_failures} "
        f"provider_attempts={provider_failure_attempts} "
        f"parse={parse_failures} "
        f"error={error_rate:.1%} "
        f"cost=${total_cost_usd:.4f}"
    )
    stop_reason = event.get("stop_reason")
    if isinstance(stop_reason, str) and stop_reason:
        return f"{base} stop={stop_reason}"
    return base


def main() -> int:
    """Execute CLI flow for inference run modes.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("run_kv_inference")

    if args.dry_run and args.estimate_only:
        logger.error("--dry-run and --estimate-only are mutually exclusive.")
        return 1
    if args.max_total_cost_usd is not None and args.max_total_cost_usd < 0:
        logger.error("--max-total-cost-usd must be >= 0.")
        return 1
    if args.max_provider_requeues_per_example < 0:
        logger.error("--max-provider-requeues-per-example must be >= 0.")
        return 1
    if args.sample_random_seed is not None and args.sample_random_seed < 0:
        logger.error("--sample-random-seed must be >= 0.")
        return 1

    settings = get_settings()
    output_root = (args.output_root or settings.output_root).resolve()
    project_root = PROJECT_ROOT
    config_path = args.config.resolve()

    try:
        effective_stop_on_error_rate = _resolve_effective_stop_on_error_rate(args)

        experiment_config = _read_yaml_object(config_path)
        model_config_path = _resolve_path(experiment_config["model_config"], project_root=project_root)
        prompt_config_path = _resolve_path(experiment_config["prompt_config"], project_root=project_root)
        subset_path = _resolve_path(experiment_config["input"]["path"], project_root=project_root)
        model_config = _read_yaml_object(model_config_path)
        prompt_config = _read_yaml_object(prompt_config_path)

        prompt_mode = PromptMode.from_value(str(prompt_config["mode"]))
        _ = prompt_mode  # mode validation only
        examples = _load_subset_examples(subset_path)
        selected_examples = _select_examples(
            examples=examples,
            max_examples=args.max_examples,
            sample_random_seed=args.sample_random_seed,
        )
    except Exception as exc:
        logger.error("Configuration validation failed: %s", exc)
        return 1

    if args.dry_run:
        log_event(
            logger,
            "Validated dry-run plan",
            experiment=experiment_config["experiment_name"],
            provider=model_config["provider"]["type"],
            model=model_config["provider"]["model"],
            examples=len(selected_examples),
            subset=subset_path,
        )
        plan_payload = _build_plan_payload(
            config_path=config_path,
            experiment_config=experiment_config,
            model_config=model_config,
            prompt_config=prompt_config,
            subset_path=subset_path,
            n_examples_total=len(examples),
            n_examples_planned=len(selected_examples),
            args=args,
            effective_stop_on_error_rate=effective_stop_on_error_rate,
        )
        print(json.dumps(plan_payload, sort_keys=True))
        return 0

    if args.estimate_only:
        log_event(
            logger,
            "Starting budget estimate",
            experiment=experiment_config["experiment_name"],
            provider=model_config["provider"]["type"],
            model=model_config["provider"]["model"],
            examples=len(selected_examples),
        )
        ensure_output_dirs(output_root)
        pricing_payload = _build_provider_pricing_payload(
            model_config=model_config,
            prompt_config=prompt_config,
        )
        estimate_payload = estimate_run_budget(
            subset=selected_examples,
            prompt_mode=prompt_config["mode"],
            provider_pricing=pricing_payload,
        )
        experiment_slug = _slugify_experiment_name(str(experiment_config.get("experiment_name", "experiment")))
        estimate_path = (
            output_root
            / "metrics"
            / f"{_timestamp_slug()}_{experiment_slug}_budget_estimate.json"
        ).resolve()
        estimate_record = {
            **estimate_payload,
            "mode": "estimate_only",
            "created_at_utc": utc_now_iso(),
            "config_path": str(config_path),
            "config_sha256": sha256_file(config_path),
            "model_config_path": str(model_config_path),
            "prompt_config_path": str(prompt_config_path),
            "subset_path": str(subset_path),
            "subset_sha256": sha256_file(subset_path),
            "n_examples_total": len(examples),
            "n_examples_planned": len(selected_examples),
            "max_examples": args.max_examples,
            "sample_random_seed": args.sample_random_seed,
        }
        write_json(estimate_path, estimate_record)
        summary_payload = {
            "mode": "estimate_only",
            "estimate_path": str(estimate_path),
            "n_examples_planned": len(selected_examples),
            "estimated_total_cost_usd": estimate_record["estimated_total_cost_usd"],
        }
        log_event(
            logger,
            "Budget estimate completed",
            estimate_path=estimate_path,
            estimated_total_cost_usd=estimate_record["estimated_total_cost_usd"],
        )
        print(json.dumps(summary_payload, sort_keys=True))
        return 0

    try:
        log_event(
            logger,
            "Starting inference run",
            experiment=experiment_config["experiment_name"],
            provider=model_config["provider"]["type"],
            model=model_config["provider"]["model"],
            examples=len(selected_examples),
            output_root=output_root,
        )
        with build_progress() as progress:
            task_id = progress.add_task(
                "Running inference",
                total=max(len(selected_examples), 1),
                status="initializing",
            )

            def progress_callback(event: dict[str, Any]) -> None:
                progress.update(
                    task_id,
                    total=max(int(event.get("total", 0)), 1),
                    completed=int(event.get("processed", 0)),
                    description=str(event.get("experiment_name", "Running inference")),
                    status=_format_progress_status(event),
                )

            run_summary = run_inference(
                config_path=config_path,
                output_root=output_root,
                project_root=project_root,
                max_examples=args.max_examples,
                sample_random_seed=args.sample_random_seed,
                max_total_cost_usd=args.max_total_cost_usd,
                stop_on_error_rate=effective_stop_on_error_rate,
                require_successful_coverage=args.require_successful_coverage,
                max_provider_requeues_per_example=args.max_provider_requeues_per_example,
                progress_callback=progress_callback,
            )
    except Exception as exc:
        logger.error("Inference run failed: %s", exc)
        return 1

    log_event(
        logger,
        "Inference run completed",
        run_id=run_summary.run_id,
        processed=run_summary.n_examples_processed,
        provider_successes=run_summary.n_provider_successes,
        planned=run_summary.n_examples_planned,
        successful=run_summary.n_successful,
        provider_failures=run_summary.n_provider_failures,
        provider_failure_attempts=run_summary.n_provider_failure_attempts,
        parse_failures=run_summary.n_parse_failures,
        total_estimated_cost_usd=f"{run_summary.total_estimated_cost_usd:.6f}",
        stop_reason=run_summary.stop_reason,
    )
    summary_payload = {
        "mode": "run",
        "run_id": run_summary.run_id,
        "stop_reason": run_summary.stop_reason,
        "n_examples_planned": run_summary.n_examples_planned,
        "n_examples_processed": run_summary.n_examples_processed,
        "n_provider_successes": run_summary.n_provider_successes,
        "n_successful": run_summary.n_successful,
        "n_provider_failures": run_summary.n_provider_failures,
        "n_provider_failure_attempts": run_summary.n_provider_failure_attempts,
        "n_parse_failures": run_summary.n_parse_failures,
        "total_estimated_cost_usd": run_summary.total_estimated_cost_usd,
        "effective_stop_on_error_rate": effective_stop_on_error_rate,
        "require_successful_coverage": args.require_successful_coverage,
        "max_provider_requeues_per_example": args.max_provider_requeues_per_example,
        "predictions_path": str(run_summary.run_paths.predictions_path.resolve()),
        "errors_path": str(run_summary.run_paths.errors_path.resolve()),
        "run_metadata_path": str(run_summary.run_paths.run_metadata_path.resolve()),
    }
    print(json.dumps(summary_payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
