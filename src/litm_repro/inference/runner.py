"""Core inference runner orchestration for KV retrieval experiments."""

from __future__ import annotations

import platform
import random
import re
import socket
import subprocess
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from litm_repro.data.kv_schema import CanonicalKvExample
from litm_repro.hashing import sha256_file
from litm_repro.inference.response_parser import ParseResult, parse_response
from litm_repro.inference.retry_policy import run_with_retries
from litm_repro.io_utils import iter_jsonl, write_json, write_jsonl
from litm_repro.logging_utils import utc_now_iso
from litm_repro.manifests import RunMetadata
from litm_repro.paths import PROJECT_ROOT, ensure_output_dirs
from litm_repro.prompts import PromptMode, build_prompt, compute_prompt_hash
from litm_repro.providers.base import ProviderClient, ProviderResult, ProviderSettings, UsageStats
from litm_repro.providers.local_model import LocalModelClient
from litm_repro.providers.openrouter import OpenRouterClient
from litm_repro.token_estimation import estimate_tokens_from_text


@dataclass(frozen=True, slots=True)
class RunPaths:
    """Materialized output paths for a single run.

    Attributes:
        output_root: Root output directory.
        predictions_path: Prediction JSONL output path.
        errors_path: Error JSONL output path.
        run_metadata_path: Run metadata JSON output path.
        prompts_dir: Prompt text directory for this run.
    """

    output_root: Path
    predictions_path: Path
    errors_path: Path
    run_metadata_path: Path
    prompts_dir: Path


@dataclass(frozen=True, slots=True)
class RunContext:
    """Resolved run context and static configuration for one execution.

    Attributes:
        run_id: Unique run identifier.
        experiment_name: Experiment name from manifest.
        config_path: Experiment manifest path.
        model_config_path: Model config path.
        prompt_config_path: Prompt config path.
        subset_path: Subset dataset path.
        provider_type: Provider type string.
        provider_model: Provider model identifier.
        prompt_mode: Prompt mode used for rendering.
        prompt_template_version: Prompt template version.
    """

    run_id: str
    experiment_name: str
    config_path: Path
    model_config_path: Path
    prompt_config_path: Path
    subset_path: Path
    provider_type: str
    provider_model: str
    prompt_mode: PromptMode
    prompt_template_version: str


@dataclass(frozen=True, slots=True)
class RunSummary:
    """High-level summary for completed run.

    Attributes:
        run_id: Unique run identifier.
        stop_reason: Terminal stop reason.
        n_examples_planned: Planned number of examples.
        n_examples_processed: Final prediction rows written.
        n_provider_successes: Final examples with provider status ``ok``.
        n_successful: Successful prediction count.
        n_provider_failures: Final unresolved provider failure count.
        n_provider_failure_attempts: Total provider-failure attempts observed.
        n_parse_failures: Parse failure count.
        total_estimated_cost_usd: Sum of usage cost values.
        run_paths: Output paths for this run.
    """

    run_id: str
    stop_reason: str
    n_examples_planned: int
    n_examples_processed: int
    n_successful: int
    n_provider_failures: int
    n_parse_failures: int
    total_estimated_cost_usd: float
    run_paths: RunPaths
    n_provider_successes: int = 0
    n_provider_failure_attempts: int = 0


def run_inference(
    *,
    config_path: Path,
    output_root: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    max_examples: int | None = None,
    sample_random_seed: int | None = None,
    max_total_cost_usd: float | None = None,
    stop_on_error_rate: float | None = None,
    require_successful_coverage: bool = False,
    max_provider_requeues_per_example: int = 0,
    provider_client: ProviderClient | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> RunSummary:
    """Run end-to-end inference loop for one experiment manifest.

    Args:
        config_path: Experiment manifest path.
        output_root: Optional output root override.
        project_root: Project root used to resolve relative paths.
        max_examples: Optional cap on number of processed examples.
        sample_random_seed: Optional seed for random subset sampling when
            ``max_examples`` is smaller than subset size.
        max_total_cost_usd: Optional run-level cost guard override.
        stop_on_error_rate: Optional error-rate guard override.
        require_successful_coverage: When ``True``, transient provider errors do
            not consume planned example slots. The runner requeues those examples
            until a provider-successful response is collected or the per-example
            requeue limit is exhausted.
        max_provider_requeues_per_example: Maximum number of times to requeue
            one example after a provider-level failure when
            ``require_successful_coverage`` is enabled.
        provider_client: Optional provider instance override.
        progress_callback: Optional callback receiving progress event payloads.

    Returns:
        RunSummary: Completed run summary.

    Raises:
        ValueError: If configuration is invalid.
        FileNotFoundError: If referenced input files do not exist.
    """
    if max_provider_requeues_per_example < 0:
        raise ValueError(
            "max_provider_requeues_per_example must be >= 0, "
            f"got {max_provider_requeues_per_example}."
        )

    config_path = config_path.resolve()
    experiment_config = _read_yaml_object(config_path)
    model_config_path = _resolve_path(experiment_config["model_config"], project_root=project_root)
    prompt_config_path = _resolve_path(experiment_config["prompt_config"], project_root=project_root)
    subset_path = _resolve_path(experiment_config["input"]["path"], project_root=project_root)

    model_config = _read_yaml_object(model_config_path)
    prompt_config = _read_yaml_object(prompt_config_path)

    prompt_mode = PromptMode.from_value(prompt_config["mode"])
    prompt_template_version = str(prompt_config["template_version"])
    provider_type = str(model_config["provider"]["type"]).strip().lower()
    provider_model = str(model_config["provider"]["model"])
    experiment_name = str(experiment_config["experiment_name"])

    run_id = _build_run_id(experiment_name)
    run_context = RunContext(
        run_id=run_id,
        experiment_name=experiment_name,
        config_path=config_path,
        model_config_path=model_config_path,
        prompt_config_path=prompt_config_path,
        subset_path=subset_path,
        provider_type=provider_type,
        provider_model=provider_model,
        prompt_mode=prompt_mode,
        prompt_template_version=prompt_template_version,
    )
    run_paths = _prepare_run_paths(run_id=run_id, output_root=output_root)

    provider_settings = _build_provider_settings(model_config)
    provider = provider_client or _build_provider_client(model_config=model_config)
    retry_config = _normalize_retry_config(model_config)

    logging_config = experiment_config.get("logging", {})
    save_prompts = bool(logging_config.get("save_prompts", False))
    save_raw_responses = bool(logging_config.get("save_raw_responses", True))
    save_usage = bool(logging_config.get("save_usage", True))
    sample_debug_examples = max(int(logging_config.get("sample_debug_examples", 0)), 0)
    seed = int(experiment_config.get("seed", 0))

    examples = _load_subset_examples(subset_path)
    examples = _apply_example_selection(
        examples=examples,
        max_examples=max_examples,
        sample_random_seed=sample_random_seed,
    )

    prompt_example_ids_to_save = _select_prompt_sample_ids(
        examples=examples,
        save_prompts=save_prompts,
        sample_debug_examples=sample_debug_examples,
        seed=seed,
    )

    configured_max_cost = float(experiment_config.get("cost_control", {}).get("max_total_cost_usd", float("inf")))
    configured_stop_rate = float(experiment_config.get("cost_control", {}).get("stop_on_error_rate", 1.0))
    max_total_cost = configured_max_cost if max_total_cost_usd is None else float(max_total_cost_usd)
    stop_error_rate = configured_stop_rate if stop_on_error_rate is None else float(stop_on_error_rate)

    _emit_progress_event(
        progress_callback,
        event="start",
        run_id=run_id,
        experiment_name=experiment_name,
        provider=provider_type,
        model_name=provider_model,
        total=len(examples),
        processed=0,
        n_provider_successes=0,
        n_successful=0,
        n_provider_failures=0,
        n_provider_failure_attempts=0,
        n_parse_failures=0,
        error_rate=0.0,
        total_cost_usd=0.0,
        require_successful_coverage=require_successful_coverage,
    )

    started_at = utc_now_iso()
    started_perf = time.perf_counter()
    predictions: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    provider_successes = 0
    provider_failures = 0
    provider_failure_attempts = 0
    parse_failures = 0
    successes = 0
    total_cost_usd = 0.0
    stop_reason = "completed"
    pending_examples: deque[tuple[CanonicalKvExample, int]] = deque((example, 0) for example in examples)

    while pending_examples:
        example, provider_requeues_used = pending_examples.popleft()
        prompt_text = build_prompt(
            example,
            mode=run_context.prompt_mode,
            template_version=run_context.prompt_template_version,
        )
        prompt_hash = compute_prompt_hash(prompt_text)

        prompt_path = run_paths.prompts_dir / f"{example.example_id}.txt"
        if example.example_id in prompt_example_ids_to_save:
            prompt_path.write_text(prompt_text, encoding="utf-8")

        def operation() -> ProviderResult:
            return provider.generate(prompt_text, provider_settings)

        provider_result = run_with_retries(
            operation,
            max_retries=retry_config["max_retries"],
            base_seconds=retry_config["backoff_initial_seconds"],
            max_seconds=retry_config["backoff_max_seconds"],
            jitter_ratio=retry_config["jitter_ratio"],
        )

        parse_result = _parse_provider_result(provider_result)

        usage_stats = provider_result.usage or _estimate_usage_fallback(
            prompt_text=prompt_text,
            response_text=provider_result.text,
        )
        cost_usd = float(usage_stats.cost_usd or 0.0)
        total_cost_usd += cost_usd

        if provider_result.status != "ok":
            provider_failure_attempts += 1
            errors.append(
                _build_error_record(
                    run_context=run_context,
                    example=example,
                    provider_result=provider_result,
                    parse_result=parse_result,
                )
            )
            if require_successful_coverage and provider_requeues_used < max_provider_requeues_per_example:
                pending_examples.append((example, provider_requeues_used + 1))
            else:
                provider_failures += 1
                if not require_successful_coverage:
                    predictions.append(
                        _build_prediction_record(
                            run_context=run_context,
                            example=example,
                            prompt_hash=prompt_hash,
                            prompt_path=prompt_path
                            if example.example_id in prompt_example_ids_to_save
                            else None,
                            provider_result=provider_result,
                            parse_result=parse_result,
                            usage_stats=usage_stats if save_usage else None,
                            save_raw_responses=save_raw_responses,
                        )
                    )
        else:
            provider_successes += 1
            if not parse_result.parse_success:
                parse_failures += 1
                errors.append(
                    _build_error_record(
                        run_context=run_context,
                        example=example,
                        provider_result=provider_result,
                        parse_result=parse_result,
                    )
                )
            else:
                successes += 1

            predictions.append(
                _build_prediction_record(
                    run_context=run_context,
                    example=example,
                    prompt_hash=prompt_hash,
                    prompt_path=prompt_path if example.example_id in prompt_example_ids_to_save else None,
                    provider_result=provider_result,
                    parse_result=parse_result,
                    usage_stats=usage_stats if save_usage else None,
                    save_raw_responses=save_raw_responses,
                )
            )

        processed = provider_successes if require_successful_coverage else len(predictions)
        error_rate = _compute_error_rate(
            require_successful_coverage=require_successful_coverage,
            n_examples_processed=processed,
            n_provider_failures=provider_failures,
            n_parse_failures=parse_failures,
        )
        _emit_progress_event(
            progress_callback,
            event="advance",
            run_id=run_id,
            experiment_name=experiment_name,
            provider=provider_type,
            model_name=provider_model,
            total=len(examples),
            processed=processed,
            n_provider_successes=provider_successes,
            n_successful=successes,
            n_provider_failures=provider_failures,
            n_provider_failure_attempts=provider_failure_attempts,
            n_parse_failures=parse_failures,
            error_rate=error_rate,
            total_cost_usd=total_cost_usd,
            latest_status=provider_result.status,
            require_successful_coverage=require_successful_coverage,
        )
        if total_cost_usd > max_total_cost:
            stop_reason = "max_total_cost_exceeded"
            break
        if error_rate > stop_error_rate:
            stop_reason = "error_rate_exceeded"
            break

    if (
        stop_reason == "completed"
        and require_successful_coverage
        and provider_successes < len(examples)
    ):
        stop_reason = "provider_success_target_not_met"

    write_jsonl(run_paths.predictions_path, predictions)
    write_jsonl(run_paths.errors_path, errors)

    completed_at = utc_now_iso()
    duration_sec = time.perf_counter() - started_perf
    metadata = _build_run_metadata(
        run_context=run_context,
        run_paths=run_paths,
        started_at=started_at,
        completed_at=completed_at,
        duration_sec=duration_sec,
        n_examples_planned=len(examples),
        n_examples_processed=len(predictions),
        n_provider_successes=provider_successes,
        n_successful=successes,
        n_provider_failures=provider_failures,
        n_provider_failure_attempts=provider_failure_attempts,
        n_parse_failures=parse_failures,
        total_estimated_cost_usd=total_cost_usd,
        stop_reason=stop_reason,
        require_successful_coverage=require_successful_coverage,
        max_provider_requeues_per_example=max_provider_requeues_per_example,
    )
    write_json(run_paths.run_metadata_path, metadata)

    final_processed = provider_successes if require_successful_coverage else len(predictions)
    final_error_rate = _compute_error_rate(
        require_successful_coverage=require_successful_coverage,
        n_examples_processed=final_processed,
        n_provider_failures=provider_failures,
        n_parse_failures=parse_failures,
    )
    _emit_progress_event(
        progress_callback,
        event="complete",
        run_id=run_id,
        experiment_name=experiment_name,
        provider=provider_type,
        model_name=provider_model,
        total=len(examples),
        processed=final_processed,
        n_provider_successes=provider_successes,
        n_successful=successes,
        n_provider_failures=provider_failures,
        n_provider_failure_attempts=provider_failure_attempts,
        n_parse_failures=parse_failures,
        error_rate=final_error_rate,
        total_cost_usd=total_cost_usd,
        stop_reason=stop_reason,
        require_successful_coverage=require_successful_coverage,
    )

    return RunSummary(
        run_id=run_id,
        stop_reason=stop_reason,
        n_examples_planned=len(examples),
        n_examples_processed=len(predictions),
        n_provider_successes=provider_successes,
        n_successful=successes,
        n_provider_failures=provider_failures,
        n_provider_failure_attempts=provider_failure_attempts,
        n_parse_failures=parse_failures,
        total_estimated_cost_usd=total_cost_usd,
        run_paths=run_paths,
    )


def _compute_error_rate(
    *,
    require_successful_coverage: bool,
    n_examples_processed: int,
    n_provider_failures: int,
    n_parse_failures: int,
) -> float:
    """Compute run-level error rate for early-stop and progress reporting."""
    if n_examples_processed <= 0:
        return 0.0
    if require_successful_coverage:
        return n_parse_failures / n_examples_processed
    return (n_provider_failures + n_parse_failures) / n_examples_processed


def _emit_progress_event(
    callback: Callable[[dict[str, Any]], None] | None,
    **payload: Any,
) -> None:
    """Emit progress payload to callback when configured."""
    if callback is None:
        return
    callback(dict(payload))


def _read_yaml_object(path: Path) -> dict[str, Any]:
    """Read YAML file and validate top-level mapping.

    Args:
        path: YAML file path.

    Returns:
        dict[str, Any]: Parsed YAML object.

    Raises:
        ValueError: If YAML top-level is not an object.
    """
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML object in {path}, got {type(payload).__name__}.")
    return payload


def _resolve_path(path_value: str | Path, *, project_root: Path) -> Path:
    """Resolve path value relative to project root when needed.

    Args:
        path_value: Raw path value from config.
        project_root: Project root directory.

    Returns:
        Path: Resolved absolute path.
    """
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()


def _build_run_id(experiment_name: str) -> str:
    """Build run identifier using UTC timestamp and experiment slug.

    Args:
        experiment_name: Experiment name.

    Returns:
        str: Unique run id.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", experiment_name).strip("_").lower()
    if not slug:
        slug = "run"
    return f"{timestamp}_{slug}"


def _prepare_run_paths(*, run_id: str, output_root: Path | None) -> RunPaths:
    """Create all output paths for one run.

    Args:
        run_id: Run identifier.
        output_root: Optional output root override.

    Returns:
        RunPaths: Materialized output paths.
    """
    if output_root is None:
        output_root = PROJECT_ROOT / "outputs"
    output_root = output_root.resolve()
    ensure_output_dirs(output_root)

    logs_root = output_root / "logs"
    errors_dir = logs_root / "errors"
    metadata_dir = logs_root / "run_metadata"
    prompts_dir = logs_root / "prompts" / run_id
    errors_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)

    return RunPaths(
        output_root=output_root,
        predictions_path=output_root / "predictions" / f"{run_id}.jsonl",
        errors_path=errors_dir / f"{run_id}.jsonl",
        run_metadata_path=metadata_dir / f"{run_id}.json",
        prompts_dir=prompts_dir,
    )


def _load_subset_examples(path: Path) -> list[CanonicalKvExample]:
    """Load canonical subset examples from JSONL.

    Args:
        path: Subset JSONL path.

    Returns:
        list[CanonicalKvExample]: Loaded canonical examples.

    Raises:
        ValueError: If subset is empty.
    """
    examples = [CanonicalKvExample.model_validate(payload) for payload in iter_jsonl(path, strict=True)]
    if not examples:
        raise ValueError(f"Subset file is empty: {path}")
    return examples


def _select_prompt_sample_ids(
    *,
    examples: list[CanonicalKvExample],
    save_prompts: bool,
    sample_debug_examples: int,
    seed: int,
) -> set[str]:
    """Select example ids for prompt text persistence.

    Args:
        examples: Loaded examples.
        save_prompts: Whether prompt saving is enabled.
        sample_debug_examples: Number of prompts to save.
        seed: Sampling seed.

    Returns:
        set[str]: Selected example ids.
    """
    if not save_prompts or sample_debug_examples <= 0:
        return set()
    example_ids = [example.example_id for example in examples]
    if sample_debug_examples >= len(example_ids):
        return set(example_ids)
    rng = random.Random(seed)
    return set(rng.sample(example_ids, sample_debug_examples))


def _apply_example_selection(
    *,
    examples: list[CanonicalKvExample],
    max_examples: int | None,
    sample_random_seed: int | None,
) -> list[CanonicalKvExample]:
    """Apply max-example limit and optional random sampling.

    Args:
        examples: Loaded canonical examples.
        max_examples: Optional max number of examples to keep.
        sample_random_seed: Optional seed for random sampling.

    Returns:
        list[CanonicalKvExample]: Selected examples.

    Raises:
        ValueError: If ``max_examples`` is negative.
    """
    if max_examples is None:
        return examples
    if max_examples < 0:
        raise ValueError(f"max_examples must be >= 0, got {max_examples}.")
    if max_examples >= len(examples):
        return examples
    if sample_random_seed is None:
        return examples[:max_examples]
    rng = random.Random(sample_random_seed)
    return rng.sample(examples, max_examples)


def _build_provider_settings(model_config: dict[str, Any]) -> ProviderSettings:
    """Build provider settings object from model config payload.

    Args:
        model_config: Model config mapping.

    Returns:
        ProviderSettings: Normalized provider settings.
    """
    request_config = model_config.get("request", {})
    metadata = request_config.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return ProviderSettings(
        model=str(model_config["provider"]["model"]),
        max_output_tokens=int(request_config.get("max_output_tokens", 32)),
        temperature=float(request_config.get("temperature", 0.0)),
        top_p=float(request_config.get("top_p", 1.0)),
        timeout_seconds=float(request_config.get("timeout_seconds", 60.0)),
        metadata=metadata,
    )


def _normalize_retry_config(model_config: dict[str, Any]) -> dict[str, float | int]:
    """Normalize retry policy config from model configuration.

    Args:
        model_config: Model config mapping.

    Returns:
        dict[str, float | int]: Normalized retry parameters.
    """
    retry_config = model_config.get("retry", {})
    return {
        "max_retries": int(retry_config.get("max_retries", 5)),
        "backoff_initial_seconds": float(retry_config.get("backoff_initial_seconds", 1.0)),
        "backoff_max_seconds": float(retry_config.get("backoff_max_seconds", 20.0)),
        "jitter_ratio": float(retry_config.get("jitter_ratio", 0.1)),
    }


def _build_provider_client(*, model_config: dict[str, Any]) -> ProviderClient:
    """Build provider client from model config payload.

    Args:
        model_config: Model config mapping.

    Returns:
        ProviderClient: Provider client instance.

    Raises:
        ValueError: If provider type is unsupported.
    """
    provider_config = model_config.get("provider", {})
    provider_type = str(provider_config.get("type", "")).strip().lower()
    if provider_type == "local":
        return LocalModelClient()
    if provider_type == "openrouter":
        base_url = provider_config.get("api_base_url")
        return OpenRouterClient(base_url=str(base_url) if base_url else None)
    raise ValueError(f"Unsupported provider type: {provider_type!r}")


def _parse_provider_result(provider_result: ProviderResult) -> ParseResult:
    """Parse provider output into a normalized prediction candidate.

    Args:
        provider_result: Provider result payload.

    Returns:
        ParseResult: Parsed result with parser diagnostics.
    """
    if provider_result.status != "ok":
        return ParseResult(
            parsed_prediction=None,
            parse_method="skipped_provider_error",
            parse_success=False,
            parser_notes=["provider_error"],
        )
    return parse_response(provider_result.text)


def _estimate_usage_fallback(*, prompt_text: str, response_text: str | None) -> UsageStats:
    """Estimate usage when provider did not return usage stats.

    Args:
        prompt_text: Prompt text payload.
        response_text: Provider output text.

    Returns:
        UsageStats: Estimated usage payload.
    """
    input_tokens = estimate_tokens_from_text(prompt_text)
    output_tokens = estimate_tokens_from_text(response_text or "")
    total_tokens = input_tokens + output_tokens
    return UsageStats(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated=True,
        cost_usd=0.0,
    )


def _build_prediction_record(
    *,
    run_context: RunContext,
    example: CanonicalKvExample,
    prompt_hash: str,
    prompt_path: Path | None,
    provider_result: ProviderResult,
    parse_result: ParseResult,
    usage_stats: UsageStats | None,
    save_raw_responses: bool,
) -> dict[str, Any]:
    """Build prediction JSONL record.

    Args:
        run_context: Run context payload.
        example: Canonical input example.
        prompt_hash: Prompt text hash.
        prompt_path: Saved prompt path when available.
        provider_result: Provider result payload.
        parse_result: Parsed response result.
        usage_stats: Usage statistics payload.
        save_raw_responses: Whether raw response should be persisted.

    Returns:
        dict[str, Any]: Prediction record.
    """
    return {
        "run_id": run_context.run_id,
        "example_id": example.example_id,
        "provider": run_context.provider_type,
        "model_name": run_context.provider_model,
        "prompt_mode": run_context.prompt_mode.value,
        "prompt_template_version": run_context.prompt_template_version,
        "prompt_hash": prompt_hash,
        "raw_prompt_path": str(prompt_path.resolve()) if prompt_path else None,
        "num_keys": example.num_keys,
        "gold_index": example.gold_index,
        "gold_value": example.value,
        "raw_response": provider_result.text if save_raw_responses else None,
        "parsed_prediction": parse_result.parsed_prediction,
        "parse_method": parse_result.parse_method,
        "parse_success": parse_result.parse_success,
        "parser_notes": parse_result.parser_notes,
        "latency_ms": provider_result.latency_ms,
        "usage": usage_stats.model_dump() if usage_stats is not None else None,
        "status": provider_result.status,
        "error": provider_result.error,
        "provider_http_status": provider_result.provider_http_status,
        "provider_finish_reason": provider_result.provider_finish_reason,
        "timestamp_utc": utc_now_iso(),
    }


def _build_error_record(
    *,
    run_context: RunContext,
    example: CanonicalKvExample,
    provider_result: ProviderResult,
    parse_result: ParseResult,
) -> dict[str, Any]:
    """Build error JSONL record.

    Args:
        run_context: Run context payload.
        example: Canonical input example.
        provider_result: Provider result payload.
        parse_result: Parse result payload.

    Returns:
        dict[str, Any]: Error record payload.
    """
    return {
        "run_id": run_context.run_id,
        "example_id": example.example_id,
        "status": provider_result.status,
        "error": provider_result.error,
        "provider_http_status": provider_result.provider_http_status,
        "parse_success": parse_result.parse_success,
        "parse_method": parse_result.parse_method,
        "parser_notes": parse_result.parser_notes,
        "raw_response": provider_result.text,
        "timestamp_utc": utc_now_iso(),
    }


def _build_run_metadata(
    *,
    run_context: RunContext,
    run_paths: RunPaths,
    started_at: str,
    completed_at: str,
    duration_sec: float,
    n_examples_planned: int,
    n_examples_processed: int,
    n_provider_successes: int,
    n_successful: int,
    n_provider_failures: int,
    n_provider_failure_attempts: int,
    n_parse_failures: int,
    total_estimated_cost_usd: float,
    stop_reason: str,
    require_successful_coverage: bool,
    max_provider_requeues_per_example: int,
) -> dict[str, Any]:
    """Build run metadata JSON payload.

    Args:
        run_context: Run context payload.
        run_paths: Run output paths.
        started_at: Run start UTC timestamp.
        completed_at: Run end UTC timestamp.
        duration_sec: Total duration in seconds.
        n_examples_planned: Planned example count.
        n_examples_processed: Processed example count.
        n_provider_successes: Provider-successful example count.
        n_successful: Successful prediction count.
        n_provider_failures: Final unresolved provider failure count.
        n_provider_failure_attempts: Total provider-failure attempts.
        n_parse_failures: Parse failure count.
        total_estimated_cost_usd: Total estimated cost.
        stop_reason: Terminal stop reason.
        require_successful_coverage: Whether provider failures were requeued.
        max_provider_requeues_per_example: Per-example requeue limit.

    Returns:
        dict[str, Any]: Run metadata object.
    """
    error_rate = _compute_error_rate(
        require_successful_coverage=require_successful_coverage,
        n_examples_processed=n_examples_processed,
        n_provider_failures=n_provider_failures,
        n_parse_failures=n_parse_failures,
    )
    metadata = {
        "manifest_version": "1.0",
        "schema_version": "run_metadata_v1",
        "stage": "stage_3_inference_runner",
        "run_id": run_context.run_id,
        "experiment_name": run_context.experiment_name,
        "manifest_path": str(run_context.config_path.resolve()),
        "manifest_sha256": sha256_file(run_context.config_path),
        "model_config_path": str(run_context.model_config_path.resolve()),
        "model_config_sha256": sha256_file(run_context.model_config_path),
        "prompt_config_path": str(run_context.prompt_config_path.resolve()),
        "prompt_config_sha256": sha256_file(run_context.prompt_config_path),
        "subset_path": str(run_context.subset_path.resolve()),
        "subset_sha256": sha256_file(run_context.subset_path),
        "provider": run_context.provider_type,
        "model_name": run_context.provider_model,
        "prompt_mode": run_context.prompt_mode.value,
        "prompt_template_version": run_context.prompt_template_version,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "duration_sec": duration_sec,
        "n_examples_planned": n_examples_planned,
        "n_examples_processed": n_examples_processed,
        "n_provider_successes": n_provider_successes,
        "n_successful": n_successful,
        "n_provider_failures": n_provider_failures,
        "n_provider_failure_attempts": n_provider_failure_attempts,
        "n_parse_failures": n_parse_failures,
        "error_rate": error_rate,
        "total_estimated_cost_usd": total_estimated_cost_usd,
        "stop_reason": stop_reason,
        "require_successful_coverage": require_successful_coverage,
        "max_provider_requeues_per_example": max_provider_requeues_per_example,
        "git_commit": _resolve_git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "evaluation_script_version": "scripts/score_kv_predictions.py@v1",
        "output_paths": {
            "predictions_path": str(run_paths.predictions_path.resolve()),
            "errors_path": str(run_paths.errors_path.resolve()),
            "run_metadata_path": str(run_paths.run_metadata_path.resolve()),
            "prompts_dir": str(run_paths.prompts_dir.resolve()),
        },
    }
    # Validate shape to avoid silent schema drift in downstream stages.
    return RunMetadata.model_validate(metadata).model_dump()


def _resolve_git_commit() -> str:
    """Resolve current git commit hash for reproducibility metadata.

    Returns:
        str: Git commit hash or ``unknown``.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=PROJECT_ROOT,
        )
    except Exception:
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    commit = result.stdout.strip()
    return commit or "unknown"
