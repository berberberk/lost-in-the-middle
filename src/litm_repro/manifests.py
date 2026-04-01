"""Centralized schema models for manifests and pipeline record contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ExperimentSubsetConfig(BaseModel):
    """Subset configuration block in experiment manifests.

    Attributes:
        name: Subset name.
        kind: Subset kind (for example ``single`` or ``breakpoint``).
        num_keys: Number of keys for single-slice subsets.
        positions: Optional explicit position list.
        n_per_position: Number of examples per position.
        lengths: Optional lengths for breakpoint subsets.
    """

    name: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    num_keys: int | None = Field(default=None, gt=0)
    positions: list[int] | None = None
    n_per_position: int = Field(gt=0)
    lengths: list[int] | None = None

    @model_validator(mode="after")
    def validate_positions_and_lengths(self) -> "ExperimentSubsetConfig":
        """Validate subset consistency for different subset kinds.

        Returns:
            ExperimentSubsetConfig: Validated model instance.
        """
        if self.positions is not None and not self.positions:
            raise ValueError("positions must be non-empty when provided.")
        if self.lengths is not None:
            if not self.lengths:
                raise ValueError("lengths must be non-empty when provided.")
            if any(length <= 0 for length in self.lengths):
                raise ValueError("lengths must contain only positive values.")
        if self.kind == "breakpoint" and self.lengths is None:
            raise ValueError("breakpoint subset kind requires lengths.")
        if self.kind != "breakpoint" and self.num_keys is None:
            raise ValueError("non-breakpoint subset kind requires num_keys.")
        return self


class ExperimentInputConfig(BaseModel):
    """Input block in experiment manifests.

    Attributes:
        path: Input subset path.
        num_keys: Number of keys expected in input.
    """

    path: str = Field(min_length=1)
    num_keys: int = Field(gt=0)


class ExperimentEvaluationConfig(BaseModel):
    """Evaluation block in experiment manifests.

    Attributes:
        metric_primary: Primary metric name.
        metric_secondary: Secondary metric name.
    """

    metric_primary: str = Field(min_length=1)
    metric_secondary: str = Field(min_length=1)


class ExperimentLoggingConfig(BaseModel):
    """Logging block in experiment manifests.

    Attributes:
        save_prompts: Whether to save prompt text artifacts.
        save_raw_responses: Whether to save raw provider outputs.
        save_usage: Whether to save usage stats.
        sample_debug_examples: Number of prompt debug samples.
    """

    save_prompts: bool = False
    save_raw_responses: bool = True
    save_usage: bool = True
    sample_debug_examples: int = Field(default=0, ge=0)


class ExperimentCostControlConfig(BaseModel):
    """Cost control block in experiment manifests.

    Attributes:
        max_total_cost_usd: Run cost cap in USD.
        stop_on_error_rate: Error-rate threshold in [0, 1].
    """

    max_total_cost_usd: float = Field(ge=0.0)
    stop_on_error_rate: float = Field(ge=0.0, le=1.0)


class ExperimentManifest(BaseModel):
    """Top-level experiment manifest schema.

    Attributes:
        config_version: Manifest version number.
        experiment_name: Experiment identifier.
        run_group: Run grouping label.
        seed: Random seed.
        model_config: Model config path.
        prompt_config: Prompt config path.
        subset: Subset configuration block.
        input: Input configuration block.
        evaluation: Evaluation configuration block.
        logging: Logging configuration block.
        cost_control: Cost control configuration block.
    """

    config_version: int = Field(ge=1)
    experiment_name: str = Field(min_length=1)
    run_group: str = Field(min_length=1)
    seed: int
    model_config_path: str = Field(min_length=1, alias="model_config")
    prompt_config_path: str = Field(min_length=1, alias="prompt_config")
    subset: ExperimentSubsetConfig
    input: ExperimentInputConfig
    evaluation: ExperimentEvaluationConfig
    logging: ExperimentLoggingConfig
    cost_control: ExperimentCostControlConfig


class UsagePayload(BaseModel):
    """Token and cost payload attached to prediction records.

    Attributes:
        input_tokens: Input token count.
        output_tokens: Output token count.
        total_tokens: Total token count.
        estimated: Whether usage numbers are estimated.
        cost_usd: Cost value in USD.
        estimated_cost_usd: Backward-compatible estimated cost alias.
    """

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    estimated: bool | None = None
    cost_usd: float | None = Field(default=None, ge=0.0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def validate_total_tokens_consistency(self) -> "UsagePayload":
        """Validate token consistency when split counts are present.

        Returns:
            UsagePayload: Validated model instance.
        """
        if (
            self.total_tokens is not None
            and self.input_tokens is not None
            and self.output_tokens is not None
            and self.total_tokens < (self.input_tokens + self.output_tokens)
        ):
            raise ValueError("total_tokens cannot be smaller than input_tokens + output_tokens.")
        return self


class PredictionRecord(BaseModel):
    """Prediction JSONL record contract.

    Attributes:
        run_id: Run identifier.
        example_id: Example identifier.
        provider: Provider name.
        model_name: Model name.
        prompt_mode: Prompt mode.
        prompt_template_version: Prompt template version.
        prompt_hash: Prompt hash value.
        num_keys: Number of keys in context.
        gold_index: Gold index in key-value list.
        gold_value: Gold value.
        raw_response: Raw model response.
        parsed_prediction: Parsed prediction value.
        parse_method: Parser method name.
        parse_success: Whether parsing succeeded.
        parser_notes: Parser diagnostics.
        latency_ms: Latency in milliseconds.
        usage: Usage payload.
        status: Provider status.
        error: Optional provider error message.
        timestamp_utc: Timestamp in UTC.
    """

    run_id: str = Field(min_length=1)
    example_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    prompt_mode: str = Field(min_length=1)
    prompt_template_version: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=16)
    num_keys: int = Field(gt=0)
    gold_index: int = Field(ge=0)
    gold_value: str = Field(min_length=1)
    raw_response: str | None = None
    parsed_prediction: str | None = None
    parse_method: str = Field(min_length=1)
    parse_success: bool
    parser_notes: list[str] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0.0)
    usage: UsagePayload | None = None
    status: str = Field(min_length=1)
    error: str | None = None
    timestamp_utc: str = Field(min_length=1)
    provider_http_status: int | None = Field(default=None, ge=100, le=599)
    provider_finish_reason: str | None = None
    raw_prompt_path: str | None = None

    @model_validator(mode="after")
    def validate_indices_and_status(self) -> "PredictionRecord":
        """Validate prediction-record consistency constraints.

        Returns:
            PredictionRecord: Validated model instance.
        """
        if self.gold_index >= self.num_keys:
            raise ValueError("gold_index must be smaller than num_keys.")
        if self.status == "ok" and self.error is not None:
            raise ValueError("status='ok' cannot include non-null error.")
        return self


class ScoredRecord(PredictionRecord):
    """Scored JSONL record contract extending prediction records."""

    is_exact_match: bool
    is_normalized_exact_match: bool
    match_type: Literal["exact", "substring", "normalized_exact", "none"]
    failure_category: Literal[
        "none",
        "wrong_value",
        "formatting_noise",
        "multiple_candidates",
        "empty_response",
        "truncated_response",
        "provider_error",
        "parser_error",
    ]
    parsed_clean: str
    gold_clean: str
    notes: list[str] = Field(default_factory=list)
    reparsed: bool | None = None


class RunMetadataOutputPaths(BaseModel):
    """Output paths block in run metadata payload."""

    predictions_path: str = Field(min_length=1)
    errors_path: str = Field(min_length=1)
    run_metadata_path: str = Field(min_length=1)
    prompts_dir: str = Field(min_length=1)


class RunMetadata(BaseModel):
    """Run metadata schema generated by inference runner."""

    manifest_version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    experiment_name: str = Field(min_length=1)
    manifest_path: str = Field(min_length=1)
    manifest_sha256: str = Field(min_length=16)
    model_config_path: str = Field(min_length=1)
    model_config_sha256: str = Field(min_length=16)
    prompt_config_path: str = Field(min_length=1)
    prompt_config_sha256: str = Field(min_length=16)
    subset_path: str = Field(min_length=1)
    subset_sha256: str = Field(min_length=16)
    provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    prompt_mode: str = Field(min_length=1)
    prompt_template_version: str = Field(min_length=1)
    started_at_utc: str = Field(min_length=1)
    completed_at_utc: str = Field(min_length=1)
    duration_sec: float = Field(ge=0.0)
    n_examples_planned: int = Field(ge=0)
    n_examples_processed: int = Field(ge=0)
    n_provider_successes: int = Field(default=0, ge=0)
    n_successful: int = Field(ge=0)
    n_provider_failures: int = Field(ge=0)
    n_provider_failure_attempts: int = Field(default=0, ge=0)
    n_parse_failures: int = Field(ge=0)
    error_rate: float = Field(ge=0.0, le=1.0)
    total_estimated_cost_usd: float = Field(ge=0.0)
    stop_reason: str = Field(min_length=1)
    require_successful_coverage: bool = False
    max_provider_requeues_per_example: int = Field(default=0, ge=0)
    git_commit: str = Field(min_length=1)
    python_version: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    host: str = Field(min_length=1)
    evaluation_script_version: str = Field(min_length=1)
    output_paths: RunMetadataOutputPaths


class SubsetSliceEntry(BaseModel):
    """Slice entry in subset manifest payload."""

    slice_name: str = Field(min_length=1)
    num_keys: int = Field(gt=0)
    positions: list[int] = Field(min_length=1)
    selected_by_position: dict[int | str, int] = Field(default_factory=dict)


class SubsetManifest(BaseModel):
    """Subset manifest schema."""

    manifest_version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    subset_name: str = Field(min_length=1)
    subset_kind: str = Field(min_length=1)
    output_path: str = Field(min_length=1)
    output_sha256: str = Field(min_length=16)
    total_examples: int = Field(ge=0)
    slices: list[SubsetSliceEntry] = Field(default_factory=list)


class BatchSummaryEntry(BaseModel):
    """One row contract in batch summary reports."""

    config_path: str = Field(min_length=1)
    run_id: str
    status: str = Field(min_length=1)
    n_examples: int = Field(ge=0)
    accuracy_em: str
    cost_usd: float = Field(ge=0.0)
    duration_sec: float = Field(ge=0.0)
    error: str
