"""Base provider contracts and normalized response models.

This module defines a provider-agnostic interface and shared models that
all provider backends (e.g., OpenRouter, local stubs) must follow.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, model_validator


class ProviderSettings(BaseModel):
    """Runtime generation settings passed to provider clients.

    Attributes:
        model: Provider-specific model identifier.
        max_output_tokens: Upper bound for generated completion tokens.
        temperature: Sampling temperature.
        top_p: Nucleus sampling probability.
        timeout_seconds: Request timeout budget in seconds.
        metadata: Optional provider-specific extension payload.
    """

    model: str = Field(min_length=1)
    max_output_tokens: int = Field(default=32, gt=0)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class UsageStats(BaseModel):
    """Token and cost usage attached to one provider call.

    Attributes:
        input_tokens: Provider-reported input tokens.
        output_tokens: Provider-reported output tokens.
        total_tokens: Provider-reported total tokens.
        estimated: Whether usage/cost values are estimates.
        cost_usd: Estimated or exact monetary cost in USD.
    """

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    estimated: bool = False
    cost_usd: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def validate_token_consistency(self) -> UsageStats:
        """Validate consistency between split and total token counts.

        Returns:
            UsageStats: The validated model instance.

        Raises:
            ValueError: If ``total_tokens`` is smaller than input + output.
        """
        if (
            self.total_tokens is not None
            and self.input_tokens is not None
            and self.output_tokens is not None
            and self.total_tokens < (self.input_tokens + self.output_tokens)
        ):
            raise ValueError(
                "total_tokens cannot be smaller than input_tokens + output_tokens."
            )
        return self


class ProviderResult(BaseModel):
    """Normalized provider output record.

    Attributes:
        text: Raw model output text, if available.
        usage: Token/cost usage details.
        raw: Provider raw payload for diagnostics.
        status: Normalized status label (e.g., ``ok``, ``provider_error``).
        error: Optional normalized error message.
        latency_ms: End-to-end provider latency in milliseconds.
        provider_http_status: HTTP status code when available.
        provider_finish_reason: Provider-native completion stop reason when available.
    """

    text: str | None = None
    usage: UsageStats | None = None
    raw: Any = None
    status: str = Field(default="ok", min_length=1)
    error: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    provider_http_status: int | None = Field(default=None, ge=100, le=599)
    provider_finish_reason: str | None = None

    @model_validator(mode="after")
    def validate_status_error_consistency(self) -> ProviderResult:
        """Validate status and error consistency constraints.

        Returns:
            ProviderResult: The validated model instance.

        Raises:
            ValueError: If an ``ok`` status includes an error message.
        """
        if self.status == "ok" and self.error is not None:
            raise ValueError("error must be None when status is 'ok'.")
        return self

    @classmethod
    def ok(
        cls,
        *,
        text: str,
        usage: UsageStats | None = None,
        raw: Any = None,
        latency_ms: float | None = None,
        provider_http_status: int | None = 200,
        provider_finish_reason: str | None = None,
    ) -> ProviderResult:
        """Build successful provider result.

        Args:
            text: Model output text.
            usage: Optional usage stats.
            raw: Optional raw provider payload.
            latency_ms: Optional request latency in milliseconds.
            provider_http_status: Optional HTTP status code.
            provider_finish_reason: Optional provider-native stop reason.

        Returns:
            ProviderResult: Successful normalized result.
        """
        return cls(
            text=text,
            usage=usage,
            raw=raw,
            status="ok",
            error=None,
            latency_ms=latency_ms,
            provider_http_status=provider_http_status,
            provider_finish_reason=provider_finish_reason,
        )

    @classmethod
    def failure(
        cls,
        *,
        status: str,
        error: str,
        raw: Any = None,
        latency_ms: float | None = None,
        provider_http_status: int | None = None,
        usage: UsageStats | None = None,
        provider_finish_reason: str | None = None,
    ) -> ProviderResult:
        """Build failed provider result.

        Args:
            status: Failure status label (for example ``provider_error``).
            error: Normalized error message.
            raw: Optional raw provider payload.
            latency_ms: Optional request latency in milliseconds.
            provider_http_status: Optional HTTP status code.
            usage: Optional usage stats.
            provider_finish_reason: Optional provider-native stop reason.

        Returns:
            ProviderResult: Failed normalized result.

        Raises:
            ValueError: If ``status`` equals ``ok``.
        """
        if status == "ok":
            raise ValueError("failure() cannot be called with status='ok'.")
        return cls(
            text=None,
            usage=usage,
            raw=raw,
            status=status,
            error=error,
            latency_ms=latency_ms,
            provider_http_status=provider_http_status,
            provider_finish_reason=provider_finish_reason,
        )


@runtime_checkable
class ProviderClient(Protocol):
    """Normalized provider client contract."""

    def generate(self, prompt: str, settings: ProviderSettings) -> ProviderResult:
        """Generate model output for a prompt.

        Args:
            prompt: Prompt text payload.
            settings: Provider runtime settings.

        Returns:
            ProviderResult: Normalized provider result.
        """
        ...
