"""OpenRouter provider backend with normalized result mapping."""

from __future__ import annotations

import inspect
import json
import socket
import time
from collections.abc import Callable, Mapping
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from litm_repro.config import get_settings
from litm_repro.providers.base import ProviderResult, ProviderSettings, UsageStats

_DEFAULT_OPENROUTER_CHAT_PATH = "/chat/completions"


class OpenRouterClient:
    """OpenRouter provider client.

    This client sends chat-completions requests to OpenRouter and converts
    responses to the provider-agnostic :class:`ProviderResult` schema.

    Attributes:
        base_url: OpenRouter API base URL.
        request_executor: HTTP request function used for dependency injection.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        request_executor: Callable[..., Any] = urlopen,
    ) -> None:
        """Initialize OpenRouter client.

        Args:
            api_key: API key for OpenRouter. If omitted, value is loaded from settings.
            base_url: OpenRouter API base URL. If omitted, value is loaded from settings.
            request_executor: Callable used to execute HTTP requests.
        """
        settings = get_settings()
        self._api_key = api_key or settings.require_openrouter_api_key()
        self.base_url = (base_url or str(settings.openrouter_base_url)).rstrip("/")
        self.request_executor = request_executor

    def generate(self, prompt: str, settings: ProviderSettings) -> ProviderResult:
        """Generate model output for a prompt.

        Args:
            prompt: Prompt text payload.
            settings: Provider runtime settings.

        Returns:
            ProviderResult: Normalized provider result.
        """
        request = self._build_request(prompt=prompt, settings=settings)
        start = time.perf_counter()
        try:
            response = self._execute_request(request, float(settings.timeout_seconds))
            try:
                raw_body = response.read().decode("utf-8", errors="replace")
                http_status = int(getattr(response, "status", response.getcode()))
            finally:
                close_method = getattr(response, "close", None)
                if callable(close_method):
                    close_method()
            latency_ms = (time.perf_counter() - start) * 1000.0
            return self._handle_http_response(raw_body=raw_body, http_status=http_status, latency_ms=latency_ms)
        except HTTPError as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            return self._handle_http_error(exc, latency_ms=latency_ms)
        except TimeoutError as exc:
            return ProviderResult.failure(
                status="timeout_error",
                error=f"Timeout while calling OpenRouter: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )
        except socket.timeout as exc:
            return ProviderResult.failure(
                status="timeout_error",
                error=f"Socket timeout while calling OpenRouter: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )
        except URLError as exc:
            return ProviderResult.failure(
                status="network_error",
                error=f"Network error while calling OpenRouter: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            return ProviderResult.failure(
                status="provider_error",
                error=f"Unhandled provider exception: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

    def _execute_request(self, request: Request, timeout_seconds: float) -> Any:
        """Execute HTTP request with compatibility for stdlib and test executors.

        Args:
            request: Prepared HTTP request object.
            timeout_seconds: Request timeout in seconds.

        Returns:
            Any: Raw HTTP response object from the request executor.
        """
        if _supports_timeout_keyword(self.request_executor):
            return self.request_executor(request, timeout=timeout_seconds)
        return self.request_executor(request, timeout_seconds)

    def _build_request(self, *, prompt: str, settings: ProviderSettings) -> Request:
        """Build authenticated OpenRouter HTTP request.

        Args:
            prompt: Prompt text payload.
            settings: Provider runtime settings.

        Returns:
            Request: Prepared HTTP request object.
        """
        payload = {
            "model": settings.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "max_tokens": settings.max_output_tokens,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return Request(
            url=f"{self.base_url}{_DEFAULT_OPENROUTER_CHAT_PATH}",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

    def _handle_http_response(self, *, raw_body: str, http_status: int, latency_ms: float) -> ProviderResult:
        """Handle non-exception HTTP response path.

        Args:
            raw_body: Raw HTTP response body.
            http_status: HTTP status code.
            latency_ms: Request latency in milliseconds.

        Returns:
            ProviderResult: Normalized provider result.
        """
        payload = self._parse_json_payload(raw_body)
        if payload is None:
            return ProviderResult.failure(
                status="provider_error",
                error="Invalid JSON response from OpenRouter.",
                raw={"raw_body": raw_body},
                latency_ms=latency_ms,
                provider_http_status=http_status,
            )

        if http_status >= 400:
            status = self._classify_http_status(http_status)
            message = self._extract_error_message(payload, fallback=raw_body)
            return ProviderResult.failure(
                status=status,
                error=message,
                raw=payload,
                latency_ms=latency_ms,
                provider_http_status=http_status,
            )

        text = self._extract_text(payload)
        if text is None:
            return ProviderResult.failure(
                status="provider_error",
                error="OpenRouter response does not contain model output text.",
                raw=payload,
                latency_ms=latency_ms,
                provider_http_status=http_status,
            )

        usage = self._extract_usage(payload)
        finish_reason = self._extract_finish_reason(payload)
        return ProviderResult.ok(
            text=text,
            usage=usage,
            raw=payload,
            latency_ms=latency_ms,
            provider_http_status=http_status,
            provider_finish_reason=finish_reason,
        )

    def _handle_http_error(self, error: HTTPError, *, latency_ms: float) -> ProviderResult:
        """Handle HTTPError exceptions from urllib.

        Args:
            error: Raised HTTP error.
            latency_ms: Request latency in milliseconds.

        Returns:
            ProviderResult: Normalized failure result.
        """
        try:
            body = error.read().decode("utf-8", errors="replace")
        except Exception:  # pragma: no cover - best effort path
            body = ""

        payload = self._parse_json_payload(body)
        message = self._extract_error_message(payload, fallback=body or str(error))
        return ProviderResult.failure(
            status=self._classify_http_status(error.code),
            error=message,
            raw=payload if payload is not None else {"raw_body": body},
            latency_ms=latency_ms,
            provider_http_status=error.code,
        )

    @staticmethod
    def _classify_http_status(code: int) -> str:
        """Map HTTP status code to normalized provider status.

        Args:
            code: HTTP status code.

        Returns:
            str: Normalized status label.
        """
        if code == 429:
            return "rate_limited"
        if 500 <= code <= 599:
            return "server_error"
        return "provider_error"

    @staticmethod
    def _parse_json_payload(raw_body: str) -> dict[str, Any] | None:
        """Parse JSON response payload safely.

        Args:
            raw_body: Raw response body text.

        Returns:
            dict[str, Any] | None: Parsed JSON object or ``None``.
        """
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError:
            return None
        if isinstance(payload, dict):
            return payload
        return None

    @staticmethod
    def _extract_error_message(payload: Mapping[str, Any] | None, *, fallback: str) -> str:
        """Extract normalized error message from payload.

        Args:
            payload: Parsed JSON payload if available.
            fallback: Fallback error text.

        Returns:
            str: Extracted or fallback error message.
        """
        if payload is None:
            return fallback or "OpenRouter request failed."
        error_payload = payload.get("error")
        if isinstance(error_payload, dict):
            message = error_payload.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        if isinstance(error_payload, str) and error_payload.strip():
            return error_payload.strip()
        return fallback or "OpenRouter request failed."

    @staticmethod
    def _extract_text(payload: Mapping[str, Any]) -> str | None:
        """Extract model text from OpenRouter response payload.

        Args:
            payload: Parsed JSON payload.

        Returns:
            str | None: Extracted text or ``None`` if missing.
        """
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            return None

        message = first_choice.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                stripped = content.strip()
                return stripped if stripped else None
            if isinstance(content, list):
                text_parts: list[str] = []
                for chunk in content:
                    if not isinstance(chunk, dict):
                        continue
                    text_value = chunk.get("text")
                    if isinstance(text_value, str) and text_value.strip():
                        text_parts.append(text_value.strip())
                if text_parts:
                    return "\n".join(text_parts)

        text_field = first_choice.get("text")
        if isinstance(text_field, str):
            stripped = text_field.strip()
            return stripped if stripped else None
        return None

    @staticmethod
    def _extract_finish_reason(payload: Mapping[str, Any]) -> str | None:
        """Extract provider-native finish reason from the first choice."""
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            return None
        for key in ("finish_reason", "native_finish_reason", "reason"):
            value = first_choice.get(key)
            if isinstance(value, str):
                stripped = value.strip()
                if stripped:
                    return stripped
        return None

    @staticmethod
    def _extract_usage(payload: Mapping[str, Any]) -> UsageStats | None:
        """Extract usage statistics from OpenRouter payload.

        Args:
            payload: Parsed JSON payload.

        Returns:
            UsageStats | None: Parsed usage stats or ``None``.
        """
        usage_payload = payload.get("usage")
        if not isinstance(usage_payload, dict):
            return None
        return UsageStats(
            input_tokens=_to_non_negative_int(usage_payload.get("prompt_tokens")),
            output_tokens=_to_non_negative_int(usage_payload.get("completion_tokens")),
            total_tokens=_to_non_negative_int(usage_payload.get("total_tokens")),
            estimated=False,
            cost_usd=_to_non_negative_float(usage_payload.get("cost")),
        )


def _to_non_negative_int(value: Any) -> int | None:
    """Convert value to non-negative integer when possible.

    Args:
        value: Raw value.

    Returns:
        int | None: Parsed non-negative integer or ``None``.
    """
    if isinstance(value, bool):
        return None
    try:
        int_value = int(value)
    except (TypeError, ValueError):
        return None
    return int_value if int_value >= 0 else None


def _supports_timeout_keyword(executor: Callable[..., Any]) -> bool:
    """Return whether executor accepts ``timeout`` as a keyword argument."""
    try:
        signature = inspect.signature(executor)
    except (TypeError, ValueError):
        return False

    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True

    timeout_param = signature.parameters.get("timeout")
    if timeout_param is None:
        return False
    return timeout_param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _to_non_negative_float(value: Any) -> float | None:
    """Convert value to non-negative float when possible.

    Args:
        value: Raw value.

    Returns:
        float | None: Parsed non-negative float or ``None``.
    """
    if isinstance(value, bool):
        return None
    try:
        float_value = float(value)
    except (TypeError, ValueError):
        return None
    return float_value if float_value >= 0.0 else None
