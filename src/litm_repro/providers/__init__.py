"""Provider abstractions and concrete backends for inference."""

from litm_repro.providers.base import ProviderClient, ProviderResult, ProviderSettings, UsageStats
from litm_repro.providers.local_model import LocalModelClient
from litm_repro.providers.openrouter import OpenRouterClient

__all__ = [
    "LocalModelClient",
    "ProviderClient",
    "ProviderResult",
    "ProviderSettings",
    "UsageStats",
    "OpenRouterClient",
]
