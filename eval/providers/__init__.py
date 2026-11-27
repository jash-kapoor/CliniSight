"""Provider registry and factory for evaluation harness."""

from __future__ import annotations

from typing import Any, Dict

from eval.providers.anthropic_provider import AnthropicProvider
from eval.providers.base import BaseLLMProvider
from eval.providers.gemini import GeminiProvider
from eval.providers.openai_provider import OpenAIProvider


def get_provider(provider_type: str, model_id: str, label: str, config: Dict[str, Any]) -> BaseLLMProvider:
    """Factory to instantiate provider implementation."""
    p = provider_type.lower()
    if p == "gemini":
        return GeminiProvider(model_id=model_id, label=label, config=config)
    elif p == "openai":
        return OpenAIProvider(model_id=model_id, label=label, config=config)
    elif p == "anthropic":
        return AnthropicProvider(model_id=model_id, label=label, config=config)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")
