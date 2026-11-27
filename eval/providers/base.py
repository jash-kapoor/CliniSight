"""Base abstract interface for LLM providers in the evaluation harness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional


class ProviderResult:
    """Standardized result returned by LLM providers."""

    def __init__(
        self,
        text: str,
        latency_seconds: float,
        model_id: str,
        provider_name: str,
        token_usage: Optional[Dict[str, int]] = None,
        error: Optional[str] = None,
        is_cached: bool = False,
    ):
        self.text = text
        self.latency_seconds = latency_seconds
        self.model_id = model_id
        self.provider_name = provider_name
        self.token_usage = token_usage or {}
        self.error = error
        self.is_cached = is_cached

    @property
    def ok(self) -> bool:
        return self.error is None and len(self.text.strip()) > 0


class BaseLLMProvider(ABC):
    """Abstract class for LLM API providers."""

    def __init__(self, model_id: str, label: str, config: Dict[str, Any]):
        self.model_id = model_id
        self.label = label
        self.config = config

    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Returns (available: bool, reason: str)."""
        pass

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> ProviderResult:
        """Generates completion for a text prompt."""
        pass

    @abstractmethod
    def extract_from_document(
        self,
        document_path: Path,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> ProviderResult:
        """Sends document image or PDF directly to the multimodal model with a prompt."""
        pass
