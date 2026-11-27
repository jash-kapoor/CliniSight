"""Anthropic Claude LLM provider template for evaluation harness."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from eval.providers.base import BaseLLMProvider, ProviderResult


class AnthropicProvider(BaseLLMProvider):
    """Integrates Anthropic Claude models if ANTHROPIC_API_KEY is available."""

    def __init__(self, model_id: str, label: str, config: Dict[str, Any]):
        super().__init__(model_id, label, config)
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "")

    def is_available(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "ANTHROPIC_API_KEY environment variable is not set."
        try:
            import anthropic
            return True, "Ready"
        except ImportError:
            return False, "anthropic package is not installed."

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> ProviderResult:
        avail, reason = self.is_available()
        if not avail:
            return ProviderResult(
                text="",
                latency_seconds=0.0,
                model_id=self.model_id,
                provider_name="anthropic",
                error=reason,
            )
        import time
        from anthropic import Anthropic
        client = Anthropic(api_key=self.api_key)
        start = time.time()
        try:
            kwargs: Dict[str, Any] = {
                "model": self.model_id,
                "max_tokens": 2048,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
            }
            if system_instruction:
                kwargs["system"] = system_instruction
            resp = client.messages.create(**kwargs)
            elapsed = time.time() - start
            text = resp.content[0].text if resp.content else ""
            tokens = {
                "prompt_tokens": resp.usage.input_tokens if resp.usage else 0,
                "completion_tokens": resp.usage.output_tokens if resp.usage else 0,
                "total_tokens": (resp.usage.input_tokens + resp.usage.output_tokens) if resp.usage else 0,
            }
            return ProviderResult(
                text=text,
                latency_seconds=elapsed,
                model_id=self.model_id,
                provider_name="anthropic",
                token_usage=tokens,
            )
        except Exception as exc:
            return ProviderResult(
                text="",
                latency_seconds=time.time() - start,
                model_id=self.model_id,
                provider_name="anthropic",
                error=str(exc),
            )

    def extract_from_document(
        self,
        document_path: Path,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> ProviderResult:
        avail, reason = self.is_available()
        if not avail:
            return ProviderResult(
                text="",
                latency_seconds=0.0,
                model_id=self.model_id,
                provider_name="anthropic",
                error=reason,
            )
        import base64
        import time
        import pypdfium2 as pdfium
        from anthropic import Anthropic

        client = Anthropic(api_key=self.api_key)
        start = time.time()
        try:
            pdf = pdfium.PdfDocument(str(document_path))
            page = pdf[0]
            bitmap = page.render(scale=2.0)
            img = bitmap.to_pil()
            pdf.close()

            import io
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            b64_img = base64.b64encode(buffer.getvalue()).decode("utf-8")

            kwargs: Dict[str, Any] = {
                "model": self.model_id,
                "max_tokens": 2048,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": b64_img,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "temperature": temperature,
            }
            if system_instruction:
                kwargs["system"] = system_instruction

            resp = client.messages.create(**kwargs)
            elapsed = time.time() - start
            text = resp.content[0].text if resp.content else ""
            tokens = {
                "prompt_tokens": resp.usage.input_tokens if resp.usage else 0,
                "completion_tokens": resp.usage.output_tokens if resp.usage else 0,
                "total_tokens": (resp.usage.input_tokens + resp.usage.output_tokens) if resp.usage else 0,
            }
            return ProviderResult(
                text=text,
                latency_seconds=elapsed,
                model_id=self.model_id,
                provider_name="anthropic",
                token_usage=tokens,
            )
        except Exception as exc:
            return ProviderResult(
                text="",
                latency_seconds=time.time() - start,
                model_id=self.model_id,
                provider_name="anthropic",
                error=str(exc),
            )
