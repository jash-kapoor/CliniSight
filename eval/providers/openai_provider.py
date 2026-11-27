"""OpenAI LLM provider template for evaluation harness."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from eval.providers.base import BaseLLMProvider, ProviderResult


class OpenAIProvider(BaseLLMProvider):
    """Integrates OpenAI models if OPENAI_API_KEY is available."""

    def __init__(self, model_id: str, label: str, config: Dict[str, Any]):
        super().__init__(model_id, label, config)
        self.api_key = os.getenv("OPENAI_API_KEY", "")

    def is_available(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "OPENAI_API_KEY environment variable is not set."
        try:
            import openai
            return True, "Ready"
        except ImportError:
            return False, "openai package is not installed."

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
                provider_name="openai",
                error=reason,
            )
        import time
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key)
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        start = time.time()
        try:
            resp = client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
            )
            elapsed = time.time() - start
            text = resp.choices[0].message.content or ""
            tokens = {
                "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
                "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
                "total_tokens": resp.usage.total_tokens if resp.usage else 0,
            }
            return ProviderResult(
                text=text,
                latency_seconds=elapsed,
                model_id=self.model_id,
                provider_name="openai",
                token_usage=tokens,
            )
        except Exception as exc:
            return ProviderResult(
                text="",
                latency_seconds=time.time() - start,
                model_id=self.model_id,
                provider_name="openai",
                error=str(exc),
            )

    def extract_from_document(
        self,
        document_path: Path,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> ProviderResult:
        # Multimodal extraction via base64 encoded image
        avail, reason = self.is_available()
        if not avail:
            return ProviderResult(
                text="",
                latency_seconds=0.0,
                model_id=self.model_id,
                provider_name="openai",
                error=reason,
            )
        import base64
        import time
        import pypdfium2 as pdfium
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        start = time.time()
        try:
            # Render first page as JPEG
            pdf = pdfium.PdfDocument(str(document_path))
            page = pdf[0]
            bitmap = page.render(scale=2.0)
            img = bitmap.to_pil()
            pdf.close()

            import io
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            b64_img = base64.b64encode(buffer.getvalue()).decode("utf-8")

            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                ],
            })
            resp = client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
            )
            elapsed = time.time() - start
            text = resp.choices[0].message.content or ""
            tokens = {
                "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
                "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
                "total_tokens": resp.usage.total_tokens if resp.usage else 0,
            }
            return ProviderResult(
                text=text,
                latency_seconds=elapsed,
                model_id=self.model_id,
                provider_name="openai",
                token_usage=tokens,
            )
        except Exception as exc:
            return ProviderResult(
                text="",
                latency_seconds=time.time() - start,
                model_id=self.model_id,
                provider_name="openai",
                error=str(exc),
            )
