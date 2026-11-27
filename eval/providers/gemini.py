"""Google Gemini LLM provider implementation for the evaluation harness."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
import pypdfium2 as pdfium
from PIL import Image

from eval.providers.base import BaseLLMProvider, ProviderResult


class GeminiProvider(BaseLLMProvider):
    """Integrates Gemini models using google-generativeai."""

    def __init__(self, model_id: str, label: str, config: Dict[str, Any]):
        super().__init__(model_id, label, config)
        self.api_key = os.getenv("GOOGLE_API_KEY", "")
        self.rate_delay = float(config.get("rate_limit_delay_seconds", 1.2))
        self.max_retries = int(config.get("max_retries", 4))
        self.backoff_base = float(config.get("retry_backoff_base", 2.0))
        if self.api_key:
            genai.configure(api_key=self.api_key)

    def is_available(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "GOOGLE_API_KEY environment variable is not set."
        return True, "Ready"

    def _execute_with_retry(self, fn: Any, *args: Any, **kwargs: Any) -> Tuple[Any, float, Optional[str]]:
        """Executes a Gemini API call with exponential backoff and rate limit handling."""
        start_time = time.time()
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                time.sleep(self.rate_delay)
                res = fn(*args, **kwargs)
                elapsed = time.time() - start_time
                return res, elapsed, None
            except Exception as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    sleep_time = (self.backoff_base ** attempt) + (attempt * 0.5)
                    time.sleep(sleep_time)
                else:
                    break
        elapsed = time.time() - start_time
        return None, elapsed, last_error

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> ProviderResult:
        """Text-only prompt completion."""
        avail, reason = self.is_available()
        if not avail:
            return ProviderResult(
                text="",
                latency_seconds=0.0,
                model_id=self.model_id,
                provider_name="gemini",
                error=reason,
            )

        model_kwargs = {"model_name": self.model_id}
        if system_instruction:
            model_kwargs["system_instruction"] = system_instruction

        model = genai.GenerativeModel(**model_kwargs)
        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
        )

        def _call():
            return model.generate_content(prompt, generation_config=generation_config)

        resp, elapsed, err = self._execute_with_retry(_call)
        if err or not resp:
            return ProviderResult(
                text="",
                latency_seconds=elapsed,
                model_id=self.model_id,
                provider_name="gemini",
                error=err or "Empty response",
            )

        text = getattr(resp, "text", "") or ""
        tokens = {}
        if hasattr(resp, "usage_metadata") and resp.usage_metadata:
            tokens = {
                "prompt_tokens": getattr(resp.usage_metadata, "prompt_token_count", 0),
                "completion_tokens": getattr(resp.usage_metadata, "candidates_token_count", 0),
                "total_tokens": getattr(resp.usage_metadata, "total_token_count", 0),
            }

        return ProviderResult(
            text=text,
            latency_seconds=elapsed,
            model_id=self.model_id,
            provider_name="gemini",
            token_usage=tokens,
        )

    def extract_from_document(
        self,
        document_path: Path,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
    ) -> ProviderResult:
        """Sends document image directly to multimodal Gemini model."""
        avail, reason = self.is_available()
        if not avail:
            return ProviderResult(
                text="",
                latency_seconds=0.0,
                model_id=self.model_id,
                provider_name="gemini",
                error=reason,
            )

        # Convert document into PIL images
        pil_images: List[Image.Image] = []
        doc_ext = document_path.suffix.lower()

        if doc_ext == ".pdf":
            pdf = pdfium.PdfDocument(str(document_path))
            for page in pdf:
                bitmap = page.render(scale=2.0)  # ~150 DPI
                pil_images.append(bitmap.to_pil())
            pdf.close()
        elif doc_ext in {".png", ".jpg", ".jpeg"}:
            pil_images.append(Image.open(document_path))
        else:
            return ProviderResult(
                text="",
                latency_seconds=0.0,
                model_id=self.model_id,
                provider_name="gemini",
                error=f"Unsupported document format: {doc_ext}",
            )

        model_kwargs = {"model_name": self.model_id}
        if system_instruction:
            model_kwargs["system_instruction"] = system_instruction

        model = genai.GenerativeModel(**model_kwargs)
        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
        )

        content_parts = list(pil_images) + [prompt]

        def _call():
            return model.generate_content(content_parts, generation_config=generation_config)

        resp, elapsed, err = self._execute_with_retry(_call)
        if err or not resp:
            return ProviderResult(
                text="",
                latency_seconds=elapsed,
                model_id=self.model_id,
                provider_name="gemini",
                error=err or "Empty response",
            )

        text = getattr(resp, "text", "") or ""
        tokens = {}
        if hasattr(resp, "usage_metadata") and resp.usage_metadata:
            tokens = {
                "prompt_tokens": getattr(resp.usage_metadata, "prompt_token_count", 0),
                "completion_tokens": getattr(resp.usage_metadata, "candidates_token_count", 0),
                "total_tokens": getattr(resp.usage_metadata, "total_token_count", 0),
            }

        return ProviderResult(
            text=text,
            latency_seconds=elapsed,
            model_id=self.model_id,
            provider_name="gemini",
            token_usage=tokens,
        )
