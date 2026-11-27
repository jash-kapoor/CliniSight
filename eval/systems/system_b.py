"""System B: Plain Direct LLM wrapper."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eval.cache import ResponseCache
from eval.generators.generate_dataset import check_data_guard
from eval.providers.base import BaseLLMProvider

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def clean_json_markdown(text: str) -> str:
    """Strips markdown code fences (```json ... ```) to extract raw JSON."""
    cleaned = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


class SystemBPlainLLM:
    """Evaluates a raw LLM called directly with fixed prompts and no pipeline logic."""

    def __init__(self, provider: BaseLLMProvider, cache: Optional[ResponseCache] = None):
        self.provider = provider
        self.cache = cache or ResponseCache()
        self.name = f"System B: Plain {provider.label}"
        self.label = f"Plain {provider.label}"

        with open(PROMPTS_DIR / "t1_extraction.txt", "r", encoding="utf-8") as f:
            self.t1_prompt = f.read().strip()

        with open(PROMPTS_DIR / "t2_flagging.txt", "r", encoding="utf-8") as f:
            self.t2_prompt_template = f.read().strip()

        with open(PROMPTS_DIR / "t3_system_prompt.txt", "r", encoding="utf-8") as f:
            self.t3_system_prompt = f.read().strip()

        with open(PROMPTS_DIR / "t3_user_prompt.txt", "r", encoding="utf-8") as f:
            self.t3_user_template = f.read().strip()

    def run_t1_extraction(
        self,
        document_path: Path,
        run_number: int = 1,
        temperature: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any]]:
        """Multimodal direct extraction from document."""
        check_data_guard(document_path)
        doc_id = document_path.stem

        # Check cache
        cached = self.cache.get(
            model=self.provider.model_id,
            task="T1",
            document_id=doc_id,
            prompt=self.t1_prompt,
            run_number=run_number,
        )

        if cached:
            raw_text = cached["response_text"]
            latency = cached["latency_seconds"]
            tokens = cached.get("token_usage", {})
            error = cached.get("error")
        else:
            res = self.provider.extract_from_document(
                document_path=document_path,
                prompt=self.t1_prompt,
                temperature=temperature,
            )
            raw_text = res.text
            latency = res.latency_seconds
            tokens = res.token_usage
            error = res.error
            self.cache.put(
                model=self.provider.model_id,
                task="T1",
                document_id=doc_id,
                prompt=self.t1_prompt,
                run_number=run_number,
                response_text=raw_text,
                latency_seconds=latency,
                token_usage=tokens,
                error=error,
            )

        extracted_rows: List[Dict[str, Any]] = []
        json_valid = False
        parse_error = error

        if raw_text:
            cleaned = clean_json_markdown(raw_text)
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, list):
                    extracted_rows = parsed
                    json_valid = True
                elif isinstance(parsed, dict):
                    # In case LLM returns {"tests": [...]}
                    for k in ["tests", "results", "test_results", "data"]:
                        if k in parsed and isinstance(parsed[k], list):
                            extracted_rows = parsed[k]
                            json_valid = True
                            break
                    if not json_valid:
                        extracted_rows = [parsed]
                        json_valid = True
            except Exception as e:
                parse_error = f"JSONDecodeError: {str(e)}"

        metadata = {
            "json_valid": json_valid,
            "raw_text_length": len(raw_text),
            "parse_error": parse_error,
            "token_usage": tokens,
        }

        return extracted_rows, latency, metadata

    def run_t2_flagging(
        self,
        case_id: str,
        test_name: str,
        value: Any,
        unit: Optional[str],
        reference_range: Optional[str],
        run_number: int = 1,
        temperature: float = 0.0,
    ) -> Tuple[str, float]:
        """Direct LLM zero-shot flagging."""
        prompt = self.t2_prompt_template.format(
            test_name=test_name,
            value=value,
            unit=unit or "N/A",
            reference_range=reference_range or "N/A",
        )

        cached = self.cache.get(
            model=self.provider.model_id,
            task="T2",
            document_id=case_id,
            prompt=prompt,
            run_number=run_number,
        )

        if cached:
            raw_text = cached["response_text"]
            latency = cached["latency_seconds"]
        else:
            res = self.provider.generate_text(prompt=prompt, temperature=temperature)
            raw_text = res.text
            latency = res.latency_seconds
            self.cache.put(
                model=self.provider.model_id,
                task="T2",
                document_id=case_id,
                prompt=prompt,
                run_number=run_number,
                response_text=raw_text,
                latency_seconds=latency,
                token_usage=res.token_usage,
                error=res.error,
            )

        # Parse one word flag
        cleaned = raw_text.strip().lower()
        if "low" in cleaned and "high" not in cleaned:
            flag = "low"
        elif "high" in cleaned and "low" not in cleaned:
            flag = "high"
        elif "normal" in cleaned:
            flag = "normal"
        else:
            # Fallback regex word search
            words = re.findall(r"\b(low|high|normal)\b", cleaned)
            flag = words[0] if words else "unknown"

        return flag, latency

    def run_t3_qa(
        self,
        q_id: str,
        question: str,
        context_text: str,
        run_number: int = 1,
        temperature: float = 0.0,
    ) -> Tuple[Dict[str, Any], float]:
        """Direct LLM Grounded QA given answer-key context text."""
        prompt = self.t3_user_template.format(context=context_text, question=question)

        cached = self.cache.get(
            model=self.provider.model_id,
            task="T3",
            document_id=q_id,
            prompt=prompt,
            run_number=run_number,
        )

        if cached:
            raw_text = cached["response_text"]
            latency = cached["latency_seconds"]
            tokens = cached.get("token_usage", {})
        else:
            res = self.provider.generate_text(
                prompt=prompt,
                system_instruction=self.t3_system_prompt,
                temperature=temperature,
            )
            raw_text = res.text
            latency = res.latency_seconds
            tokens = res.token_usage
            self.cache.put(
                model=self.provider.model_id,
                task="T3",
                document_id=q_id,
                prompt=prompt,
                run_number=run_number,
                response_text=raw_text,
                latency_seconds=latency,
                token_usage=tokens,
                error=res.error,
            )

        result = {
            "answer": raw_text,
            "sources": [],  # Plain LLM does not produce structured vector citations
            "token_usage": tokens,
        }
        return result, latency
