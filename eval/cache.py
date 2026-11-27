"""Persistent file cache for evaluation LLM calls.

Caches raw model responses keyed by (model, task, document, prompt_hash, run_number)
in eval/outputs/ to prevent repeated API consumption and ensure reproducibility.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def make_cache_key(
    model: str,
    task: str,
    document_id: str,
    prompt: str,
    run_number: int = 1,
) -> str:
    """Computes a deterministic hash for an evaluation call."""
    prompt_hash = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]
    key_raw = f"{model}:{task}:{document_id}:{prompt_hash}:{run_number}"
    return hashlib.sha256(key_raw.encode("utf-8")).hexdigest()


class ResponseCache:
    """Manages reading and writing raw LLM outputs to disk."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or OUTPUTS_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(
        self,
        model: str,
        task: str,
        document_id: str,
        prompt: str,
        run_number: int = 1,
    ) -> Optional[Dict[str, Any]]:
        """Retrieves cached response dict if it exists."""
        key = make_cache_key(model, task, document_id, prompt, run_number)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def put(
        self,
        model: str,
        task: str,
        document_id: str,
        prompt: str,
        run_number: int,
        response_text: str,
        latency_seconds: float,
        token_usage: Optional[Dict[str, int]] = None,
        error: Optional[str] = None,
        raw_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Writes response record to cache."""
        key = make_cache_key(model, task, document_id, prompt, run_number)
        path = self.cache_dir / f"{key}.json"
        record = {
            "cache_key": key,
            "model": model,
            "task": task,
            "document_id": document_id,
            "run_number": run_number,
            "prompt_length": len(prompt),
            "response_text": response_text,
            "latency_seconds": round(latency_seconds, 3),
            "token_usage": token_usage or {},
            "error": error,
            "raw_metadata": raw_metadata or {},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        return path
