"""System C: Plain LLM with CliniSight Deterministic Post-Processing Layer.

Tests each plain LLM with CliniSight's Python normalization, unit parsing,
and deterministic flag recalculation applied to the raw extracted values.
Isolates the exact lift provided by the rule-based verification layer on top of any model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SERVER_DIR = Path(__file__).resolve().parent.parent.parent / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from eval.systems.system_b import SystemBPlainLLM
from modules.lab_parser import (
    disambiguate_canonical_name,
    normalize_unit,
    parse_numeric_value,
    parse_reference_range,
    recompute_flag,
)


class SystemCPlainPlusDeterministic:
    """Plain LLM extraction + CliniSight deterministic Python post-processor."""

    def __init__(self, system_b: SystemBPlainLLM):
        self.system_b = system_b
        self.provider = system_b.provider
        self.name = f"System C: {system_b.provider.label} + Rule-Based Flagger"
        self.label = f"{system_b.provider.label} + CliniSight Rules"

    def run_t1_extraction(
        self,
        document_path: Path,
        run_number: int = 1,
        temperature: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any]]:
        """Takes System B raw extracted rows and applies deterministic normalization and flagging."""
        raw_rows, latency, meta = self.system_b.run_t1_extraction(
            document_path=document_path,
            run_number=run_number,
            temperature=temperature,
        )

        adjusted_rows: List[Dict[str, Any]] = []
        for row in raw_rows:
            raw_name = str(row.get("test_name", "") or "")
            raw_val = row.get("value")
            raw_unit = row.get("unit")
            raw_ref = str(row.get("reference_range", "") or "")

            c_name = disambiguate_canonical_name(raw_name, unit=raw_unit)
            norm_unit = normalize_unit(raw_unit)
            num_val = parse_numeric_value(raw_val)
            ref_low, ref_high = parse_reference_range(raw_ref)
            result_text = str(raw_val) if num_val is None else None

            computed_flag = recompute_flag(
                value=num_val,
                low=ref_low,
                high=ref_high,
                canonical_name=c_name,
                unit=norm_unit,
                original_flag=str(row.get("flag", "unknown")),
                result_text=result_text,
                ref_text=raw_ref,
            )

            clean_flag = computed_flag.lower()
            if clean_flag == "critical":
                clean_flag = "high" if (ref_high is not None and num_val is not None and num_val > ref_high) else "low"

            adjusted_rows.append({
                "test_name": raw_name,
                "canonical_name": c_name,
                "value": num_val if num_val is not None else raw_val,
                "unit": norm_unit,
                "reference_range": raw_ref,
                "flag": clean_flag,
                "original_llm_flag": row.get("flag"),
            })

        return adjusted_rows, latency, meta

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
        """Applies CliniSight deterministic Python flagging directly to the given inputs."""
        c_name = disambiguate_canonical_name(test_name, unit=unit)
        norm_unit = normalize_unit(unit)
        num_val = parse_numeric_value(value)
        ref_low, ref_high = parse_reference_range(reference_range)
        result_text = str(value) if num_val is None else None

        flag = recompute_flag(
            value=num_val,
            low=ref_low,
            high=ref_high,
            canonical_name=c_name,
            unit=norm_unit,
            result_text=result_text,
            ref_text=reference_range,
        )
        clean_flag = flag.lower()
        if clean_flag == "critical":
            clean_flag = "high" if (ref_high is not None and num_val is not None and num_val > ref_high) else "low"

        return clean_flag, 0.001
