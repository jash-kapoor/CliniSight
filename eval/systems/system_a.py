"""System A: Full CliniSight End-to-End Pipeline wrapper."""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SERVER_DIR = Path(__file__).resolve().parent.parent.parent / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from eval.cache import ResponseCache
from eval.generators.generate_dataset import check_data_guard
from modules.lab_indexer import index_lab_report
from modules.lab_parser import (
    disambiguate_canonical_name,
    normalize_unit,
    parse_lab_report_inputs,
    parse_numeric_value,
    parse_reference_range,
    recompute_flag,
)
from modules.query_handlers import handle_chat_query


class SystemAPipeline:
    """Evaluates the full CliniSight production pipeline (Vision + RapidOCR + Auditing + Deterministic Normalization)."""

    def __init__(self, cache: Optional[ResponseCache] = None):
        self.name = "System A: CliniSight Pipeline"
        self.label = "CliniSight Pipeline"
        self.cache = cache or ResponseCache()

    def run_t1_extraction(
        self,
        document_path: Path,
        run_number: int = 1,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any]]:
        """Executes full Stage A-D pipeline on document."""
        check_data_guard(document_path)
        doc_id = document_path.stem
        prompt_key = "clinisight_pipeline_v1"

        cached = self.cache.get(
            model="clinisight-pipeline",
            task="T1",
            document_id=doc_id,
            prompt=prompt_key,
            run_number=run_number,
        )
        if cached:
            payload = json.loads(cached["response_text"])
            return payload["extracted_rows"], cached["latency_seconds"], payload["metadata"]

        report_id = f"eval_{uuid.uuid4().hex[:8]}"

        start_time = time.time()
        inputs = [(document_path, document_path.name)]

        report_data, summary = parse_lab_report_inputs(
            inputs=inputs,
            report_id=report_id,
            original_filename=document_path.name,
        )
        elapsed = time.time() - start_time

        extracted_rows: List[Dict[str, Any]] = []
        for t in report_data.tests:
            extracted_rows.append({
                "test_name": t.test_name or t.canonical_name,
                "canonical_name": t.canonical_name,
                "value": t.result_value_numeric if t.result_value_numeric is not None else t.result_text,
                "unit": t.unit,
                "reference_range": t.reference_text or f"{t.reference_low} - {t.reference_high}",
                "flag": t.flag,
                "confidence": t.confidence,
                "needs_review": t.needs_review,
            })

        metadata = {
            "report_id": report_id,
            "overall_coverage_pct": report_data.overall_coverage_pct,
            "quality_warnings": report_data.quality_warnings,
            "ocr_verified_count": sum(1 for t in report_data.tests if getattr(t, "verified_by_ocr", False)),
        }

        self.cache.put(
            model="clinisight-pipeline",
            task="T1",
            document_id=doc_id,
            prompt=prompt_key,
            run_number=run_number,
            response_text=json.dumps({"extracted_rows": extracted_rows, "metadata": metadata}),
            latency_seconds=elapsed,
        )

        return extracted_rows, elapsed, metadata

    def run_t2_flagging(
        self,
        test_name: str,
        value: Any,
        unit: Optional[str] = None,
        reference_range: Optional[str] = None,
        canonical_name: Optional[str] = None,
        case_id: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[str, float]:
        """Executes CliniSight deterministic Python flagging rule."""
        start_time = time.time()
        c_name = canonical_name or disambiguate_canonical_name(test_name, unit=unit)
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
        elapsed = time.time() - start_time
        # Normalize "critical" to "high" or "low" for binary comparison if needed
        clean_flag = flag.lower()
        if clean_flag == "critical":
            clean_flag = "high" if (ref_high is not None and num_val is not None and num_val > ref_high) else "low"

        return clean_flag, elapsed

    def run_t3_qa(
        self,
        question: str,
        document_json: Dict[str, Any],
        session_id: Optional[str] = None,
        q_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], float]:
        """Indexes report and queries grounded clinical chat assistant."""
        from modules.lab_parser import LabReportData, PatientInfo, TestResult

        doc_id = q_id or document_json.get("id", "qa_doc")
        cached = self.cache.get(
            model="clinisight-pipeline",
            task="T3",
            document_id=doc_id,
            prompt=question,
            run_number=1,
        )
        if cached:
            return json.loads(cached["response_text"]), cached["latency_seconds"]

        start_time = time.time()
        report_id = f"eval_qa_{uuid.uuid4().hex[:8]}"
        sess_id = session_id or f"sess_{uuid.uuid4().hex[:6]}"

        # Build LabReportData from ground truth answer key for grounded QA
        tests: List[TestResult] = []
        for t in document_json.get("tests", []):
            num_val = parse_numeric_value(t.get("value"))
            tests.append(
                TestResult(
                    test_name=t["test_name"],
                    canonical_name=t.get("canonical_name", t["test_name"]),
                    result_value_numeric=num_val,
                    result_text=str(t["value"]) if num_val is None else None,
                    unit=t.get("unit"),
                    reference_low=t.get("reference_low"),
                    reference_high=t.get("reference_high"),
                    reference_text=t.get("reference_text"),
                    flag=t.get("correct_flag", "normal"),
                    page_number=1,
                    verified_by_user=True,
                )
            )

        p_info = document_json.get("patient", {})
        patient = PatientInfo(
            name=p_info.get("name", "Evaluation Patient"),
            age=p_info.get("age", 40),
            sex=p_info.get("gender", "Female"),
            report_date=p_info.get("date", "2026-01-01"),
            lab_name=document_json.get("laboratory", "Clinical Lab"),
        )

        report_data = LabReportData(
            report_id=report_id,
            filename=f"{doc_id}.pdf",
            patient=patient,
            tests=tests,
            page_count=1,
            status="confirmed",
            verified_by_user=True,
        )

        # Index in vector store
        index_lab_report(report_data)

        # Query chat
        result = handle_chat_query(
            question=question,
            report_id=report_id,
            session_id=sess_id,
        )
        elapsed = time.time() - start_time
        self.cache.put(
            model="clinisight-pipeline",
            task="T3",
            document_id=doc_id,
            prompt=question,
            run_number=1,
            response_text=json.dumps(result),
            latency_seconds=elapsed,
        )
        return result, elapsed
