"""Step 1 persistence tests: report state restoration, TTL cleanup, and client query-param routing."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = PROJECT_ROOT / "server"
for p in (str(PROJECT_ROOT), str(SERVER_DIR)):
    while p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SERVER_DIR))

from client.utils.routing import EXPIRED_REPORT_NOTICE, resolve_route_from_state
from modules.insights import ReportInsightSummary
from modules.lab_parser import (
    LabReportData,
    PatientInfo,
    TestResult,
    build_report_summary,
    save_parsed_report,
)


def _make_sample_report(
    report_id: str,
    status: str = "pending_verification",
    verified: bool = False,
    created_at: str | None = None,
    last_accessed_at: str | None = None,
) -> LabReportData:
    tests = [
        TestResult(
            test_name="Hemoglobin",
            canonical_name="Hemoglobin",
            category="Hematology",
            result_value_numeric=13.8,
            unit="g/dL",
            reference_low=13.0,
            reference_high=17.0,
            reference_text="13.0 - 17.0",
            flag="normal",
            page_number=1,
            confidence="high",
            needs_review=False,
            verified_by_user=verified,
        )
    ]
    rep = LabReportData(
        report_id=report_id,
        filename="synthetic_cbc.pdf",
        patient=PatientInfo(name="Jane Doe", age=34, sex="Female", report_date="2026-01-15"),
        tests=tests,
        status=status,
        verified_by_user=verified,
        created_at=created_at,
        last_accessed_at=last_accessed_at,
    )
    rep.summary = build_report_summary(rep)
    return rep


class TestBackendReportPersistenceStep1(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.parsed_dir = self.base / "parsed_reports"
        self.upload_dir = self.base / "uploaded_docs"
        self.pages_dir = self.upload_dir / "report_pages"
        self.parsed_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.pages_dir.mkdir(parents=True, exist_ok=True)

        self.patches = [
            patch("modules.lab_parser.PARSED_REPORTS_DIR", self.parsed_dir),
            patch("modules.lab_indexer.PARSED_REPORTS_DIR", self.parsed_dir),
            patch("modules.lab_indexer.UPLOAD_DIR", self.upload_dir),
            patch("modules.lab_indexer.REPORT_PAGES_DIR", self.pages_dir),
            patch("modules.lab_indexer.delete_report_vectors", return_value=True),
            patch("modules.insights.PARSED_REPORTS_DIR", self.parsed_dir),
            patch("routes.upload_report.PARSED_REPORTS_DIR", self.parsed_dir),
        ]
        for p in self.patches:
            p.start()

        from main import app
        self.client = TestClient(app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmpdir.cleanup()

    def test_state_endpoint_for_each_status_and_lazy_insights(self):
        # 1. pending_verification
        r_pend = _make_sample_report("tok_pending_1234", status="pending_verification", verified=False)
        save_parsed_report(r_pend)
        resp = self.client.get("/report/tok_pending_1234/state")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "pending_verification")
        self.assertFalse(body["verified_by_user"])
        self.assertIsNone(body["insights"])
        self.assertEqual(body["summary"]["total_tests"], 1)

        # 2. incomplete
        r_inc = _make_sample_report("tok_incomplete_1234", status="incomplete", verified=False)
        save_parsed_report(r_inc)
        resp = self.client.get("/report/tok_incomplete_1234/state")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "incomplete")
        self.assertIsNone(resp.json()["insights"])

        # 3. confirmed -> generates insights lazily if missing
        r_conf = _make_sample_report("tok_confirmed_1234", status="confirmed", verified=True)
        save_parsed_report(r_conf)
        diet_stub = {
            "foods_to_prefer": [],
            "foods_to_limit": [],
            "indian_diet_recommendations": [],
            "sample_meal_plan": {},
        }
        fake_insights = ReportInsightSummary(
            report_id="tok_confirmed_1234",
            overview="Your synthetic hemoglobin result is within the normal range.",
            patient_name="Jane Doe",
            total_tests=1,
            normal_count=1,
            abnormal_count=0,
            priority_findings=[],
            precautions=[],
            diet_guidance=diet_stub,
            questions_to_ask_doctor=[],
        )
        with patch("routes.upload_report.generate_report_insights", return_value=fake_insights) as mock_gen:
            resp = self.client.get("/report/tok_confirmed_1234/state")
            self.assertEqual(resp.status_code, 200)
            mock_gen.assert_called_once_with("tok_confirmed_1234")
            body = resp.json()
            self.assertEqual(body["status"], "confirmed")
            self.assertTrue(body["verified_by_user"])
            self.assertEqual(body["insights"]["overview"], fake_insights.overview)

    def test_state_endpoint_404_for_unknown_and_expired_ids(self):
        # Unknown
        resp_unk = self.client.get("/report/does_not_exist_xyz/state")
        self.assertEqual(resp_unk.status_code, 404)

        # Expired
        old_time = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
        r_exp = _make_sample_report(
            "tok_expired_1234",
            status="confirmed",
            verified=True,
            created_at=old_time,
            last_accessed_at=old_time,
        )
        # Write directly without touching last_accessed_at
        (self.parsed_dir / "tok_expired_1234.json").write_text(
            json.dumps(r_exp.model_dump()), encoding="utf-8"
        )
        resp_exp = self.client.get("/report/tok_expired_1234/state")
        self.assertEqual(resp_exp.status_code, 404)

    def test_old_short_ids_without_timestamps_still_work(self):
        # Legacy JSON without created_at / last_accessed_at written recently
        legacy_payload = _make_sample_report("abc123def456", status="confirmed", verified=True).model_dump()
        legacy_payload.pop("created_at", None)
        legacy_payload.pop("last_accessed_at", None)
        (self.parsed_dir / "abc123def456.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

        fake_insights = ReportInsightSummary(
            report_id="abc123def456",
            overview="Legacy OK.",
            total_tests=1,
            normal_count=1,
            abnormal_count=0,
            priority_findings=[],
            precautions=[],
            diet_guidance={
                "foods_to_prefer": [],
                "foods_to_limit": [],
                "indian_diet_recommendations": [],
                "sample_meal_plan": {},
            },
            questions_to_ask_doctor=[],
        )
        with patch("routes.upload_report.generate_report_insights", return_value=fake_insights):
            resp = self.client.get("/report/abc123def456/state")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["report_id"], "abc123def456")

    def test_ttl_cleanup_deletes_all_artifacts(self):
        from modules.lab_indexer import cleanup_expired_reports

        old_time = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
        r_old = _make_sample_report("expired_id", created_at=old_time, last_accessed_at=old_time)
        (self.parsed_dir / "expired_id.json").write_text(json.dumps(r_old.model_dump()), encoding="utf-8")
        (self.parsed_dir / "expired_id_insights.json").write_text("{}", encoding="utf-8")
        (self.upload_dir / "expired_id_p1.pdf").write_bytes(b"%PDF-1.4")
        (self.pages_dir / "expired_id").mkdir(parents=True, exist_ok=True)
        (self.pages_dir / "expired_id" / "page_1.png").write_bytes(b"png")

        r_fresh = _make_sample_report("fresh_id")
        save_parsed_report(r_fresh)

        removed = cleanup_expired_reports(ttl_hours=24)
        self.assertEqual(removed, 1)
        self.assertFalse((self.parsed_dir / "expired_id.json").exists())
        self.assertFalse((self.parsed_dir / "expired_id_insights.json").exists())
        self.assertFalse((self.upload_dir / "expired_id_p1.pdf").exists())
        self.assertFalse((self.pages_dir / "expired_id").exists())
        self.assertTrue((self.parsed_dir / "fresh_id.json").exists())


class TestClientQueryParamRouting(unittest.TestCase):
    def test_no_params(self):
        route = resolve_route_from_state({}, has_session_report=False)
        self.assertEqual(route["action"], "empty")
        self.assertIsNone(route["report_id"])

    def test_report_only_pending_and_confirmed(self):
        r_verify = resolve_route_from_state(
            {"report": "tok_123"},
            has_session_report=False,
            fetched_state={"status": "pending_verification", "verified_by_user": False},
            fetch_ok=True,
        )
        self.assertEqual(r_verify["action"], "verify")
        self.assertIsNone(r_verify["section"])

        r_conf = resolve_route_from_state(
            {"report": "tok_123"},
            has_session_report=False,
            fetched_state={"status": "confirmed", "verified_by_user": True},
            fetch_ok=True,
        )
        self.assertEqual(r_conf["action"], "dashboard")
        self.assertEqual(r_conf["section"], "Overview")

    def test_report_and_section(self):
        r_valid = resolve_route_from_state(
            {"report": "tok_123", "section": "Diet and lifestyle"},
            has_session_report=False,
            fetched_state={"status": "confirmed", "verified_by_user": True},
            fetch_ok=True,
        )
        self.assertEqual(r_valid["action"], "dashboard")
        self.assertEqual(r_valid["section"], "Diet and lifestyle")

        r_invalid = resolve_route_from_state(
            {"report": "tok_123", "section": "Nonexistent"},
            has_session_report=False,
            fetched_state={"status": "confirmed", "verified_by_user": True},
            fetch_ok=True,
        )
        self.assertEqual(r_invalid["section"], "Overview")

    def test_expired_report_clears_and_shows_notice(self):
        r_exp = resolve_route_from_state(
            {"report": "old_tok", "section": "Ask questions"},
            has_session_report=False,
            fetched_state=None,
            fetch_ok=False,
            not_found=True,
        )
        self.assertEqual(r_exp["action"], "expired_clear")
        self.assertIsNone(r_exp["report_id"])
        self.assertEqual(r_exp["notice"], EXPIRED_REPORT_NOTICE)


if __name__ == "__main__":
    unittest.main()
