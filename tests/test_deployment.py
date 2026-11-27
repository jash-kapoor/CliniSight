"""Deployment tests: /health, X-API-Key auth, rate limiting, CORS, magic-byte check, image fetch, config loading."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = PROJECT_ROOT / "server"
for p in (str(PROJECT_ROOT), str(SERVER_DIR)):
    while p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SERVER_DIR))

from client.config import get_api_shared_secret, get_backend_url, is_demo_mode
from client.utils.api import get_report_page_image_bytes_api
from middlewares.rate_limiter import question_rate_limiter, upload_rate_limiter
from modules.settings import parse_allowed_origins


class TestDeploymentBackendAndClient(unittest.TestCase):
    def setUp(self):
        upload_rate_limiter.reset()
        question_rate_limiter.reset()
        from main import app

        self.client = TestClient(app)

    def tearDown(self):
        upload_rate_limiter.reset()
        question_rate_limiter.reset()

    def test_health_works_without_api_key(self):
        with patch("modules.settings.API_SHARED_SECRET", "super-secret-key"):
            resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_protected_endpoints_require_api_key(self):
        with patch("modules.settings.API_SHARED_SECRET", "super-secret-key"):
            # Missing key -> 401
            self.assertEqual(self.client.get("/chat/history/sess_1").status_code, 401)
            self.assertEqual(
                self.client.get("/chat/history/sess_1", headers={"X-API-Key": "wrong"}).status_code,
                401,
            )
            self.assertEqual(self.client.get("/report/missing_id/state").status_code, 401)

            # Valid key -> succeeds (or 404 for nonexistent report, not 401)
            ok_chat = self.client.get(
                "/chat/history/sess_1", headers={"X-API-Key": "super-secret-key"}
            )
            self.assertEqual(ok_chat.status_code, 200)

            with tempfile.TemporaryDirectory() as tmp:
                with patch("modules.lab_parser.PARSED_REPORTS_DIR", Path(tmp)):
                    ok_state = self.client.get(
                        "/report/missing_id/state",
                        headers={"X-API-Key": "super-secret-key"},
                    )
                    self.assertEqual(ok_state.status_code, 404)

    def test_rate_limiting_uploads_and_questions(self):
        with patch("modules.settings.API_SHARED_SECRET", ""), \
             patch("modules.settings.RATE_LIMIT_UPLOADS_PER_HOUR", 2), \
             patch("modules.settings.RATE_LIMIT_QUESTIONS_PER_HOUR", 2):
            # 2 invalid-content uploads consume the 2-upload quota for 1.2.3.4; 3rd returns 429
            headers_ip1 = {"X-Forwarded-For": "1.2.3.4"}
            for _ in range(2):
                r = self.client.post(
                    "/upload_report/",
                    files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
                    headers=headers_ip1,
                )
                self.assertEqual(r.status_code, 400)

            r3 = self.client.post(
                "/upload_report/",
                files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
                headers=headers_ip1,
            )
            self.assertEqual(r3.status_code, 429)

            # Different IP is not rate-limited
            r_other = self.client.post(
                "/upload_report/",
                files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
                headers={"X-Forwarded-For": "5.6.7.8"},
            )
            self.assertEqual(r_other.status_code, 400)

            # Question rate limit (2/hour)
            with patch(
                "routes.ask_question.handle_chat_query",
                return_value={"answer": "ok", "response": "ok", "sources": [], "priority_flags": [], "disclaimer": ""},
            ):
                for _ in range(2):
                    rq = self.client.post(
                        "/ask/",
                        json={"question": "What is Hemoglobin?", "report_id": "r1", "session_id": "s1"},
                        headers=headers_ip1,
                    )
                    self.assertEqual(rq.status_code, 200)

                rq3 = self.client.post(
                    "/ask/",
                    json={"question": "What is Hemoglobin?", "report_id": "r1", "session_id": "s1"},
                    headers=headers_ip1,
                )
                self.assertEqual(rq3.status_code, 429)

    def test_upload_rejects_spoofed_extension_by_magic_bytes(self):
        with patch("modules.settings.API_SHARED_SECRET", ""), \
             patch("modules.settings.RATE_LIMIT_UPLOADS_PER_HOUR", 10):
            resp = self.client.post(
                "/upload_report/",
                files={"file": ("report.pdf", b"<html>not a pdf</html>", "application/pdf")},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("does not match a valid PDF", resp.json()["detail"])

    def test_cors_allows_configured_origin_and_blocks_unknown(self):
        allowed_resp = self.client.get("/health", headers={"Origin": "http://localhost:8501"})
        self.assertEqual(allowed_resp.status_code, 200)
        self.assertEqual(allowed_resp.headers.get("access-control-allow-origin"), "http://localhost:8501")

        blocked_resp = self.client.get("/health", headers={"Origin": "https://untrusted.example.com"})
        self.assertEqual(blocked_resp.status_code, 200)
        self.assertIsNone(blocked_resp.headers.get("access-control-allow-origin"))

    def test_client_page_image_fetch_helper(self):
        fake_resp = SimpleNamespace(status_code=200, content=b"\x89PNG_BYTES", text="")
        with patch("client.utils.api.get_api_shared_secret", return_value="tok_secret"), \
             patch("client.utils.api.requests.get", return_value=fake_resp) as mock_get:
            ok, data = get_report_page_image_bytes_api("rep_1", 2, bbox="10,20,30,40")

        self.assertTrue(ok)
        self.assertEqual(data, b"\x89PNG_BYTES")
        mock_get.assert_called_once()
        _, kwargs = mock_get.call_args
        self.assertEqual(kwargs["headers"], {"X-API-Key": "tok_secret"})
        self.assertEqual(kwargs["params"], {"bbox": "10,20,30,40"})

    def test_config_loading_env_and_defaults(self):
        self.assertEqual(
            parse_allowed_origins("https://app.streamlit.app/, http://localhost:8501"),
            ["https://app.streamlit.app", "http://localhost:8501"],
        )
        self.assertEqual(
            parse_allowed_origins(""),
            ["http://localhost:8501", "http://127.0.0.1:8501"],
        )

        with patch.dict(
            os.environ,
            {
                "BACKEND_URL": "https://clinisight-api.onrender.com/",
                "API_SHARED_SECRET": "my-secret",
                "DEMO_MODE": "true",
            },
            clear=False,
        ):
            self.assertEqual(get_backend_url(), "https://clinisight-api.onrender.com")
            self.assertEqual(get_api_shared_secret(), "my-secret")
            self.assertTrue(is_demo_mode())

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_backend_url(), "http://127.0.0.1:8000")
            self.assertEqual(get_api_shared_secret(), "")
            self.assertFalse(is_demo_mode())


if __name__ == "__main__":
    unittest.main()
