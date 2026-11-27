"""Step 2 persistence tests: SQLite chat history, restart survival, endpoints, and report deletion."""

from __future__ import annotations

import sys
import tempfile
import unittest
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

from modules.chat_memory import ChatMemoryManager
from modules.lab_indexer import delete_report


class TestChatPersistenceStep2(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base = Path(self.tmpdir.name)
        self.db_path = self.base / "chat.db"
        self.parsed_dir = self.base / "parsed_reports"
        self.upload_dir = self.base / "uploaded_docs"
        self.pages_dir = self.upload_dir / "report_pages"
        self.parsed_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.pages_dir.mkdir(parents=True, exist_ok=True)

        self.mgr = ChatMemoryManager(max_turns=6, ttl_seconds=7200, db_path=self.db_path)

        self.patches = [
            patch("modules.query_handlers.memory_manager", self.mgr),
            patch("routes.ask_question.memory_manager", self.mgr),
            patch("modules.chat_memory.memory_manager", self.mgr),
            patch("modules.lab_indexer.PARSED_REPORTS_DIR", self.parsed_dir),
            patch("modules.lab_indexer.UPLOAD_DIR", self.upload_dir),
            patch("modules.lab_indexer.REPORT_PAGES_DIR", self.pages_dir),
            patch("modules.lab_indexer.delete_report_vectors", return_value=True),
        ]
        for p in self.patches:
            p.start()

        from main import app
        self.client = TestClient(app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmpdir.cleanup()

    def test_chat_history_survives_simulated_server_restart(self):
        self.mgr.add_message("sess_a", "user", "What is my Hemoglobin?", report_id="rep_1")
        self.mgr.add_message(
            "sess_a",
            "assistant",
            "Your Hemoglobin is 13.8 g/dL.",
            report_id="rep_1",
            sources=[{"test": "Hemoglobin", "value": "13.8", "unit": "g/dL", "range": "13-17", "page": 1}],
            emergency_warning=None,
        )

        # Simulate server restart: new ChatMemoryManager reading same SQLite file
        restarted_mgr = ChatMemoryManager(max_turns=6, ttl_seconds=7200, db_path=self.db_path)
        full = restarted_mgr.get_full_history("sess_a", report_id="rep_1")
        self.assertEqual(len(full), 2)
        self.assertEqual(full[0]["role"], "user")
        self.assertEqual(full[1]["role"], "assistant")
        self.assertEqual(full[1]["sources"][0]["test"], "Hemoglobin")

        # Sliding window limit still works
        for i in range(5):
            restarted_mgr.add_turn("sess_a", f"Q{i}", f"A{i}", report_id="rep_1")
        window = restarted_mgr.get_history("sess_a", report_id="rep_1")
        self.assertEqual(len(window), 6)

    def test_get_and_delete_chat_history_endpoints(self):
        self.mgr.add_turn(
            "sess_b",
            "Is my LDL high?",
            "Yes, LDL is 145 mg/dL.",
            report_id="rep_2",
            sources=[{"test": "LDL", "value": "145", "unit": "mg/dL", "range": "<100", "page": 1}],
        )

        resp = self.client.get("/chat/history/sess_b", params={"report_id": "rep_2"})
        self.assertEqual(resp.status_code, 200)
        msgs = resp.json()["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[1]["sources"][0]["test"], "LDL")

        del_resp = self.client.delete("/chat/history/sess_b", params={"report_id": "rep_2"})
        self.assertEqual(del_resp.status_code, 200)

        resp_after = self.client.get("/chat/history/sess_b", params={"report_id": "rep_2"})
        self.assertEqual(resp_after.status_code, 200)
        self.assertEqual(resp_after.json()["messages"], [])

    def test_ask_stream_persists_user_and_assistant_messages(self):
        with patch("modules.query_handlers.retrieve_report_context", return_value=[]), \
             patch("modules.query_handlers.stream_chat_response", return_value=iter(["Your ", "platelets are normal."])):
            resp = self.client.post(
                "/ask/stream",
                json={"question": "Check my platelets", "report_id": "rep_stream", "session_id": "sess_stream"},
            )
            self.assertEqual(resp.status_code, 200)

        hist = self.mgr.get_full_history("sess_stream", report_id="rep_stream")
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0]["role"], "user")
        self.assertEqual(hist[0]["content"], "Check my platelets")
        self.assertEqual(hist[1]["role"], "assistant")
        self.assertIn("platelets are normal.", hist[1]["content"])

    def test_deleting_report_removes_chat_rows(self):
        self.mgr.add_turn("sess_c", "Hello", "Hi there", report_id="rep_to_delete")
        self.mgr.add_turn("sess_d", "Keep me", "Kept", report_id="rep_other")

        res = delete_report("rep_to_delete")
        self.assertEqual(res["deleted_chat_rows"], 2)
        self.assertEqual(self.mgr.get_full_history("sess_c", report_id="rep_to_delete"), [])
        self.assertEqual(len(self.mgr.get_full_history("sess_d", report_id="rep_other")), 2)


if __name__ == "__main__":
    unittest.main()
