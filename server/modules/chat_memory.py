"""SQLite-backed thread-safe conversation memory manager for multi-turn chat."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from modules.settings import CHAT_DB_PATH


class ChatTurn:
    def __init__(self, role: str, content: str, timestamp: float | None = None):
        self.role = role
        self.content = content
        self.timestamp = timestamp or time.time()


class ChatMemoryManager:
    """Stores conversation messages in SQLite with sliding-window trimming and TTL expiry."""

    def __init__(
        self,
        max_turns: int = 6,
        ttl_seconds: int = 7200,
        db_path: Optional[Path] = None,
    ):
        self.max_turns = max_turns  # ~6 messages (3 user + 3 assistant)
        self.ttl_seconds = ttl_seconds
        self.db_path = Path(db_path) if db_path is not None else CHAT_DB_PATH
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        report_id TEXT NOT NULL DEFAULT '',
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        sources_json TEXT NOT NULL DEFAULT '[]',
                        emergency_warning TEXT,
                        created_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chat_session_report
                    ON chat_messages (session_id, report_id, id)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chat_report
                    ON chat_messages (report_id)
                    """
                )

    def _cleanup_expired_locked(self, conn: sqlite3.Connection) -> None:
        if self.ttl_seconds <= 0:
            return
        cutoff = time.time() - self.ttl_seconds
        conn.execute(
            """
            DELETE FROM chat_messages
            WHERE session_id IN (
                SELECT session_id
                FROM chat_messages
                GROUP BY session_id
                HAVING MAX(created_at) < ?
            )
            """,
            (cutoff,),
        )

    def get_history(
        self,
        session_id: str,
        limit: Optional[int] = None,
        report_id: Optional[str] = None,
    ) -> List[dict]:
        """Return the most recent sliding-window messages for prompt context."""
        eff_limit = limit or self.max_turns
        with self._lock:
            with self._connect() as conn:
                self._cleanup_expired_locked(conn)
                if report_id is not None:
                    rows = conn.execute(
                        """
                        SELECT role, content
                        FROM chat_messages
                        WHERE session_id = ? AND report_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (session_id, report_id, eff_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT role, content
                        FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (session_id, eff_limit),
                    ).fetchall()
                return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def get_full_history(
        self,
        session_id: str,
        report_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return the full persisted message list (including sources and emergency_warning)."""
        with self._lock:
            with self._connect() as conn:
                self._cleanup_expired_locked(conn)
                if report_id is not None:
                    rows = conn.execute(
                        """
                        SELECT role, content, sources_json, emergency_warning, created_at
                        FROM chat_messages
                        WHERE session_id = ? AND report_id = ?
                        ORDER BY id ASC
                        """,
                        (session_id, report_id),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT role, content, sources_json, emergency_warning, created_at
                        FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY id ASC
                        """,
                        (session_id,),
                    ).fetchall()

                messages: List[Dict[str, Any]] = []
                for r in rows:
                    try:
                        sources = json.loads(r["sources_json"] or "[]")
                    except Exception:
                        sources = []
                    messages.append(
                        {
                            "role": r["role"],
                            "content": r["content"],
                            "sources": sources,
                            "emergency_warning": r["emergency_warning"],
                            "created_at": r["created_at"],
                        }
                    )
                return messages

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        report_id: Optional[str] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        emergency_warning: Optional[str] = None,
    ) -> None:
        """Persist a single chat message immediately to SQLite."""
        now = time.time()
        sources_json = json.dumps(sources or [], ensure_ascii=False)
        rep_key = report_id or ""
        with self._lock:
            with self._connect() as conn:
                self._cleanup_expired_locked(conn)
                conn.execute(
                    """
                    INSERT INTO chat_messages
                        (report_id, session_id, role, content, sources_json, emergency_warning, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (rep_key, session_id, role, content, sources_json, emergency_warning, now),
                )

    def add_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        report_id: Optional[str] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        emergency_warning: Optional[str] = None,
    ) -> None:
        """Persist a user + assistant message pair."""
        self.add_message(session_id, "user", user_message, report_id=report_id)
        self.add_message(
            session_id,
            "assistant",
            assistant_message,
            report_id=report_id,
            sources=sources,
            emergency_warning=emergency_warning,
        )

    def format_history_for_prompt(
        self,
        session_id: str,
        limit: Optional[int] = None,
        report_id: Optional[str] = None,
    ) -> str:
        history = self.get_history(session_id, limit=limit, report_id=report_id)
        if not history:
            return "No previous conversation."

        lines = []
        for turn in history:
            speaker = "Patient" if turn["role"] == "user" else "Doctor / Assistant"
            lines.append(f"{speaker}: {turn['content']}")
        return "\n".join(lines)

    def clear_history(self, session_id: str, report_id: Optional[str] = None) -> int:
        """Delete messages for a session (optionally scoped to report_id)."""
        with self._lock:
            with self._connect() as conn:
                if report_id is not None:
                    cur = conn.execute(
                        "DELETE FROM chat_messages WHERE session_id = ? AND report_id = ?",
                        (session_id, report_id),
                    )
                else:
                    cur = conn.execute(
                        "DELETE FROM chat_messages WHERE session_id = ?",
                        (session_id,),
                    )
                return cur.rowcount

    def delete_report_history(self, report_id: str) -> int:
        """Delete all persisted chat messages associated with a report_id."""
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM chat_messages WHERE report_id = ?",
                    (report_id,),
                )
                return cur.rowcount


# Global singleton instance
memory_manager = ChatMemoryManager(max_turns=6, ttl_seconds=7200)
