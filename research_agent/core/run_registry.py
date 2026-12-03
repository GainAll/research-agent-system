"""
run_registry -- Agent run 元数据的本地持久化登记表

职责：记录每次 /runs 创建的 thread_id、标题、模式、状态，落盘到本地 sqlite，
  让进程重启后历史任务仍然可查（之前 KNOWN_RUNS/RUN_STATES 都是纯内存 dict，
  一重启就清空，连"这个 thread_id 存在过"都不知道，GET /runs/{id} 直接 404）。
设计意图：
  这张表只存"轻量元数据"（标题/模式/状态/时间），不存完整 Agent State——
  完整状态由 LangGraph 的 SqliteSaver checkpoint 负责持久化，两者职责分开：
  checkpoint 是"内容"，registry 是"目录"，重启后先查目录知道有哪些任务，
  再按需从 checkpoint 读回具体内容。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB_PATH = Path(".agent_state/runs_registry.sqlite")


@dataclass(frozen=True)
class RunRecord:
    thread_id: str
    title: str
    mode: str
    status: str
    error: str | None
    created_at: str
    updated_at: str


class RunRegistry:
    """单进程内复用一个 sqlite 连接；check_same_thread=False 配合后台线程写入，
    sqlite 自身对写操作串行化，单机小并发场景下不需要额外加锁。"""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def register(self, thread_id: str, title: str, mode: str, status: str = "thinking") -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR REPLACE INTO runs (thread_id, title, mode, status, error, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, NULL, "
            "COALESCE((SELECT created_at FROM runs WHERE thread_id = ?), ?), ?)",
            (thread_id, title, mode, status, thread_id, now, now),
        )
        self._conn.commit()

    def update_status(self, thread_id: str, status: str, error: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "UPDATE runs SET status = ?, error = ?, updated_at = ? WHERE thread_id = ?",
            (status, error, now, thread_id),
        )
        self._conn.commit()

    def exists(self, thread_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM runs WHERE thread_id = ?", (thread_id,)
        ).fetchone()
        return row is not None

    def get(self, thread_id: str) -> RunRecord | None:
        row = self._conn.execute(
            "SELECT thread_id, title, mode, status, error, created_at, updated_at "
            "FROM runs WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return RunRecord(*row) if row else None

    def delete(self, thread_id: str) -> None:
        self._conn.execute("DELETE FROM runs WHERE thread_id = ?", (thread_id,))
        self._conn.commit()

    def list_all(self) -> list[RunRecord]:
        rows = self._conn.execute(
            "SELECT thread_id, title, mode, status, error, created_at, updated_at "
            "FROM runs ORDER BY created_at DESC"
        ).fetchall()
        return [RunRecord(*row) for row in rows]

    def mark_interrupted_thinking_runs(self) -> int:
        """Mark persisted thinking runs as interrupted after process restart.

        In-memory worker threads do not survive a server restart. Any run still
        marked as thinking in the persisted registry at startup is therefore a
        stale task, not active work.
        """
        now = datetime.now(timezone.utc).isoformat()
        cursor = self._conn.execute(
            "UPDATE runs SET status = ?, error = ?, updated_at = ? WHERE status = ?",
            (
                "error",
                "Run was interrupted because the server restarted. Start it again if needed.",
                now,
                "thinking",
            ),
        )
        self._conn.commit()
        return cursor.rowcount
