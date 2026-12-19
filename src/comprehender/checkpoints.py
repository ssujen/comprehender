"""SQLite checkpoint store for resumable long-document ingestion."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from comprehender.models import LoadedDocument


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class CheckpointStore:
    """Tracks per-document chunk ingestion progress in a local SQLite database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    content_hash TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    location TEXT NOT NULL,
                    total_chunks INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'in_progress',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS completed_chunks (
                    content_hash TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    completed_at TEXT NOT NULL,
                    PRIMARY KEY (content_hash, chunk_index),
                    FOREIGN KEY (content_hash) REFERENCES documents(content_hash) ON DELETE CASCADE
                );
                """
            )

    def init_document(self, doc: LoadedDocument, total_chunks: int) -> None:
        """Register or update a document's checkpoint header."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (content_hash, source_id, title, location, total_chunks, status, updated_at)
                VALUES (?, ?, ?, ?, ?, 'in_progress', ?)
                ON CONFLICT(content_hash) DO UPDATE SET
                    title = excluded.title,
                    location = excluded.location,
                    total_chunks = excluded.total_chunks,
                    updated_at = excluded.updated_at
                """,
                (doc.content_hash, doc.source_id, doc.title, doc.location, total_chunks, _utc_now()),
            )

    def get_completed_chunks(self, content_hash: str) -> set[int]:
        """Return the set of completed chunk indices for a document."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_index FROM completed_chunks WHERE content_hash = ?",
                (content_hash,),
            ).fetchall()
        return {int(row["chunk_index"]) for row in rows}

    def mark_chunk_completed(self, content_hash: str, chunk_index: int) -> None:
        """Record a single chunk as completed."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO completed_chunks (content_hash, chunk_index, completed_at)
                VALUES (?, ?, ?)
                """,
                (content_hash, chunk_index, now),
            )
            conn.execute(
                "UPDATE documents SET updated_at = ? WHERE content_hash = ?",
                (now, content_hash),
            )

    def mark_document_completed(self, content_hash: str) -> None:
        """Mark a document's ingestion as completed."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET status = 'completed', updated_at = ? WHERE content_hash = ?",
                (_utc_now(), content_hash),
            )

    def reset_document(self, content_hash: str) -> None:
        """Clear saved chunk progress for a document (used with --no-resume)."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM completed_chunks WHERE content_hash = ?",
                (content_hash,),
            )
            conn.execute(
                "UPDATE documents SET status = 'in_progress', updated_at = ? WHERE content_hash = ?",
                (_utc_now(), content_hash),
            )

    def list_progress(self) -> list[dict[str, Any]]:
        """List all tracked documents and their completion counts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.content_hash, d.source_id, d.title, d.total_chunks, d.status, d.updated_at,
                       COUNT(c.chunk_index) AS completed_count
                FROM documents d
                LEFT JOIN completed_chunks c ON d.content_hash = c.content_hash
                GROUP BY d.content_hash
                ORDER BY d.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]
