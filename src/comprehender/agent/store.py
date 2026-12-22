"""SQLite Run Ledger (`data/agent_runs.db`) and per-run JSONL trace persistence."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from comprehender.agent.models import (
    AgentPhase,
    AgentRunRecord,
    RunConfig,
    TraceEvent,
    utc_now_iso,
)
from comprehender.story.models import slugify


class AgentRunStore:
    """Thread-safe persistence for autonomous runs, pause/resume checkpoints, and JSONL traces."""

    def __init__(self, db_path: Path, stories_dir: Path) -> None:
        self.db_path = db_path
        self.stories_dir = stories_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.stories_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    slug TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_phase TEXT NOT NULL,
                    current_scene_id TEXT,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_agent_runs_slug ON agent_runs (slug);
                CREATE INDEX IF NOT EXISTS idx_agent_runs_updated ON agent_runs (updated_at DESC);

                CREATE TABLE IF NOT EXISTS agent_checkpoints (
                    run_id TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    checkpoint_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, phase)
                );
                """
            )

    def trace_path(self, slug: str, run_id: str) -> Path:
        rdir = self.stories_dir / slugify(slug) / "runs"
        rdir.mkdir(parents=True, exist_ok=True)
        return rdir / f"{run_id}.jsonl"

    @staticmethod
    def new_run_id() -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        short = uuid.uuid4().hex[:6]
        return f"run_{stamp}_{short}"

    def create_run(
        self,
        slug: str,
        *,
        goal: str = "",
        config: RunConfig | None = None,
    ) -> AgentRunRecord:
        cfg = config or RunConfig()
        now = utc_now_iso()
        record = AgentRunRecord(
            run_id=self.new_run_id(),
            slug=slugify(slug),
            goal=goal.strip(),
            mode=cfg.mode,
            status="running",
            current_phase="research" if cfg.run_research else "harmonize",
            config=cfg,
            created_at=now,
            updated_at=now,
        )
        self.save_run(record)
        return record

    def save_run(self, record: AgentRunRecord) -> AgentRunRecord:
        record.updated_at = utc_now_iso()
        payload = record.model_dump_json()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_runs (
                    run_id, slug, goal, mode, status, current_phase,
                    current_scene_id, record_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    current_phase = excluded.current_phase,
                    current_scene_id = excluded.current_scene_id,
                    record_json = excluded.record_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.run_id,
                    record.slug,
                    record.goal,
                    record.mode,
                    record.status,
                    record.current_phase,
                    record.current_scene_id,
                    payload,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def get_run(self, run_id: str) -> AgentRunRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM agent_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return AgentRunRecord.model_validate_json(str(row["record_json"]))

    def list_runs(self, *, slug: str | None = None, limit: int = 50) -> list[AgentRunRecord]:
        with self._lock, self._connect() as conn:
            if slug:
                rows = conn.execute(
                    "SELECT record_json FROM agent_runs WHERE slug = ? ORDER BY updated_at DESC LIMIT ?",
                    (slugify(slug), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT record_json FROM agent_runs ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [AgentRunRecord.model_validate_json(str(r["record_json"])) for r in rows]

    def save_checkpoint(self, run_id: str, phase: AgentPhase | str, data: dict[str, Any]) -> None:
        now = utc_now_iso()
        serialized = json.dumps(data, ensure_ascii=False, default=str)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_checkpoints (run_id, phase, checkpoint_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id, phase) DO UPDATE SET
                    checkpoint_json = excluded.checkpoint_json,
                    updated_at = excluded.updated_at
                """,
                (run_id, str(phase), serialized, now),
            )

    def load_checkpoint(self, run_id: str, phase: AgentPhase | str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT checkpoint_json FROM agent_checkpoints WHERE run_id = ? AND phase = ?",
                (run_id, str(phase)),
            ).fetchone()
        if row is None:
            return None
        parsed = json.loads(str(row["checkpoint_json"]))
        return parsed if isinstance(parsed, dict) else None

    def append_event(self, record: AgentRunRecord, event: TraceEvent) -> TraceEvent:
        """Append a TraceEvent to the run's JSONL trace file with monotonic sequence numbering."""
        path = self.trace_path(record.slug, record.run_id)
        with self._lock:
            existing_count = 0
            if path.exists():
                with path.open("r", encoding="utf-8") as fh:
                    for _ in fh:
                        existing_count += 1
            event.seq = existing_count + 1
            with path.open("a", encoding="utf-8") as fh:
                fh.write(event.model_dump_json() + "\n")
        return event

    def read_trace(
        self,
        slug: str,
        run_id: str,
        *,
        after_seq: int = 0,
    ) -> list[TraceEvent]:
        """Read persisted TraceEvents for a run (optionally resuming after `after_seq`)."""
        path = self.trace_path(slug, run_id)
        if not path.exists():
            return []
        events: list[TraceEvent] = []
        with self._lock, path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                ev = TraceEvent.model_validate_json(line)
                if ev.seq > after_seq:
                    events.append(ev)
        return events
