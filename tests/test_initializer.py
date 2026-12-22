"""Tests for FalkorDB, SQLite databases, and local buffer initialization & reset."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from comprehender.config import Settings
from comprehender.initializer import initialize_storage


class FakeInitGraph:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.indexes_ensured = False
        self.migrated_called = False
        self.reset_called = False

    def check_health(self) -> tuple[bool, str]:
        return (True, "ok") if self.healthy else (False, "connection refused")

    def ensure_indexes(self) -> None:
        self.indexes_ensured = True

    def ensure_default_world_migration(self) -> int:
        self.migrated_called = True
        return 2

    def get_stats(self) -> dict[str, int]:
        return {"World": 1, "Character": 3}

    def reset_graph(self) -> bool:
        self.reset_called = True
        self.indexes_ensured = True
        return True

    def list_searchable_documents(self, *, world_id: str | None = None) -> list[dict[str, Any]]:
        return []


class FakeHealthLLM:
    def __init__(self, msg: str = "ready") -> None:
        self.msg = msg

    def check_health(self) -> tuple[bool, str]:
        return True, self.msg

    def embed_texts(self, texts: list[str], *, model: str | None = None) -> None:
        return None


def _sqlite_tables(db_path: Path) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {str(r[0]) for r in rows}


def test_initialize_storage_creates_all_dbs_buffers_and_falkor_indexes(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        checkpoint_db=tmp_path / "data" / "checkpoints.db",
        embedding_db=tmp_path / "data" / "embeddings.db",
        agent_db=tmp_path / "data" / "agent_runs.db",
        watch_cache_dir=tmp_path / "data" / "watch_cache",
        stories_dir=tmp_path / "data" / "stories",
        embedding_model="",
        story_llm_base_url="https://aiplatform.googleapis.com/v1/projects/demo/locations/global/endpoints/openapi",
        story_llm_api_key="adc",
        story_llm_model="google/gemini-helium",
    )
    graph = FakeInitGraph()
    report = initialize_storage(
        settings,
        reindex_embeddings=True,
        check_llm=True,
        graph=graph,  # type: ignore[arg-type]
        llm=FakeHealthLLM("local gemma4 ready"),
        story_llm=FakeHealthLLM("vertex gemini helium ready"),
    )

    assert report.ok is True
    assert graph.indexes_ensured is True
    assert graph.migrated_called is True
    assert graph.reset_called is False
    assert settings.watch_cache_dir.is_dir()
    assert settings.stories_dir.is_dir()
    assert {"documents", "completed_chunks"}.issubset(_sqlite_tables(settings.checkpoint_db))
    assert {"entity_embeddings"}.issubset(_sqlite_tables(settings.embedding_db))
    assert {"agent_runs", "agent_checkpoints"}.issubset(_sqlite_tables(settings.agent_db))

    components = {s.component: s.status for s in report.steps}
    assert components["FalkorDB Graph"] == "ok"
    assert components["Hybrid Search Reindex"] == "ok"
    assert components["Ingestion LLM"] == "ok"
    assert components["Storyteller LLM"] == "ok"


def test_initialize_storage_resets_graph_sqlite_and_clears_watch_cache_preserving_stories(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        checkpoint_db=tmp_path / "data" / "checkpoints.db",
        embedding_db=tmp_path / "data" / "embeddings.db",
        agent_db=tmp_path / "data" / "agent_runs.db",
        watch_cache_dir=tmp_path / "data" / "watch_cache",
        stories_dir=tmp_path / "data" / "stories",
        embedding_model="",
    )

    # Seed existing cache buffer + story project + dummy sqlite row
    (settings.watch_cache_dir / "vid1").mkdir(parents=True)
    (settings.watch_cache_dir / "vid1" / "frame.jpg").write_bytes(b"img")
    (settings.stories_dir / "my-novel").mkdir(parents=True)
    (settings.stories_dir / "my-novel" / "brief.yaml").write_text("title: Keep Me\n", encoding="utf-8")

    # Initial bootstrap
    graph = FakeInitGraph()
    initialize_storage(
        settings,
        check_llm=False,
        graph=graph,  # type: ignore[arg-type]
    )
    with sqlite3.connect(settings.checkpoint_db) as conn:
        conn.execute(
            "INSERT INTO documents (content_hash, source_id, title, location, total_chunks, status, updated_at) "
            "VALUES ('h1', 's1', 'Old Book', '/tmp/old.txt', 1, 'completed', '2026-01-01')"
        )

    # Now run reset_graph + reset_sqlite + clear_cache (keeping stories!)
    report = initialize_storage(
        settings,
        reset_graph=True,
        reset_sqlite=True,
        clear_cache=True,
        reset_stories=False,
        check_llm=False,
        graph=graph,  # type: ignore[arg-type]
    )
    assert report.ok is True
    assert graph.reset_called is True
    # Watch cache buffer is empty
    assert list(settings.watch_cache_dir.iterdir()) == []
    # Story project preserved!
    assert (settings.stories_dir / "my-novel" / "brief.yaml").exists()
    # SQLite DB recreated fresh & empty
    with sqlite3.connect(settings.checkpoint_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    assert count == 0
