"""Idempotent bootstrap & optional reset for FalkorDB, SQLite databases, and local buffers."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from comprehender.agent.store import AgentRunStore
from comprehender.checkpoints import CheckpointStore
from comprehender.config import Settings
from comprehender.graph import FalkorGraphStore
from comprehender.llm import OllamaOpenAIClient
from comprehender.search import EmbeddingStore, HybridSearchIndex
from comprehender.story.project import StoryProjectStore


@dataclass(slots=True)
class InitStepResult:
    """Outcome of one initialization step."""

    component: str
    status: str  # "ok" | "skipped" | "error"
    detail: str
    target: str = ""


@dataclass(slots=True)
class InitReport:
    """Aggregate report across FalkorDB, SQLite databases, local buffers, and service checks."""

    steps: list[InitStepResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(step.status != "error" for step in self.steps)

    def add(self, component: str, status: str, detail: str, target: str = "") -> None:
        self.steps.append(InitStepResult(component=component, status=status, detail=detail, target=target))


def _remove_sqlite_file(db_path: Path) -> bool:
    """Delete a SQLite database file and any sibling WAL/SHM journal files."""
    removed = False
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()
            removed = True
    return removed


def _clear_directory_contents(directory: Path) -> int:
    """Remove all files and subdirectories inside `directory`, keeping the directory itself."""
    directory.mkdir(parents=True, exist_ok=True)
    removed = 0
    for child in list(directory.iterdir()):
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
        removed += 1
    return removed


def initialize_storage(
    settings: Settings,
    *,
    reset_graph: bool = False,
    reset_sqlite: bool = False,
    clear_cache: bool = False,
    reset_stories: bool = False,
    skip_falkordb: bool = False,
    reindex_embeddings: bool = False,
    check_llm: bool = True,
    graph: FalkorGraphStore | None = None,
    llm: Any | None = None,
    story_llm: Any | None = None,
) -> InitReport:
    """Initialize FalkorDB schema/indexes, all SQLite DBs, and local buffer/workspace directories.

    Safe and idempotent by default: creates missing schemas and directories without deleting data
    unless explicit `reset_*` / `clear_cache` flags are enabled.
    """
    report = InitReport()

    # 1. Local buffer & workspace directories
    watch_dir = settings.watch_cache_dir
    if clear_cache:
        removed_cache = _clear_directory_contents(watch_dir)
        report.add(
            "Watch Cache Buffer",
            "ok",
            f"Cleared {removed_cache} item(s) and ensured directory exists",
            str(watch_dir),
        )
    else:
        watch_dir.mkdir(parents=True, exist_ok=True)
        report.add("Watch Cache Buffer", "ok", "Directory ready", str(watch_dir))

    stories_dir = settings.stories_dir
    if reset_stories:
        removed_stories = _clear_directory_contents(stories_dir)
        StoryProjectStore(stories_dir)
        report.add(
            "Story Projects Workspace",
            "ok",
            f"Reset workspace ({removed_stories} item(s) removed)",
            str(stories_dir),
        )
    else:
        StoryProjectStore(stories_dir)
        report.add("Story Projects Workspace", "ok", "Directory ready", str(stories_dir))

    # 2. SQLite databases: checkpoints.db, embeddings.db, agent_runs.db
    sqlite_specs = [
        ("SQLite Checkpoints DB", settings.checkpoint_db, lambda p: CheckpointStore(p)),
        ("SQLite Embeddings DB", settings.embedding_db, lambda p: EmbeddingStore(p)),
        ("SQLite Agent Runs DB", settings.agent_db, lambda p: AgentRunStore(p, stories_dir)),
    ]
    for label, db_path, init_fn in sqlite_specs:
        try:
            was_reset = False
            if reset_sqlite:
                was_reset = _remove_sqlite_file(db_path)
            init_fn(db_path)
            action = "Reset & initialized schema" if was_reset else "Schema initialized & ready"
            report.add(label, "ok", action, str(db_path))
        except Exception as exc:  # noqa: BLE001
            report.add(label, "error", f"Initialization failed: {exc}", str(db_path))

    # 3. FalkorDB graph connectivity, optional reset, indexes, legacy migration & optional reindex
    db = graph or FalkorGraphStore(settings)
    falkor_target = f"{settings.falkordb_host}:{settings.falkordb_port}/{settings.falkordb_graph}"
    if skip_falkordb:
        report.add("FalkorDB Graph", "skipped", "Skipped by --skip-falkordb", falkor_target)
    else:
        db_ok, db_msg = db.check_health()
        if not db_ok:
            report.add("FalkorDB Graph", "error", db_msg, falkor_target)
        else:
            try:
                if reset_graph:
                    existed = db.reset_graph()
                    detail = (
                        "Deleted existing graph & recreated 15 schema indexes"
                        if existed
                        else "Created fresh graph & 15 schema indexes"
                    )
                    report.add("FalkorDB Graph", "ok", detail, falkor_target)
                else:
                    db.ensure_indexes()
                    migrated = db.ensure_default_world_migration()
                    stats = db.get_stats()
                    total_nodes = sum(stats.values())
                    extra = f", migrated {migrated} legacy node(s)" if migrated else ""
                    report.add(
                        "FalkorDB Graph",
                        "ok",
                        f"Indexes ensured ({total_nodes} node(s) across {len(stats)} labels{extra})",
                        falkor_target,
                    )
            except Exception as exc:  # noqa: BLE001
                report.add("FalkorDB Graph", "error", f"Graph setup failed: {exc}", falkor_target)

            if reindex_embeddings:
                try:
                    emb_llm = llm if llm is not None else OllamaOpenAIClient(settings)
                    idx = HybridSearchIndex(settings.embedding_db, settings.embedding_model)
                    idx_stats = idx.index_graph(db, emb_llm)
                    report.add(
                        "Hybrid Search Reindex",
                        "ok",
                        (
                            f"Indexed {idx_stats.get('total_docs', 0)} entities "
                            f"({idx_stats.get('indexed_vectors', 0)} vectors, "
                            f"model={settings.embedding_model or 'fuzzy-only'})"
                        ),
                        str(settings.embedding_db),
                    )
                except Exception as exc:  # noqa: BLE001
                    report.add(
                        "Hybrid Search Reindex",
                        "error",
                        f"Reindex failed: {exc}",
                        str(settings.embedding_db),
                    )

    # 4. Optional LLM readiness checks (useful when verifying a fresh VM like ssujen-dev-vm)
    if check_llm:
        ingest_client = llm if llm is not None else OllamaOpenAIClient(settings)
        ok_main, msg_main = ingest_client.check_health()
        report.add(
            "Ingestion LLM",
            "ok" if ok_main else "error",
            msg_main,
            f"{settings.llm_model} @ {settings.llm_base_url}",
        )

        story_settings = settings.for_story_llm()
        if (
            story_settings.llm_base_url != settings.llm_base_url
            or story_settings.llm_model != settings.llm_model
        ):
            story_client = story_llm if story_llm is not None else OllamaOpenAIClient(story_settings)
            ok_story, msg_story = story_client.check_health()
            report.add(
                "Storyteller LLM",
                "ok" if ok_story else "error",
                msg_story,
                f"{story_settings.llm_model} @ {story_settings.llm_base_url}",
            )

    return report
