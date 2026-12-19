"""YAML batch manifest ingestion for collecting many books and YouTube videos into Worlds."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from comprehender.checkpoints import CheckpointStore
from comprehender.config import Settings
from comprehender.extractor import ExtractionPipeline
from comprehender.graph import FalkorGraphStore
from comprehender.llm import OllamaOpenAIClient
from comprehender.loaders import load_sources
from comprehender.search import HybridSearchIndex
from comprehender.summarizer import Summarizer
from comprehender.watcher import (
    expand_video_targets,
    make_visual_chunk_enricher,
    prepare_watched_video,
)


class BatchSourceSpec(BaseModel):
    """A single book, folder, URL, video, or YouTube playlist entry in a batch manifest."""

    type: Literal["book", "document", "url", "youtube", "youtube_playlist", "video"] = "book"
    path: str | None = None
    url: str | None = None
    visual: bool = True
    frames_per_window: int | None = Field(default=None, ge=1, le=8)
    window_seconds: int | None = Field(default=None, ge=30, le=1800)
    sub_lang: str | None = None
    max_videos: int | None = Field(default=None, ge=1)
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, ge=1.0)

    @model_validator(mode="after")
    def _ensure_target(self) -> BatchSourceSpec:
        if not (self.path and self.path.strip()) and not (self.url and self.url.strip()):
            raise ValueError("Each batch source must provide either `path` or `url`.")
        return self

    def resolved_target(self, base_dir: Path) -> str:
        if self.url and self.url.strip():
            return self.url.strip()
        assert self.path is not None
        p = Path(self.path.strip()).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        return str(p)


class BatchWorldSpec(BaseModel):
    """A named World grouping one or more books, URLs, or video sources."""

    name: str
    lang: str | None = None
    sources: list[BatchSourceSpec] = Field(default_factory=list)


class BatchManifest(BaseModel):
    """Top-level YAML manifest for `comprehender batch`."""

    worlds: list[BatchWorldSpec] = Field(default_factory=list)


def load_batch_manifest(manifest_path: Path) -> BatchManifest:
    """Parse and validate a YAML batch ingestion manifest."""
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Batch manifest must be a YAML mapping: {manifest_path}")
    return BatchManifest.model_validate(raw)


@dataclass
class BatchItemResult:
    """Outcome for one processed document or video in a batch run."""

    world_name: str
    target: str
    kind: str
    status: Literal["ok", "error"]
    chunks_processed: int = 0
    error: str = ""


@dataclass
class BatchRunReport:
    """Aggregate report across all worlds and sources in a batch ingestion run."""

    worlds_processed: list[str] = field(default_factory=list)
    items: list[BatchItemResult] = field(default_factory=list)
    indexed_vectors: int = 0

    @property
    def succeeded(self) -> int:
        return sum(1 for item in self.items if item.status == "ok")

    @property
    def failed(self) -> int:
        return sum(1 for item in self.items if item.status == "error")


class BatchIngestor:
    """Runs multi-world book & YouTube batch ingestion with fault isolation and search indexing."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: OllamaOpenAIClient | None = None,
        graph: FalkorGraphStore | None = None,
        checkpoints: CheckpointStore | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm or OllamaOpenAIClient(settings)
        self.graph = graph
        self.checkpoints = checkpoints

    def run_manifest(
        self,
        manifest: BatchManifest,
        *,
        base_dir: Path,
        dry_run: bool = False,
        resume: bool = True,
        summarize: bool = True,
        on_status: Callable[[str], None] | None = None,
    ) -> BatchRunReport:
        report = BatchRunReport()

        for world_spec in manifest.worlds:
            world_name = world_spec.name.strip()
            if not world_name:
                continue
            report.worlds_processed.append(world_name)

            world_settings = (
                self.settings.model_copy(update={"output_language": world_spec.lang})
                if world_spec.lang
                else self.settings
            )
            pipeline = ExtractionPipeline(
                llm=self.llm,
                settings=world_settings,
                graph=None if dry_run else self.graph,
                checkpoints=None if dry_run else self.checkpoints,
            )

            touched_chars: set[str] = set()
            touched_world_id: str | None = None

            if on_status:
                on_status(f"World '{world_name}': {len(world_spec.sources)} source entry(ies)")

            for src_spec in world_spec.sources:
                target = src_spec.resolved_target(base_dir)
                if src_spec.type in {"youtube", "youtube_playlist", "video"}:
                    try:
                        expanded = expand_video_targets(
                            target,
                            max_videos=src_spec.max_videos,
                            force_playlist=(src_spec.type == "youtube_playlist"),
                        )
                    except Exception as exc:  # noqa: BLE001
                        report.items.append(
                            BatchItemResult(
                                world_name=world_name,
                                target=target,
                                kind=src_spec.type,
                                status="error",
                                error=str(exc),
                            )
                        )
                        continue

                    for vid_target in expanded:
                        if on_status:
                            on_status(f"  [video] Watching {vid_target} -> World '{world_name}'")
                        try:
                            watched = prepare_watched_video(
                                vid_target,
                                settings=world_settings,
                                sub_lang=src_spec.sub_lang,
                                visual=src_spec.visual,
                                window_seconds=src_spec.window_seconds,
                                start_sec=src_spec.start_sec,
                                end_sec=src_spec.end_sec,
                                on_status=on_status,
                            )
                            frames = (
                                src_spec.frames_per_window or world_settings.watch_frames_per_window
                                if src_spec.visual
                                else 0
                            )
                            enricher = make_visual_chunk_enricher(
                                watched,
                                self.llm,
                                output_language=world_settings.output_language,
                                frames_per_window=frames,
                            )
                            ing = pipeline.ingest_document(
                                watched.document,
                                world_name=world_name,
                                dry_run=dry_run,
                                resume=resume,
                                chunks_override=watched.chunks,
                                enrich_chunk=enricher,
                            )
                            touched_chars.update(ing.characters_touched)
                            if ing.world_id:
                                touched_world_id = ing.world_id
                            report.items.append(
                                BatchItemResult(
                                    world_name=world_name,
                                    target=vid_target,
                                    kind="video",
                                    status="ok",
                                    chunks_processed=ing.processed_chunks,
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            if on_status:
                                on_status(f"  [error] Failed {vid_target}: {exc}")
                            report.items.append(
                                BatchItemResult(
                                    world_name=world_name,
                                    target=vid_target,
                                    kind="video",
                                    status="error",
                                    error=str(exc),
                                )
                            )
                else:
                    if on_status:
                        on_status(f"  [book/doc] Loading {target} -> World '{world_name}'")
                    try:
                        docs = load_sources(target)
                    except Exception as exc:  # noqa: BLE001
                        if on_status:
                            on_status(f"  [error] Failed to load {target}: {exc}")
                        report.items.append(
                            BatchItemResult(
                                world_name=world_name,
                                target=target,
                                kind=src_spec.type,
                                status="error",
                                error=str(exc),
                            )
                        )
                        continue

                    for doc in docs:
                        try:
                            ing = pipeline.ingest_document(
                                doc,
                                world_name=world_name,
                                dry_run=dry_run,
                                resume=resume,
                            )
                            touched_chars.update(ing.characters_touched)
                            if ing.world_id:
                                touched_world_id = ing.world_id
                            report.items.append(
                                BatchItemResult(
                                    world_name=world_name,
                                    target=doc.location,
                                    kind=doc.source_type,
                                    status="ok",
                                    chunks_processed=ing.processed_chunks,
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            if on_status:
                                on_status(f"  [error] Failed {doc.title}: {exc}")
                            report.items.append(
                                BatchItemResult(
                                    world_name=world_name,
                                    target=doc.location,
                                    kind=doc.source_type,
                                    status="error",
                                    error=str(exc),
                                )
                            )

            # Synthesize World & touched Character dossiers + refresh hybrid search index
            if not dry_run and self.graph is not None:
                if summarize and (touched_chars or touched_world_id):
                    summarizer = Summarizer(
                        self.graph, self.llm, output_language=world_settings.output_language
                    )
                    for char_id in sorted(touched_chars):
                        with contextlib.suppress(Exception):
                            summarizer.summarize_character(char_id, refresh=True)
                    if touched_world_id:
                        with contextlib.suppress(Exception):
                            summarizer.summarize_world(world_query=touched_world_id, refresh=True)

                search_idx = HybridSearchIndex(
                    self.settings.embedding_db, self.settings.embedding_model
                )
                idx_stats = search_idx.index_graph(
                    self.graph, self.llm, world_id=touched_world_id
                )
                report.indexed_vectors += idx_stats.get("indexed_vectors", 0)

        return report
