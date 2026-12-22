"""Typer + Rich CLI for Comprehender."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from comprehender.agent.models import GateDecision, GateKind, RunBudget, RunConfig, TraceEvent
from comprehender.agent.showrunner import StoryShowrunner
from comprehender.agent.store import AgentRunStore
from comprehender.batch import BatchIngestor, load_batch_manifest
from comprehender.checkpoints import CheckpointStore
from comprehender.config import Settings
from comprehender.consolidator import Consolidator
from comprehender.extractor import ExtractionPipeline
from comprehender.graph import ENTITY_LABELS, FalkorGraphStore
from comprehender.initializer import initialize_storage
from comprehender.llm import OllamaOpenAIClient
from comprehender.loaders import load_sources
from comprehender.search import HybridSearchIndex
from comprehender.story.models import (
    PickedCharacter,
    PickedEvent,
    POVMode,
    RemixMode,
    StoryBrief,
    StoryFormat,
    slugify,
)
from comprehender.story.project import StoryOrchestrator, StoryProjectStore
from comprehender.summarizer import Summarizer
from comprehender.watcher import (
    expand_video_targets,
    format_timestamp,
    make_visual_chunk_enricher,
    prepare_watched_video,
)

app = typer.Typer(
    name="comprehender",
    help="Build a multi-world Stories Database from books & YouTube videos in FalkorDB and co-write stories with an AI Storyteller Agent.",
    no_args_is_help=True,
)
summarize_app = typer.Typer(
    help="Generate, view, or export Markdown dossiers for characters or worlds.",
    no_args_is_help=True,
)
story_app = typer.Typer(
    help="Create, harmonize, outline, draft, revise, export, and publish stories from the Stories Database.",
    no_args_is_help=True,
)
agent_app = typer.Typer(
    help="Run, monitor, approve, steer, and resume autonomous Storyteller Agent missions.",
    no_args_is_help=True,
)
app.add_typer(summarize_app, name="summarize")
app.add_typer(story_app, name="story")
app.add_typer(agent_app, name="agent")

console = Console()


def _build_settings(
    *,
    model: str | None = None,
    graph_name: str | None = None,
    chunk_words: int | None = None,
    output_language: str | None = None,
) -> Settings:
    overrides: dict[str, object] = {}
    if model:
        overrides["llm_model"] = model
    if graph_name:
        overrides["falkordb_graph"] = graph_name
    if chunk_words is not None:
        overrides["chunk_words"] = chunk_words
    if output_language is not None:
        overrides["output_language"] = output_language
    return Settings(**overrides)  # type: ignore[arg-type]


@app.command()
def status(
    model: str | None = typer.Option(None, "--model", help="Override Ollama model name."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """Check Ollama/Gemma-4 and FalkorDB connectivity, graph counts, and checkpoint progress."""
    settings = _build_settings(model=model, graph_name=graph)
    llm = OllamaOpenAIClient(settings)
    db = FalkorGraphStore(settings)

    llm_ok, llm_msg = llm.check_health()
    db_ok, db_msg = db.check_health()

    health_table = Table(title="Comprehender Service Health", show_header=True)
    health_table.add_column("Service", style="bold")
    health_table.add_column("Status")
    health_table.add_column("Details")
    health_table.add_row(
        "Ollama / LLM",
        "[green]OK[/green]" if llm_ok else "[red]ERROR[/red]",
        llm_msg,
    )
    health_table.add_row(
        "FalkorDB",
        "[green]OK[/green]" if db_ok else "[red]ERROR[/red]",
        db_msg,
    )
    console.print(health_table)

    if db_ok:
        stats = db.get_stats()
        stats_table = Table(title=f"Graph Stats ({settings.falkordb_graph})", show_header=True)
        stats_table.add_column("Label", style="cyan")
        stats_table.add_column("Count", justify="right", style="bold")
        for label, count in stats.items():
            stats_table.add_row(label, str(count))
        console.print(stats_table)

    if settings.checkpoint_db.exists():
        cp = CheckpointStore(settings.checkpoint_db)
        rows = cp.list_progress()
        if rows:
            cp_table = Table(title="Ingestion Checkpoints", show_header=True)
            cp_table.add_column("Title")
            cp_table.add_column("Progress", justify="right")
            cp_table.add_column("Status")
            for row in rows[:15]:
                cp_table.add_row(
                    str(row["title"]),
                    f"{row['completed_count']}/{row['total_chunks']}",
                    str(row["status"]),
                )
            console.print(cp_table)


@app.command("init")
def init_storage_cmd(
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
    skip_falkordb: bool = typer.Option(
        False, "--skip-falkordb", help="Initialize only local SQLite DBs and buffer directories."
    ),
    reindex: bool = typer.Option(
        False, "--reindex", help="Rebuild local SQLite embeddings from FalkorDB after init."
    ),
    clear_cache: bool = typer.Option(
        False, "--clear-cache", help="Clear temporary video/caption/frame files in watch_cache."
    ),
    reset_sqlite: bool = typer.Option(
        False,
        "--reset-sqlite",
        help="Delete and recreate fresh empty SQLite DBs (checkpoints, embeddings, agent_runs).",
    ),
    reset_graph: bool = typer.Option(
        False, "--reset-graph", help="Delete and recreate the FalkorDB graph + schema indexes."
    ),
    reset_stories: bool = typer.Option(
        False, "--reset-stories", help="Delete all local Story Project workspaces under data/stories."
    ),
    reset_all: bool = typer.Option(
        False,
        "--reset-all",
        help="Reset FalkorDB graph, all SQLite DBs, and watch_cache buffer (keeps data/stories).",
    ),
    check_llm: bool = typer.Option(
        True, "--check-llm/--no-check-llm", help="Verify Ingestion & Storyteller LLM connectivity."
    ),
    yes: bool = typer.Option(
        False, "-y", "--yes", help="Confirm destructive reset flags without interactive prompt."
    ),
) -> None:
    """Initialize (or reset) FalkorDB indexes, SQLite databases, and local buffers for a host/VM."""
    do_reset_graph = reset_graph or reset_all
    do_reset_sqlite = reset_sqlite or reset_all
    do_clear_cache = clear_cache or reset_all

    destructive: list[str] = []
    if do_reset_graph and not skip_falkordb:
        destructive.append("FalkorDB graph")
    if do_reset_sqlite:
        destructive.append("SQLite DBs (checkpoints, embeddings, agent_runs)")
    if reset_stories:
        destructive.append("Story Projects directory (data/stories)")

    if destructive and not yes:
        confirmed = typer.confirm(
            "This will permanently wipe: " + ", ".join(destructive) + ". Proceed?",
            default=False,
        )
        if not confirmed:
            console.print("[dim]Cancelled.[/dim]")
            return

    settings = _build_settings(graph_name=graph)
    report = initialize_storage(
        settings,
        reset_graph=do_reset_graph,
        reset_sqlite=do_reset_sqlite,
        clear_cache=do_clear_cache,
        reset_stories=reset_stories,
        skip_falkordb=skip_falkordb,
        reindex_embeddings=reindex,
        check_llm=check_llm,
    )

    tbl = Table(title="Comprehender Storage & Service Initialization", show_header=True)
    tbl.add_column("Component", style="bold")
    tbl.add_column("Status")
    tbl.add_column("Target", style="cyan")
    tbl.add_column("Details")
    styles = {
        "ok": "[green]OK[/green]",
        "skipped": "[yellow]SKIPPED[/yellow]",
        "error": "[red]ERROR[/red]",
    }
    for step in report.steps:
        tbl.add_row(step.component, styles.get(step.status, step.status), step.target, step.detail)
    console.print(tbl)

    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def ingest(
    target: str = typer.Argument(
        ...,
        help="Path to a file (.txt, .md, .pdf, .epub), a folder of documents, or an HTTP(S) URL.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run extraction without writing to FalkorDB or updating checkpoints.",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume from saved chunk checkpoints if available.",
    ),
    summarize: bool = typer.Option(
        True,
        "--summarize/--no-summarize",
        help="Synthesize touched Character & World summaries after ingestion.",
    ),
    output_json: Annotated[
        Path | None,
        typer.Option(
            "--output-json",
            help="Optional path to save dry-run extracted JSON.",
        ),
    ] = None,
    model: str | None = typer.Option(None, "--model", help="Override Ollama model name."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
    chunk_words: int | None = typer.Option(None, "--chunk-words", help="Override max words per chunk."),
    lang: str | None = typer.Option(
        None,
        "--lang",
        help="Output language for extracted fields & summaries (auto, ja, en).",
    ),
    world: str | None = typer.Option(
        None,
        "--world",
        help="Assign ingested document(s) to a named World in FalkorDB (defaults to document title).",
    ),
) -> None:
    """Ingest a document, directory, or URL into FalkorDB using local Gemma 4."""
    settings = _build_settings(
        model=model,
        graph_name=graph,
        chunk_words=chunk_words,
        output_language=lang,
    )
    llm = OllamaOpenAIClient(settings)
    db = None if dry_run else FalkorGraphStore(settings)
    checkpoints = None if dry_run else CheckpointStore(settings.checkpoint_db)

    if db is not None:
        ok, msg = db.check_health()
        if not ok:
            console.print(f"[red]FalkorDB connection failed:[/red] {msg}")
            raise typer.Exit(code=1)

    try:
        docs = load_sources(target)
    except Exception as exc:
        console.print(f"[red]Failed to load '{target}':[/red] {exc}")
        raise typer.Exit(code=1) from exc

    pipeline = ExtractionPipeline(
        llm=llm,
        settings=settings,
        graph=db,
        checkpoints=checkpoints,
    )

    all_dry_run_payloads: list[dict[str, object]] = []
    for doc in docs:
        mode_tag = "[yellow]DRY RUN[/yellow]" if dry_run else "[green]LIVE[/green]"
        console.print(
            Panel.fit(
                f"[bold]{doc.title}[/bold]\nSource ID: `{doc.source_id}` | Location: {doc.location}",
                title=f"Ingesting ({mode_tag})",
            )
        )

        def _on_start(idx: int, total: int) -> None:
            console.print(f"  [cyan]→ Chunk {idx + 1}/{total}[/cyan]: extracting cast, relationships, world & archetypes...")

        def _on_skip(idx: int, total: int) -> None:
            console.print(f"  [dim]↷ Chunk {idx + 1}/{total}: skipped (checkpointed)[/dim]")

        def _on_done(idx: int, total: int, result: object) -> None:
            from comprehender.models import ChunkExtraction

            assert isinstance(result, ChunkExtraction)
            console.print(
                f"  [green]✓ Chunk {idx + 1}/{total}[/green]: "
                f"{len(result.cast.characters)} chars, "
                f"{len(result.cast.organizations)} orgs, "
                f"{len(result.relationships.relationships)} rels, "
                f"{len(result.world.locations)} locs, "
                f"{len(result.world.events)} events, "
                f"{len(result.world.world_elements)} world elements"
            )

        report = pipeline.ingest_document(
            doc,
            world_name=world,
            dry_run=dry_run,
            resume=resume,
            on_chunk_start=_on_start,
            on_chunk_skip=_on_skip,
            on_chunk_done=_on_done,
        )

        summary_table = Table(title=f"Ingestion Summary: {doc.title}")
        summary_table.add_column("Metric", style="bold")
        summary_table.add_column("Value", justify="right")
        summary_table.add_row("Chunks Processed", f"{report.processed_chunks}/{report.total_chunks}")
        summary_table.add_row("Chunks Skipped (Resume)", str(report.skipped_chunks))
        summary_table.add_row("Characters Touched", str(len(report.characters_touched)))
        summary_table.add_row("Organizations Touched", str(len(report.organizations_touched)))
        summary_table.add_row("Locations Touched", str(len(report.locations_touched)))
        summary_table.add_row("Events Touched", str(len(report.events_touched)))
        summary_table.add_row("World Elements Touched", str(len(report.world_elements_touched)))
        summary_table.add_row("Relationships Upserted", str(report.relationships_upserted))
        summary_table.add_row("Classifications Upserted", str(report.classifications_upserted))
        console.print(summary_table)

        if dry_run:
            all_dry_run_payloads.append(
                {
                    "source_id": doc.source_id,
                    "title": doc.title,
                    "chunks": [c.model_dump() for c in report.dry_run_extractions],
                }
            )
        elif summarize and db is not None and report.processed_chunks > 0:
            summarizer = Summarizer(db, llm, output_language=settings.output_language)
            console.print("[cyan]Synthesizing updated Character & World summaries...[/cyan]")
            for char_id in sorted(report.characters_touched):
                try:
                    summarizer.summarize_character(char_id, refresh=True)
                except Exception as exc:  # noqa: BLE001
                    console.print(f"  [yellow]Warning:[/yellow] character summary failed for {char_id}: {exc}")
            try:
                summarizer.summarize_world(source_query=doc.source_id, refresh=True)
                if report.world_id:
                    summarizer.summarize_world(world_query=report.world_id, refresh=True)
                summarizer.summarize_world(source_query=None, refresh=True)
                console.print("[green]✓ Character & World summaries updated in FalkorDB.[/green]")
            except Exception as exc:  # noqa: BLE001
                console.print(f"  [yellow]Warning:[/yellow] world summary failed: {exc}")

        if not dry_run and db is not None and report.processed_chunks > 0:
            search_idx = HybridSearchIndex(settings.embedding_db, settings.embedding_model)
            search_idx.index_graph(db, llm, world_id=report.world_id)

    if dry_run:
        if output_json:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(
                json.dumps(all_dry_run_payloads, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            console.print(f"[green]Saved dry-run JSON to {output_json}[/green]")
        else:
            console.print_json(json.dumps(all_dry_run_payloads, ensure_ascii=False))


@app.command()
def watch(
    target: str = typer.Argument(
        ...,
        help="YouTube video URL or local video file (.mp4, .mkv, .webm) to watch and analyze.",
    ),
    visual: bool = typer.Option(
        True,
        "--visual/--no-visual",
        help="Extract keyframes via ffmpeg and run Gemma 4 vision analysis per window.",
    ),
    frames_per_window: int | None = typer.Option(
        None,
        "--frames-per-window",
        min=1,
        max=8,
        help="Number of sampled keyframes to analyze per narrative window.",
    ),
    window_seconds: int | None = typer.Option(
        None,
        "--window-seconds",
        min=30,
        max=1800,
        help="Target duration (seconds) for each timestamped transcript+visual chunk.",
    ),
    sub_lang: str | None = typer.Option(
        None,
        "--sub-lang",
        help="Preferred caption/subtitle language code (e.g., ja, en). Defaults to video's language.",
    ),
    lang: str | None = typer.Option(
        None,
        "--lang",
        help="Output language for extracted entities & summaries (auto, ja, en).",
    ),
    start: float | None = typer.Option(
        None,
        "--start",
        min=0.0,
        help="Optional start timestamp in seconds (for partial watching/testing).",
    ),
    end: float | None = typer.Option(
        None,
        "--end",
        min=1.0,
        help="Optional end timestamp in seconds (for partial watching/testing).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run multimodal extraction without writing to FalkorDB or updating checkpoints.",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume from saved per-window checkpoints if available.",
    ),
    summarize: bool = typer.Option(
        True,
        "--summarize/--no-summarize",
        help="Synthesize touched Character & World summaries after watching.",
    ),
    use_cache: bool = typer.Option(
        True,
        "--cache/--no-cache",
        help="Reuse downloaded captions/video in data/watch_cache across resumed runs.",
    ),
    output_json: Annotated[
        Path | None,
        typer.Option(
            "--output-json",
            help="Optional path to save dry-run extracted JSON.",
        ),
    ] = None,
    model: str | None = typer.Option(None, "--model", help="Override Ollama model name."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
    world: str | None = typer.Option(
        None,
        "--world",
        help="Assign watched video(s) to a named World in FalkorDB (defaults to video title).",
    ),
    max_videos: int | None = typer.Option(
        None,
        "--max-videos",
        min=1,
        help="Maximum videos to watch when target is a YouTube playlist/channel or video folder.",
    ),
    playlist: bool = typer.Option(
        False,
        "--playlist",
        help="Force playlist expansion even for watch?v=...&list=... URLs.",
    ),
) -> None:
    """Watch a YouTube video, playlist/channel, or local video(s) (transcript + keyframes + Gemma 4 vision)."""
    settings = _build_settings(model=model, graph_name=graph, output_language=lang)
    llm = OllamaOpenAIClient(settings)
    db = None if dry_run else FalkorGraphStore(settings)
    checkpoints = None if dry_run else CheckpointStore(settings.checkpoint_db)

    if db is not None:
        ok, msg = db.check_health()
        if not ok:
            console.print(f"[red]FalkorDB connection failed:[/red] {msg}")
            raise typer.Exit(code=1)

    effective_frames = frames_per_window or settings.watch_frames_per_window
    video_targets = expand_video_targets(target, max_videos=max_videos, force_playlist=playlist)
    if len(video_targets) > 1:
        console.print(f"[cyan]Expanded playlist/folder into {len(video_targets)} video(s).[/cyan]")

    all_dry_payloads: list[dict[str, object]] = []
    for vid_idx, single_target in enumerate(video_targets, start=1):
        if len(video_targets) > 1:
            console.print(f"\n[bold cyan]=== Video {vid_idx}/{len(video_targets)}: {single_target} ===[/bold cyan]")
        try:
            watched = prepare_watched_video(
                single_target,
                settings=settings,
                sub_lang=sub_lang,
                visual=visual,
                window_seconds=window_seconds,
                start_sec=start,
                end_sec=end,
                use_cache=use_cache,
                on_status=lambda m: console.print(f"[cyan]•[/cyan] {m}"),
            )
        except Exception as exc:
            console.print(f"[red]Failed to prepare video '{single_target}':[/red] {exc}")
            if len(video_targets) == 1:
                raise typer.Exit(code=1) from exc
            continue

        mode_tag = "[yellow]DRY RUN[/yellow]" if dry_run else "[green]LIVE[/green]"
        vis_tag = f"ON ({effective_frames} frames/window)" if visual else "OFF (transcript only)"
        console.print(
            Panel.fit(
                f"[bold]{watched.title}[/bold]\n"
                f"Source ID: `{watched.document.source_id}` | Duration: {format_timestamp(watched.duration_sec)} | "
                f"Windows: {len(watched.windows)}\n"
                f"Transcript: {watched.transcript_source} | Visual: {vis_tag} | Output Lang: {settings.output_language}",
                title=f"Watching ({mode_tag})",
            )
        )

        windows_by_idx = {w.index: w for w in watched.windows}

        def _on_visual_done(window: object, frame_count: int, notes: object) -> None:
            from comprehender.models import VisualSceneNotes
            from comprehender.watcher import VideoWindow

            assert isinstance(window, VideoWindow)
            assert isinstance(notes, VisualSceneNotes)
            span = f"{format_timestamp(window.start_sec)}–{format_timestamp(window.end_sec)}"
            preview = (notes.scene_summary or notes.setting_and_atmosphere or "no visual notes")[:90]
            console.print(
                f"    [magenta]👁 Vision ({span}, {frame_count} frame(s)):[/magenta] {preview}"
            )

        enrich_chunk = (
            make_visual_chunk_enricher(
                watched,
                llm,
                output_language=settings.output_language,
                frames_per_window=effective_frames,
                on_visual_done=_on_visual_done,
            )
            if visual
            else make_visual_chunk_enricher(
                watched,
                llm,
                output_language=settings.output_language,
                frames_per_window=0,
            )
        )

        asr_note = (
            "This text combines visual scene notes with speech-recognition captions (ASR). "
            "Unify visual character descriptions (e.g., 黒髪の男性), first-person narrator references (俺/私), "
            "and phonetic homophones of names (e.g., 翔 / ショウ / ショー / 昭和) into a single canonical Character "
            "entry whenever they refer to the same person, listing variants in `aliases`."
            if ("auto_captions" in watched.transcript_source or "whisper" in watched.transcript_source)
            else (
                "Unify visual character descriptions from `[VISUAL SCENE NOTES]` with named characters "
                "or first-person narrator references in `[NARRATION TRANSCRIPT]` when they refer to the same person."
            )
        )

        def _on_start(idx: int, total: int, _wmap: dict[int, object] = windows_by_idx) -> None:
            win = _wmap.get(idx)
            span = (
                f" [{format_timestamp(win.start_sec)}–{format_timestamp(win.end_sec)}]"  # type: ignore[attr-defined]
                if win
                else ""
            )
            console.print(
                f"  [cyan]→ Window {idx + 1}/{total}{span}[/cyan]: "
                "analyzing visuals, cast, relationships, world & archetypes..."
            )

        def _on_skip(idx: int, total: int) -> None:
            console.print(f"  [dim]↷ Window {idx + 1}/{total}: skipped (checkpointed)[/dim]")

        def _on_done(idx: int, total: int, result: object) -> None:
            from comprehender.models import ChunkExtraction

            assert isinstance(result, ChunkExtraction)
            console.print(
                f"  [green]✓ Window {idx + 1}/{total}[/green]: "
                f"{len(result.cast.characters)} chars, "
                f"{len(result.cast.organizations)} orgs, "
                f"{len(result.relationships.relationships)} rels, "
                f"{len(result.world.locations)} locs, "
                f"{len(result.world.events)} events, "
                f"{len(result.world.world_elements)} world elements"
            )

        pipeline = ExtractionPipeline(
            llm=llm,
            settings=settings,
            graph=db,
            checkpoints=checkpoints,
        )

        report = pipeline.ingest_document(
            watched.document,
            world_name=world,
            dry_run=dry_run,
            resume=resume,
            chunks_override=watched.chunks,
            enrich_chunk=enrich_chunk,
            extra_context_note=asr_note,
            on_chunk_start=_on_start,
            on_chunk_skip=_on_skip,
            on_chunk_done=_on_done,
        )

        summary_table = Table(title=f"Watch Summary: {watched.title}")
        summary_table.add_column("Metric", style="bold")
        summary_table.add_column("Value", justify="right")
        summary_table.add_row("World", str(report.world_name or ""))
        summary_table.add_row("Windows Processed", f"{report.processed_chunks}/{report.total_chunks}")
        summary_table.add_row("Windows Skipped (Resume)", str(report.skipped_chunks))
        summary_table.add_row("Characters Touched", str(len(report.characters_touched)))
        summary_table.add_row("Organizations Touched", str(len(report.organizations_touched)))
        summary_table.add_row("Locations Touched", str(len(report.locations_touched)))
        summary_table.add_row("Events Touched", str(len(report.events_touched)))
        summary_table.add_row("World Elements Touched", str(len(report.world_elements_touched)))
        summary_table.add_row("Relationships Upserted", str(report.relationships_upserted))
        summary_table.add_row("Classifications Upserted", str(report.classifications_upserted))
        console.print(summary_table)

        if dry_run:
            all_dry_payloads.append(
                {
                    "source_id": watched.document.source_id,
                    "title": watched.title,
                    "transcript_source": watched.transcript_source,
                    "visual_enabled": visual,
                    "windows": [
                        {
                            "index": w.index,
                            "start_sec": w.start_sec,
                            "end_sec": w.end_sec,
                            "extraction": report.dry_run_extractions[i].model_dump(),
                        }
                        for i, w in enumerate(watched.windows)
                        if i < len(report.dry_run_extractions)
                    ],
                }
            )
        elif summarize and db is not None and report.processed_chunks > 0:
            summarizer = Summarizer(db, llm, output_language=settings.output_language)
            console.print("[cyan]Synthesizing updated Character & World summaries...[/cyan]")
            for char_id in sorted(report.characters_touched):
                try:
                    summarizer.summarize_character(char_id, refresh=True)
                except Exception as exc:  # noqa: BLE001
                    console.print(f"  [yellow]Warning:[/yellow] character summary failed for {char_id}: {exc}")
            try:
                summarizer.summarize_world(source_query=watched.document.source_id, refresh=True)
                if report.world_id:
                    summarizer.summarize_world(world_query=report.world_id, refresh=True)
                summarizer.summarize_world(source_query=None, refresh=True)
                console.print("[green]✓ Character & World summaries updated in FalkorDB.[/green]")
            except Exception as exc:  # noqa: BLE001
                console.print(f"  [yellow]Warning:[/yellow] world summary failed: {exc}")

        if not dry_run and db is not None and report.processed_chunks > 0:
            search_idx = HybridSearchIndex(settings.embedding_db, settings.embedding_model)
            search_idx.index_graph(db, llm, world_id=report.world_id)

    if dry_run:
        if output_json:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(
                json.dumps(all_dry_payloads, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            console.print(f"[green]Saved dry-run JSON to {output_json}[/green]")
        else:
            console.print_json(json.dumps(all_dry_payloads, ensure_ascii=False))


@summarize_app.command("character")
def summarize_character(
    name: str = typer.Argument(..., help="Character name, alias, or node ID."),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Re-synthesize the character dossier using Gemma 4 even if cached.",
    ),
    export: Annotated[
        Path | None,
        typer.Option(
            "--export",
            help="Write the Markdown dossier to a file.",
        ),
    ] = None,
    model: str | None = typer.Option(None, "--model", help="Override Ollama model name."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
    lang: str | None = typer.Option(
        None,
        "--lang",
        help="Output language for synthesized dossier (auto, ja, en).",
    ),
) -> None:
    """View or export a structured Markdown dossier for a Character."""
    settings = _build_settings(model=model, graph_name=graph, output_language=lang)
    db = FalkorGraphStore(settings)
    llm = OllamaOpenAIClient(settings)
    summarizer = Summarizer(db, llm, output_language=settings.output_language)

    try:
        markdown_text, _ = summarizer.summarize_character(name, refresh=refresh)
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(Markdown(markdown_text))
    if export:
        export.parent.mkdir(parents=True, exist_ok=True)
        export.write_text(markdown_text, encoding="utf-8")
        console.print(f"\n[green]Exported character dossier to {export}[/green]")


@summarize_app.command("world")
def summarize_world(
    world: str | None = typer.Option(
        None,
        "--world",
        help="Optional World ID or name to scope the world summary.",
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        help="Optional Source ID or title substring to scope the world summary.",
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Re-synthesize the world summary using Gemma 4 even if cached.",
    ),
    export: Annotated[
        Path | None,
        typer.Option(
            "--export",
            help="Write the Markdown world summary to a file.",
        ),
    ] = None,
    model: str | None = typer.Option(None, "--model", help="Override Ollama model name."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
    lang: str | None = typer.Option(
        None,
        "--lang",
        help="Output language for synthesized world summary (auto, ja, en).",
    ),
) -> None:
    """View or export a structured Markdown World Summary (global, per-World, or per-Source)."""
    settings = _build_settings(model=model, graph_name=graph, output_language=lang)
    db = FalkorGraphStore(settings)
    llm = OllamaOpenAIClient(settings)
    summarizer = Summarizer(db, llm, output_language=settings.output_language)

    try:
        markdown_text, _ = summarizer.summarize_world(
            source_query=source, world_query=world, refresh=refresh
        )
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(Markdown(markdown_text))
    if export:
        export.parent.mkdir(parents=True, exist_ok=True)
        export.write_text(markdown_text, encoding="utf-8")
        console.print(f"\n[green]Exported world summary to {export}[/green]")


@app.command("list")
def list_entities(
    kind: str = typer.Argument(
        ...,
        help="Node kind: worlds, characters, organizations, locations, events, world-elements, archetypes, society-types, sources.",
    ),
    limit: int = typer.Option(50, "--limit", min=1, max=500),
    world: str | None = typer.Option(None, "--world", help="Filter results to a specific World name or ID."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """List nodes stored in the FalkorDB graph."""
    settings = _build_settings(graph_name=graph)
    db = FalkorGraphStore(settings)
    world_id: str | None = None
    if world:
        w = db.find_world(world)
        if not w:
            console.print(f"[red]World not found:[/red] {world}")
            raise typer.Exit(code=1)
        world_id = str(w["id"])
    try:
        rows = db.list_nodes(kind, limit=limit, world_id=world_id)
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not rows:
        console.print(f"[dim]No {kind} found in graph '{settings.falkordb_graph}'.[/dim]")
        return

    table = Table(title=f"{kind.title()} ({len(rows)})")
    if kind.lower() == "worlds":
        table.add_column("ID", style="dim")
        table.add_column("World", style="bold cyan")
        table.add_column("Origin")
        table.add_column("Genre / Tone")
        table.add_column("Sources", justify="right")
        table.add_column("Chars", justify="right")
        table.add_column("Events", justify="right")
        table.add_column("Summary")
        for r in rows:
            gt = " / ".join(x for x in [r.get("genre"), r.get("tone")] if x)
            table.add_row(
                str(r["id"]),
                str(r["name"]),
                str(r.get("origin", "ingested")),
                gt,
                str(r.get("source_count", 0)),
                str(r.get("character_count", 0)),
                str(r.get("event_count", 0)),
                str(r.get("summary", ""))[:80],
            )
    elif kind.lower() == "characters":
        table.add_column("Name", style="bold cyan")
        table.add_column("Society Types")
        table.add_column("Archetypes", style="magenta")
        table.add_column("Status")
        table.add_column("Summary")
        for r in rows:
            table.add_row(
                str(r["name"]),
                ", ".join(r.get("society_types", [])),
                ", ".join(r.get("archetypes", [])),
                str(r.get("status", "")),
                str(r.get("summary", ""))[:100],
            )
    elif kind.lower() == "society-types":
        table.add_column("Society Type", style="bold cyan")
        table.add_column("Archetype", style="magenta")
        table.add_column("Characters", justify="right")
        table.add_column("Description")
        for r in rows:
            table.add_row(
                str(r["name"]),
                str(r.get("archetype", "")),
                str(r.get("character_count", 0)),
                str(r.get("description", ""))[:100],
            )
    elif kind.lower() == "archetypes":
        table.add_column("Archetype", style="bold magenta")
        table.add_column("Society Types", justify="right")
        table.add_column("Characters", justify="right")
        table.add_column("Description")
        for r in rows:
            table.add_row(
                str(r["name"]),
                str(r.get("society_type_count", 0)),
                str(r.get("character_count", 0)),
                str(r.get("description", ""))[:100],
            )
    elif kind.lower() == "sources":
        table.add_column("ID", style="dim")
        table.add_column("Title", style="bold cyan")
        table.add_column("Type")
        table.add_column("Chunks", justify="right")
        table.add_column("Location")
        for r in rows:
            table.add_row(
                str(r.get("id", "")),
                str(r.get("title", "")),
                str(r.get("source_type", "")),
                str(r.get("chunk_count", 0)),
                str(r.get("location", ""))[:60],
            )
    else:
        table.add_column("Name", style="bold cyan")
        table.add_column("Type / Category")
        table.add_column("Summary")
        for r in rows:
            cat = r.get("org_type") or r.get("location_type") or r.get("category") or r.get("timeframe") or ""
            table.add_row(
                str(r.get("name", "")),
                str(cat),
                str(r.get("summary", ""))[:120],
            )
    console.print(table)


@app.command()
def consolidate(
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Preview proposed Archetype and SocietyType merges without modifying FalkorDB.",
    ),
    model: str | None = typer.Option(None, "--model", help="Override Ollama model name."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """Consolidate near-duplicate emergent Archetypes and SocietyTypes in FalkorDB."""
    settings = _build_settings(model=model, graph_name=graph)
    db = FalkorGraphStore(settings)
    llm = OllamaOpenAIClient(settings)
    consolidator = Consolidator(db, llm)

    try:
        report = consolidator.consolidate_taxonomy(dry_run=dry_run)
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not report.archetype_merges and not report.society_type_merges:
        console.print("[green]No duplicate Archetypes or SocietyTypes found.[/green]")
        return

    action = "Proposed" if dry_run else "Applied"
    table = Table(title=f"{action} Taxonomy Consolidations")
    table.add_column("Kind", style="bold")
    table.add_column("Duplicate", style="yellow")
    table.add_column("Canonical", style="green")
    table.add_column("Reason")
    for dup, can, reason in report.archetype_merges:
        table.add_row("Archetype", dup, can, reason)
    for dup, can, reason in report.society_type_merges:
        table.add_row("SocietyType", dup, can, reason)
    console.print(table)


@app.command()
def merge(
    label: str = typer.Argument(
        ...,
        help=f"Entity label ({', '.join(sorted(ENTITY_LABELS))}).",
    ),
    source_name: str = typer.Argument(..., help="Duplicate entity name or ID to fold into target."),
    target_name: str = typer.Argument(..., help="Canonical target entity name or ID to keep."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """Manually merge one entity node into another in FalkorDB."""
    settings = _build_settings(graph_name=graph)
    db = FalkorGraphStore(settings)
    try:
        src_resolved, tgt_resolved = db.merge_entities(label, source_name, target_name)
    except Exception as exc:
        console.print(f"[red]Merge failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Merged {label}[/green] [yellow]{src_resolved}[/yellow] → [bold cyan]{tgt_resolved}[/bold cyan]"
    )


# ---------------------------------------------------------------------------
# Batch Collection, Hybrid Search, Reindex & Local Web Studio
# ---------------------------------------------------------------------------


@app.command()
def batch(
    manifest_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help="Path to a YAML manifest listing Worlds, books, folders, URLs, and YouTube playlists.",
        ),
    ],
    dry_run: bool = typer.Option(False, "--dry-run", help="Run extraction without writing to FalkorDB."),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Resume from saved chunk checkpoints."),
    summarize: bool = typer.Option(
        True, "--summarize/--no-summarize", help="Synthesize World & Character summaries after each World."
    ),
    model: str | None = typer.Option(None, "--model", help="Override Ollama model name."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """Ingest many books and YouTube videos/playlists into named Worlds from a YAML manifest."""
    settings = _build_settings(model=model, graph_name=graph)
    manifest = load_batch_manifest(manifest_path)
    llm = OllamaOpenAIClient(settings)
    db = None if dry_run else FalkorGraphStore(settings)
    checkpoints = None if dry_run else CheckpointStore(settings.checkpoint_db)

    if db is not None:
        ok, msg = db.check_health()
        if not ok:
            console.print(f"[red]FalkorDB connection failed:[/red] {msg}")
            raise typer.Exit(code=1)

    ingestor = BatchIngestor(settings, llm=llm, graph=db, checkpoints=checkpoints)
    report = ingestor.run_manifest(
        manifest,
        base_dir=manifest_path.parent.resolve(),
        dry_run=dry_run,
        resume=resume,
        summarize=summarize,
        on_status=lambda m: console.print(f"[cyan]•[/cyan] {m}"),
    )

    table = Table(title="Batch Ingestion Summary")
    table.add_column("World", style="bold cyan")
    table.add_column("Kind")
    table.add_column("Target")
    table.add_column("Status")
    table.add_column("Chunks", justify="right")
    for item in report.items:
        st = "[green]OK[/green]" if item.status == "ok" else f"[red]ERROR[/red]: {item.error[:60]}"
        table.add_row(item.world_name, item.kind, item.target[:55], st, str(item.chunks_processed))
    console.print(table)
    console.print(
        f"[bold]Batch finished:[/bold] {report.succeeded} succeeded, {report.failed} failed, "
        f"{report.indexed_vectors} new search vectors indexed."
    )


@app.command()
def search(
    query: str = typer.Argument("", help="Search phrase (semantic + lexical); omit to browse with filters."),
    kind: str | None = typer.Option(
        None,
        "--kind",
        help="Comma-separated filter: world, character, event, location, organization, world-element.",
    ),
    world: str | None = typer.Option(None, "--world", help="Filter by World name or ID."),
    archetype: str | None = typer.Option(None, "--archetype", help="Filter Characters by Archetype."),
    society_type: str | None = typer.Option(None, "--society-type", help="Filter Characters by Society Type."),
    limit: int = typer.Option(20, "--limit", min=1, max=200),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """Hybrid semantic + graph search across Worlds, Characters, Events, Locations, and Organizations."""
    settings = _build_settings(graph_name=graph)
    db = FalkorGraphStore(settings)
    llm = OllamaOpenAIClient(settings)
    world_id: str | None = None
    if world:
        w = db.find_world(world)
        if not w:
            console.print(f"[red]World not found:[/red] {world}")
            raise typer.Exit(code=1)
        world_id = str(w["id"])

    labels = [k.strip() for k in kind.split(",") if k.strip()] if kind else None
    idx = HybridSearchIndex(settings.embedding_db, settings.embedding_model)
    hits = idx.search(
        db,
        query,
        llm=llm,
        labels=labels,
        world_id=world_id,
        archetype=archetype,
        society_type=society_type,
        limit=limit,
    )
    if not hits:
        console.print("[dim]No matching items found.[/dim]")
        return

    table = Table(title=f"Search Results ({len(hits)})")
    table.add_column("ID", style="dim")
    table.add_column("Kind", style="magenta")
    table.add_column("Name", style="bold cyan")
    table.add_column("World")
    table.add_column("Score", justify="right")
    table.add_column("Summary")
    for h in hits:
        table.add_row(
            h.id,
            h.label,
            h.name,
            h.world_name,
            f"{h.score:.2f} ({h.match_mode})",
            h.summary[:90],
        )
    console.print(table)


@app.command()
def reindex(
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """Migrate any untagged legacy nodes to Default World and rebuild the hybrid search embedding index."""
    settings = _build_settings(graph_name=graph)
    db = FalkorGraphStore(settings)
    llm = OllamaOpenAIClient(settings)
    ok, msg = db.check_health()
    if not ok:
        console.print(f"[red]FalkorDB connection failed:[/red] {msg}")
        raise typer.Exit(code=1)

    db.ensure_indexes()
    migrated = db.ensure_default_world_migration()
    idx = HybridSearchIndex(settings.embedding_db, settings.embedding_model)
    stats = idx.index_graph(db, llm)
    console.print(
        f"[green]✓ Reindex complete:[/green] {migrated} legacy node(s) migrated to Default World; "
        f"{stats['total_docs']} searchable docs ({stats['indexed_vectors']} new vectors, "
        f"{stats['skipped_cached']} cached)."
    )


@app.command()
def studio(
    host: str | None = typer.Option(None, "--host", help="Bind host (default from settings: 127.0.0.1)."),
    port: int | None = typer.Option(None, "--port", help="Bind port (default from settings: 8765)."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
    model: str | None = typer.Option(None, "--model", help="Override Storyteller LLM model name."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open the browser."),
) -> None:
    """Launch the local Comprehender Story Studio web UI (FastAPI)."""
    import os
    import shutil
    import subprocess
    import sys
    import threading
    import webbrowser

    import uvicorn

    from comprehender.studio.server import create_studio_app

    settings = _build_settings(graph_name=graph)
    if model:
        settings = settings.model_copy(update={"story_llm_model": model})
    bind_host = host or settings.studio_host
    bind_port = port or settings.studio_port
    url = f"http://{bind_host}:{bind_port}"
    console.print(
        Panel.fit(
            f"[bold green]Comprehender Story Studio[/bold green]\n"
            f"URL: [cyan]{url}[/cyan]\n"
            f"Graph: `{settings.falkordb_graph}` | Story LLM: `{settings.for_story_llm().llm_model}`",
            title="Starting Local Studio",
        )
    )
    has_gui = sys.platform != "linux" or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    if not no_browser and has_gui:
        def _open_quietly() -> None:
            opener = shutil.which("xdg-open") if sys.platform == "linux" else None
            if opener:
                subprocess.Popen(
                    [opener, url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            else:
                webbrowser.open(url)

        timer = threading.Timer(0.8, _open_quietly)
        timer.daemon = True
        timer.start()
    web_app = create_studio_app(settings)
    uvicorn.run(web_app, host=bind_host, port=bind_port)


# ---------------------------------------------------------------------------
# Storyteller Agent CLI (`comprehender story ...`)
# ---------------------------------------------------------------------------


def _make_orchestrator(
    *,
    graph_name: str | None = None,
    story_model: str | None = None,
) -> StoryOrchestrator:
    settings = _build_settings(graph_name=graph_name)
    if story_model:
        settings = settings.model_copy(update={"story_llm_model": story_model})
    db = FalkorGraphStore(settings)
    return StoryOrchestrator(settings, graph=db)


@story_app.command("list")
def story_list() -> None:
    """List all local Story Projects under data/stories/."""
    settings = Settings()
    store = StoryProjectStore(settings.stories_dir)
    projects = store.list_projects()
    if not projects:
        console.print("[dim]No story projects yet. Create one with `comprehender story new` or `comprehender studio`.[/dim]")
        return
    table = Table(title=f"Story Projects ({len(projects)})")
    table.add_column("Slug", style="bold cyan")
    table.add_column("Title")
    table.add_column("Format")
    table.add_column("World")
    table.add_column("Progress", justify="right")
    for p in projects:
        table.add_row(
            p["slug"],
            p["title"],
            p["format"],
            p.get("primary_world_name", ""),
            f"{p['drafted_scenes']}/{p['total_scenes']} scenes",
        )
    console.print(table)


@story_app.command("new")
def story_new(
    title: str = typer.Argument(..., help="Title of the new story."),
    slug: str | None = typer.Option(None, "--slug", help="Optional custom slug."),
    world: str | None = typer.Option(None, "--world", help="Primary World name or ID from FalkorDB."),
    character: Annotated[
        list[str] | None,
        typer.Option(
            "--character", "-c", help="Character name/ID from DB (repeatable; optional ':role' suffix)."
        ),
    ] = None,
    event: Annotated[
        list[str] | None,
        typer.Option(
            "--event", "-e", help="Event name/ID from DB (repeatable; optional ':placement' suffix)."
        ),
    ] = None,
    storyline: str = typer.Option("", "--storyline", help="Your plot/storyline description."),
    fmt: Annotated[
        StoryFormat,
        typer.Option("--format", help="short_story, novel, light_novel, or narration_script."),
    ] = "short_story",
    remix: Annotated[
        RemixMode,
        typer.Option("--remix", help="harmonized_adaptation, portal_crossover, or faithful."),
    ] = "harmonized_adaptation",
    pov: Annotated[
        POVMode,
        typer.Option("--pov", help="third_limited, first_person, or omniscient."),
    ] = "third_limited",
    tone: str = typer.Option("dramatic and immersive", "--tone"),
    lang: str = typer.Option("auto", "--lang", help="Output language: auto, en, ja."),
    chapters: int = typer.Option(3, "--chapters", min=1, max=50),
    scenes_per_chapter: int = typer.Option(2, "--scenes-per-chapter", min=1, max=10),
    words_per_scene: int = typer.Option(900, "--words-per-scene", min=250, max=5000),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Create a new StoryBrief (`data/stories/<slug>/brief.yaml`) from picked DB elements & storyline."""
    orch = _make_orchestrator(graph_name=graph)

    picked_chars: list[PickedCharacter] = []
    for raw in character or []:
        name_part, _, role_part = raw.partition(":")
        name_part = name_part.strip()
        role_part = role_part.strip() or ("protagonist" if not picked_chars else "supporting")
        cid = orch.graph.find_entity_id("Character", name_part) if orch.graph.check_health()[0] else None
        picked_chars.append(
            PickedCharacter(entity_id=cid, name=name_part, role_in_story=role_part)
        )

    picked_events: list[PickedEvent] = []
    for raw in event or []:
        name_part, _, hint_part = raw.partition(":")
        name_part = name_part.strip()
        hint_part = hint_part.strip() or "any"
        eid = orch.graph.find_entity_id("Event", name_part) if orch.graph.check_health()[0] else None
        picked_events.append(
            PickedEvent(entity_id=eid, name=name_part, placement_hint=hint_part)
        )

    brief = StoryBrief(
        slug=slugify(slug or title),
        title=title,
        format=fmt,
        remix_mode=remix,
        language=lang,
        tone=tone,
        pov=pov,
        target_chapters=chapters,
        scenes_per_chapter=scenes_per_chapter,
        words_per_scene=words_per_scene,
        primary_world_id=world,
        primary_world_name=world or "",
        characters=picked_chars,
        events=picked_events,
        storyline=storyline,
    )
    saved = orch.create_or_update_brief(brief)
    path = orch.store.project_dir(saved.slug) / "brief.yaml"
    console.print(f"[green]✓ Created Story Brief:[/green] `{saved.slug}` at {path}")
    console.print(f"Next step: [cyan]uv run comprehender story harmonize {saved.slug}[/cyan]")


@story_app.command("harmonize")
def story_harmonize(
    slug: str = typer.Argument(..., help="Story project slug."),
    model: str | None = typer.Option(None, "--model", help="Override Storyteller LLM model."),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Stage 1: Harmonize picked DB Worlds, Characters & Events into a Story Bible."""
    orch = _make_orchestrator(graph_name=graph, story_model=model)
    console.print(f"[cyan]Stage 1: Harmonizing Story Bible for '{slug}'...[/cyan]")
    try:
        bible = orch.harmonize(slug)
    except Exception as exc:
        console.print(f"[red]Harmonize failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        Panel.fit(
            f"[bold]{bible.title}[/bold] — World: {bible.world_name}\n\n"
            f"{bible.premise}\n\n"
            f"Cast: {', '.join(c.name for c in bible.cast)}\n"
            f"Adapted Events: {', '.join(e.name for e in bible.adapted_events)}",
            title="Story Bible Ready",
        )
    )
    console.print(f"Next step: [cyan]uv run comprehender story outline {slug}[/cyan]")


@story_app.command("outline")
def story_outline(
    slug: str = typer.Argument(..., help="Story project slug."),
    feedback: str | None = typer.Option(
        None, "--feedback", "-f", help="Revise the existing outline using natural-language feedback."
    ),
    model: str | None = typer.Option(None, "--model"),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Stage 2: Generate or iteratively revise the chapter/scene beat outline."""
    orch = _make_orchestrator(graph_name=graph, story_model=model)
    try:
        if feedback:
            console.print(f"[cyan]Stage 2: Revising outline for '{slug}'...[/cyan]")
            outline = orch.revise_outline(slug, feedback)
        else:
            console.print(f"[cyan]Stage 2: Generating outline for '{slug}'...[/cyan]")
            outline = orch.generate_outline(slug)
    except Exception as exc:
        console.print(f"[red]Outline failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(Panel.fit(f"[bold]{outline.logline}[/bold]", title=f"Outline: {slug}"))
    for ch in outline.chapters:
        console.print(f"\n[bold cyan]Chapter {ch.chapter_number}: {ch.title}[/bold cyan] — {ch.summary}")
        for sc in ch.scenes:
            console.print(
                f"  • [bold]{sc.scene_id}[/bold] [{sc.status}] {sc.title} "
                f"(POV: {sc.pov_character} @ {sc.location}) — {sc.conflict}"
            )
    console.print(f"\nNext step: [cyan]uv run comprehender story draft {slug} --next[/cyan]")


@story_app.command("draft")
def story_draft(
    slug: str = typer.Argument(..., help="Story project slug."),
    scene: str | None = typer.Option(None, "--scene", help="Specific scene ID (e.g., ch01_sc01)."),
    next_scene: bool = typer.Option(False, "--next", help="Draft the next planned scene."),
    draft_all: bool = typer.Option(False, "--all", help="Draft all remaining planned scenes sequentially."),
    critic: bool = typer.Option(False, "--critic", help="Run automated Critic consistency check after drafting."),
    model: str | None = typer.Option(None, "--model"),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Stage 3: Predict character behavior, draft scene prose, and update live continuity state."""
    orch = _make_orchestrator(graph_name=graph, story_model=model)
    outline = orch.store.load_outline(slug)
    if outline is None:
        console.print(f"[red]No outline found for '{slug}'. Run `comprehender story outline {slug}` first.[/red]")
        raise typer.Exit(code=1)

    target_ids: list[str] = []
    if scene:
        target_ids = [scene]
    elif draft_all:
        target_ids = [sc.scene_id for sc in outline.all_scenes() if sc.status == "planned"]
    else:
        _ = next_scene
        planned = [sc.scene_id for sc in outline.all_scenes() if sc.status == "planned"]
        if not planned:
            console.print("[green]All scenes in this outline are already drafted![/green]")
            return
        target_ids = [planned[0]]

    for sid in target_ids:
        console.print(f"\n[bold cyan]Drafting {sid}...[/bold cyan] (simulating behavior -> writing prose -> updating continuity)")
        try:
            res = orch.draft_scene(slug, sid, run_critic=critic)
        except Exception as exc:
            console.print(f"[red]Draft failed for {sid}:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        console.print(Markdown(res["prose"]))
        console.print(f"[green]✓ Saved {sid} and updated continuity state.[/green]")
        if res.get("critic"):
            cr = res["critic"]
            console.print(
                Panel.fit(
                    f"In-Character: {cr['in_character_score']}/5 | "
                    f"World: {cr['world_consistency_score']}/5 | Pacing: {cr['pacing_score']}/5\n"
                    f"Issues: {', '.join(cr.get('issues') or ['None'])}",
                    title=f"Critic Report ({sid})",
                )
            )


@story_app.command("revise")
def story_revise(
    slug: str = typer.Argument(..., help="Story project slug."),
    scene_id: str = typer.Argument(..., help="Scene ID to revise (e.g., ch01_sc01)."),
    feedback: str = typer.Option(..., "--feedback", "-f", help="Revision instructions."),
    model: str | None = typer.Option(None, "--model"),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Revise a drafted scene based on feedback and refresh live continuity state."""
    orch = _make_orchestrator(graph_name=graph, story_model=model)
    console.print(f"[cyan]Revising {scene_id} in '{slug}'...[/cyan]")
    try:
        res = orch.revise_scene(slug, scene_id, feedback)
    except Exception as exc:
        console.print(f"[red]Revision failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(Markdown(res["prose"]))
    console.print(f"[green]✓ Revised {scene_id} and updated continuity state.[/green]")


@story_app.command("inject")
def story_inject(
    slug: str = typer.Argument(..., help="Story project slug."),
    entity_label: Literal["Character", "Event", "Location"] = typer.Argument(
        ..., help="Entity kind: Character, Event, or Location."
    ),
    entity_ref: str = typer.Argument(..., help="Entity name or FalkorDB ID."),
    note: str = typer.Option("", "--note", help="How this entity should enter the active story."),
    model: str | None = typer.Option(None, "--model"),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Inject a newly picked DB Character, Event, or Location into an active Story Bible & State."""
    orch = _make_orchestrator(graph_name=graph, story_model=model)
    try:
        res = orch.inject_entity(
            slug, entity_label=entity_label, entity_ref=entity_ref, integration_note=note
        )
    except Exception as exc:
        console.print(f"[red]Injection failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        Panel.fit(
            f"{res.integration_summary}\n\n"
            f"New Plot Hooks: {', '.join(res.new_plot_hooks) or 'none'}",
            title=f"Injected {entity_label}",
        )
    )


@story_app.command("export")
def story_export(
    slug: str = typer.Argument(..., help="Story project slug."),
    fmt: Annotated[
        Literal["md", "epub"],
        typer.Option("--format", "-f", help="Export format: md or epub."),
    ] = "md",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional custom output file path."),
    ] = None,
) -> None:
    """Export a Story Project to Markdown (.md) or EPUB (.epub)."""
    store = StoryProjectStore(Settings().stories_dir)
    try:
        dest = (
            store.export_epub(slug, output_path=output)
            if fmt == "epub"
            else store.export_markdown(slug, output_path=output)
        )
    except Exception as exc:
        console.print(f"[red]Export failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]✓ Exported story to {dest}[/green]")


@story_app.command("publish")
def story_publish(
    slug: str = typer.Argument(..., help="Story project slug."),
    world_name: str | None = typer.Option(
        None, "--world-name", help="Custom World name in FalkorDB (defaults to '<Title> (Story)')."
    ),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Opt-in: publish a finished story into FalkorDB as its own `origin='generated'` World for sequels."""
    orch = _make_orchestrator(graph_name=graph)
    try:
        res = orch.publish_to_graph(slug, world_name=world_name)
    except Exception as exc:
        console.print(f"[red]Publish failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]✓ Published '{slug}' to FalkorDB[/green] as World [bold cyan]{res['world_name']}[/bold cyan] "
        f"(`{res['world_id']}`, origin=generated): {res['characters_published']} chars, "
        f"{res['events_published']} events, {res['locations_published']} locations."
    )


# ---------------------------------------------------------------------------
# Autonomous Agent CLI (`comprehender agent ...`)
# ---------------------------------------------------------------------------


def _make_showrunner(
    *,
    graph_name: str | None = None,
    story_model: str | None = None,
) -> tuple[StoryShowrunner, AgentRunStore]:
    orch = _make_orchestrator(graph_name=graph_name, story_model=story_model)
    cfg = orch.settings
    run_store = AgentRunStore(cfg.agent_db, cfg.stories_dir)
    search_idx = HybridSearchIndex(cfg.embedding_db, cfg.embedding_model)
    return StoryShowrunner(orch, run_store, search_index=search_idx), run_store


def _render_cli_agent_event(ev: TraceEvent) -> None:
    d = ev.data
    if ev.event == "prose_token":
        console.print(str(d.get("text", "")), end="", markup=False)
    elif ev.event == "phase_changed":
        console.print(f"\n[bold cyan]=== Phase: {d.get('phase')} ===[/bold cyan]")
    elif ev.event == "specialist_started":
        console.print(f"[cyan]▶ Specialist: {ev.specialist}[/cyan] {d}")
    elif ev.event == "thought":
        console.print(f"[dim]  thought ({ev.specialist}): {str(d.get('text', ''))[:240]}[/dim]")
    elif ev.event == "tool_call":
        console.print(
            f"[blue]  ↳ tool {d.get('tool')}[/blue] ({d.get('mode', 'auto')}): "
            f"{json.dumps(d.get('arguments', {}), ensure_ascii=False)}"
        )
    elif ev.event == "tool_result":
        tag = "[green]ok[/green]" if d.get("ok") else "[red]err[/red]"
        snippet = d.get("preview", "") if d.get("ok") else d.get("error", "")
        console.print(f"    {tag} {d.get('tool')}: {str(snippet)[:200]}")
    elif ev.event == "critic_report":
        console.print(
            f"\n[yellow]★ Critic ({d.get('scene_id')}, attempt {d.get('attempt', 0)})[/yellow]: "
            f"IC={d.get('in_character_score')}/5, "
            f"World={d.get('world_consistency_score')}/5, "
            f"Pacing={d.get('pacing_score')}/5"
        )
    elif ev.event == "scene_drafted":
        console.print(
            f"\n[green]✓ Drafted {d.get('scene_id')}[/green] (~{d.get('word_count', 0)} words)"
        )
    elif ev.event == "scene_revised":
        console.print(
            f"\n[green]✓ Revised {d.get('scene_id')}[/green] (rev {d.get('revision', 1)})"
        )
    elif ev.event == "budget_warning":
        console.print(f"[yellow]⚠ {d.get('message', 'Budget warning')}[/yellow]")
    elif ev.event == "story_exported":
        console.print(f"[green]✓ Exported ({d.get('format')}):[/green] {d.get('path')}")
    elif ev.event == "story_published":
        console.print(
            f"[green]✓ Published to FalkorDB:[/green] {d.get('world_name')} ({d.get('world_id')})"
        )
    elif ev.event == "run_completed":
        console.print(f"\n[bold green]✓ Autonomous mission {d.get('run_id')} completed![/bold green]")
    elif ev.event == "run_failed":
        console.print(f"\n[bold red]✗ Mission failed:[/bold red] {d.get('error')}")


@agent_app.command("run")
def agent_run(
    slug: str = typer.Argument(..., help="Story project slug (created via `story new` or Studio)."),
    mode: Literal["supervised", "full_auto"] = typer.Option(
        "supervised", "--mode", help="supervised (pause at approval gates) or full_auto."
    ),
    tool_mode: Literal["auto", "native", "json"] = typer.Option(
        "auto", "--tool-mode", help="Tool calling protocol: auto, native, or json."
    ),
    goal: str = typer.Option("", "--goal", help="Optional mission goal override."),
    critic_min: int = typer.Option(4, "--critic-min", min=1, max=5, help="Minimum Critic score target (1-5)."),
    max_revisions: int = typer.Option(2, "--max-revisions", min=0, max=5, help="Max auto-revisions per scene."),
    max_steps: int = typer.Option(80, "--max-steps", min=5, max=500, help="Hard step budget."),
    export: Annotated[
        list[str] | None,
        typer.Option("--export", help="Export format(s): md, epub."),
    ] = None,
    publish: bool = typer.Option(False, "--publish/--no-publish", help="Also publish finished story to FalkorDB."),
    research: bool = typer.Option(True, "--research/--no-research", help="Run LoreResearcher before Stage 1."),
    interactive: bool = typer.Option(
        True, "--interactive/--no-interactive", help="Prompt interactively at approval gates in supervised mode."
    ),
    model: str | None = typer.Option(None, "--model", help="Override Storyteller LLM model."),
    graph: str | None = typer.Option(None, "--graph", help="Override FalkorDB graph name."),
) -> None:
    """Launch an autonomous Storyteller Agent mission for a Story Project."""
    runner, _ = _make_showrunner(graph_name=graph, story_model=model)
    gates: list[GateKind] = ["bible", "outline", "inject", "publish"]
    clean_exports: list[Literal["md", "epub"]] = []
    for fmt in export or ["md"]:
        f_low = fmt.strip().lower()
        if f_low not in {"md", "epub"}:
            console.print(f"[red]Unsupported export format:[/red] {fmt} (use md or epub)")
            raise typer.Exit(code=1)
        if f_low not in clean_exports:
            clean_exports.append(f_low)  # type: ignore[arg-type]
    cfg = RunConfig(
        mode=mode,
        tool_mode=tool_mode,
        gates=gates,
        export_formats=clean_exports or ["md"],
        allow_publish=publish,
        run_research=research,
        budget=RunBudget(
            max_steps=max_steps,
            max_revisions_per_scene=max_revisions,
            critic_min_score=critic_min,
        ),
    )
    try:
        record = runner.start_run(slug, goal=goal, config=cfg)
    except Exception as exc:
        console.print(f"[red]Failed to start agent run:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold cyan]Started mission {record.run_id}[/bold cyan] for '{record.slug}' "
        f"(mode={mode}, tool_mode={tool_mode})"
    )

    while True:
        record = runner.step_until_pause_or_done(record.run_id, on_event=_render_cli_agent_event)
        if record.status != "waiting_approval" or record.pending_gate is None:
            break
        gate = record.pending_gate
        console.print(
            Panel(
                f"{gate.summary}\n\n{json.dumps(gate.artifact_preview, ensure_ascii=False, indent=2)[:1500]}",
                title=f"Approval Gate: {gate.title} ({gate.gate_kind})",
                border_style="yellow",
            )
        )
        if not interactive:
            console.print(
                f"[yellow]Paused at gate '{gate.gate_kind}'. Resume later with:[/yellow]\n"
                f"  comprehender agent resume {record.run_id} --action approve"
            )
            return

        choice = typer.prompt("Decision [approve / steer / abort]", default="approve").strip().lower()
        if choice not in {"approve", "steer", "abort"}:
            choice = "approve"
        fb = ""
        if choice == "steer":
            fb = typer.prompt("Steering feedback").strip()
        record = runner.resolve_gate(
            record.run_id,
            GateDecision(action=choice, feedback=fb),  # type: ignore[arg-type]
            on_event=_render_cli_agent_event,
        )
        if record.status in {"aborted", "completed", "failed"}:
            break


@agent_app.command("status")
def agent_status(
    run_id: str | None = typer.Argument(None, help="Optional specific run ID to inspect."),
    slug: str | None = typer.Option(None, "--slug", help="Filter runs by story slug."),
    limit: int = typer.Option(20, "--limit", min=1, max=100),
) -> None:
    """List recent autonomous agent runs or inspect one run in detail."""
    cfg = Settings()
    run_store = AgentRunStore(cfg.agent_db, cfg.stories_dir)
    if run_id:
        rec = run_store.get_run(run_id)
        if rec is None:
            console.print(f"[red]Run not found:[/red] {run_id}")
            raise typer.Exit(code=1)
        console.print(Panel(rec.model_dump_json(indent=2), title=f"Agent Run {rec.run_id}"))
        return

    runs = run_store.list_runs(slug=slug, limit=limit)
    if not runs:
        console.print("[dim]No autonomous agent runs recorded yet.[/dim]")
        return
    tbl = Table(title="Autonomous Agent Runs", show_header=True)
    tbl.add_column("Run ID", style="cyan")
    tbl.add_column("Story")
    tbl.add_column("Mode")
    tbl.add_column("Status", style="bold")
    tbl.add_column("Phase")
    tbl.add_column("Steps / Tools / Revs", justify="right")
    for r in runs:
        tbl.add_row(
            r.run_id,
            r.slug,
            r.mode,
            r.status,
            r.current_phase,
            f"{r.usage.steps_used} / {r.usage.tool_calls_used} / {r.usage.revisions_used}",
        )
    console.print(tbl)


@agent_app.command("trace")
def agent_trace(
    run_id: str = typer.Argument(..., help="Agent run ID."),
) -> None:
    """Replay the persisted JSONL trace for an autonomous agent run."""
    cfg = Settings()
    run_store = AgentRunStore(cfg.agent_db, cfg.stories_dir)
    rec = run_store.get_run(run_id)
    if rec is None:
        console.print(f"[red]Run not found:[/red] {run_id}")
        raise typer.Exit(code=1)
    events = run_store.read_trace(rec.slug, run_id)
    for ev in events:
        if ev.event == "prose_token":
            continue
        _render_cli_agent_event(ev)


@agent_app.command("resume")
def agent_resume(
    run_id: str = typer.Argument(..., help="Agent run ID to resume."),
    action: Literal["approve", "steer", "abort"] = typer.Option(
        "approve", "--action", help="Gate decision if run is waiting_approval."
    ),
    feedback: str = typer.Option("", "--feedback", help="Steering feedback when --action steer."),
    model: str | None = typer.Option(None, "--model"),
    graph: str | None = typer.Option(None, "--graph"),
) -> None:
    """Resolve a pending approval gate or resume a paused/failed autonomous run."""
    runner, run_store = _make_showrunner(graph_name=graph, story_model=model)
    rec = run_store.get_run(run_id)
    if rec is None:
        console.print(f"[red]Run not found:[/red] {run_id}")
        raise typer.Exit(code=1)
    if rec.status == "waiting_approval":
        rec = runner.resolve_gate(
            run_id,
            GateDecision(action=action, feedback=feedback),
            on_event=_render_cli_agent_event,
        )
        if rec.status != "running":
            return
    runner.step_until_pause_or_done(run_id, on_event=_render_cli_agent_event)


@agent_app.command("abort")
def agent_abort(
    run_id: str = typer.Argument(..., help="Agent run ID to abort."),
) -> None:
    """Mark an autonomous agent run as aborted."""
    cfg = Settings()
    run_store = AgentRunStore(cfg.agent_db, cfg.stories_dir)
    rec = run_store.get_run(run_id)
    if rec is None:
        console.print(f"[red]Run not found:[/red] {run_id}")
        raise typer.Exit(code=1)
    rec.status = "aborted"
    rec.pending_gate = None
    run_store.save_run(rec)
    console.print(f"[yellow]Aborted run {run_id}.[/yellow]")
