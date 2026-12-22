#!/usr/bin/env python3
"""Standalone storage & VM bootstrap initializer for Comprehender.

Initializes:
  - FalkorDB graph & schema indexes (with optional `--reset-graph`)
  - SQLite databases: checkpoints.db, embeddings.db, agent_runs.db (`--reset-sqlite`)
  - Local buffers & workspaces: data/watch_cache (`--clear-cache`), data/stories (`--reset-stories`)
  - Optional embedding rebuild from FalkorDB (`--reindex`) and LLM readiness checks

Usage:
  uv run python scripts/init_storage.py
  uv run python scripts/init_storage.py --reindex
  uv run python scripts/init_storage.py --clear-cache
  uv run python scripts/init_storage.py --reset-all --yes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

# Allow running directly without installing the package first
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from comprehender.config import Settings
from comprehender.initializer import InitReport, initialize_storage


def render_init_report(report: InitReport, console: Console) -> None:
    """Print an InitReport as a color-coded Rich table."""
    tbl = Table(title="Comprehender Storage & Service Initialization", show_header=True)
    tbl.add_column("Component", style="bold")
    tbl.add_column("Status")
    tbl.add_column("Target", style="cyan")
    tbl.add_column("Details")

    status_styles = {
        "ok": "[green]OK[/green]",
        "skipped": "[yellow]SKIPPED[/yellow]",
        "error": "[red]ERROR[/red]",
    }
    for step in report.steps:
        tbl.add_row(
            step.component,
            status_styles.get(step.status, step.status),
            step.target,
            step.detail,
        )
    console.print(tbl)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Initialize (or reset) Comprehender FalkorDB, SQLite DBs, and local buffers."
    )
    parser.add_argument(
        "--graph",
        default=None,
        help="Override FalkorDB graph name from .env.",
    )
    parser.add_argument(
        "--skip-falkordb",
        action="store_true",
        help="Initialize only local SQLite DBs and buffer directories (skip FalkorDB).",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Rebuild local SQLite embeddings from FalkorDB after initialization.",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear temporary video/caption/frame files in watch_cache.",
    )
    parser.add_argument(
        "--reset-sqlite",
        action="store_true",
        help="Delete and recreate fresh empty SQLite DBs (checkpoints, embeddings, agent_runs).",
    )
    parser.add_argument(
        "--reset-graph",
        action="store_true",
        help="Delete and recreate the configured FalkorDB graph + schema indexes.",
    )
    parser.add_argument(
        "--reset-stories",
        action="store_true",
        help="Delete all local Story Project workspaces under stories_dir.",
    )
    parser.add_argument(
        "--reset-all",
        action="store_true",
        help="Reset FalkorDB graph, all SQLite DBs, and watch_cache buffer (keeps data/stories).",
    )
    parser.add_argument(
        "--no-check-llm",
        action="store_true",
        help="Skip Ingestion & Storyteller LLM connectivity checks.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Confirm destructive reset flags without interactive prompt.",
    )
    args = parser.parse_args(argv)
    console = Console()

    reset_graph = args.reset_graph or args.reset_all
    reset_sqlite = args.reset_sqlite or args.reset_all
    clear_cache = args.clear_cache or args.reset_all
    reset_stories = args.reset_stories

    destructive: list[str] = []
    if reset_graph and not args.skip_falkordb:
        destructive.append("FalkorDB graph")
    if reset_sqlite:
        destructive.append("SQLite DBs (checkpoints, embeddings, agent_runs)")
    if reset_stories:
        destructive.append("Story Projects directory (data/stories)")

    if destructive and not args.yes:
        console.print(
            "[yellow]Warning:[/yellow] This will permanently wipe: " + ", ".join(destructive)
        )
        answer = input("Proceed? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            console.print("[dim]Cancelled.[/dim]")
            return 0

    settings = Settings()
    if args.graph:
        settings = settings.model_copy(update={"falkordb_graph": args.graph})

    report = initialize_storage(
        settings,
        reset_graph=reset_graph,
        reset_sqlite=reset_sqlite,
        clear_cache=clear_cache,
        reset_stories=reset_stories,
        skip_falkordb=args.skip_falkordb,
        reindex_embeddings=args.reindex,
        check_llm=not args.no_check_llm,
    )
    render_init_report(report, console)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
