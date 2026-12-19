# Comprehender Stories Database & Story Studio — Walkthrough

## Summary of Changes

### 1. FalkorDB Cleared & Upgraded to First-Class Worlds
- Cleared all existing graphs in local FalkorDB (`Remaining graphs: []`).
- Added first-class `World` nodes (`id`, `name`, `normalized_name`, `origin` = `ingested` | `generated`, `genre`, `tone`, `summary`, `magic_or_tech_rules`, `core_conflicts`, `world_summary`) with `BELONGS_TO_WORLD` edges from `Source` and entity nodes in [graph.py](../src/comprehender/graph.py).
- Scoped cross-document entity resolution in [resolver.py](../src/comprehender/resolver.py) to the target `World` so multi-volume books / episodic videos in the same World merge cleanly while unrelated books/videos never collide on shared character names.
- Added causal event edges (`LEADS_TO` / `TRIGGERED_BY`), subgraph retrieval (`get_subgraph_for_selection`), rich entity detail queries, and automatic legacy migration (`ensure_default_world_migration`).

### 2. Richer Story-Craft Extraction, Playlists & Batch Collection
- Extended [models.py](../src/comprehender/models.py), [extractor.py](../src/comprehender/extractor.py), and [summarizer.py](../src/comprehender/summarizer.py) to capture Character `flaws`, `voice_style`, `arc_notes`; Event `conflict_type`, `stakes`, `causes`, `consequences`, `event_links`; and World `genre`, `tone`, `magic_or_tech_rules`, `core_conflicts`.
- Added YouTube playlist/channel & local video folder expansion (`expand_video_targets`) in [watcher.py](../src/comprehender/watcher.py).
- Added YAML batch manifest ingestion (`comprehender batch <manifest.yaml>`) with per-source fault isolation, World grouping, summary refresh, and search indexing in [batch.py](../src/comprehender/batch.py).

### 3. Dual LLM Profiles & Hybrid Semantic Search
- Extended [config.py](../src/comprehender/config.py) and [.env.example](../.env.example) with an independent Storyteller LLM profile (`COMPREHENDER_STORY_LLM_*`) and optional embedding settings (`COMPREHENDER_EMBEDDING_*`).
- Added `complete_text`, `stream_text`, and `embed_texts` to [llm.py](../src/comprehender/llm.py).
- Added [search.py](../src/comprehender/search.py) (`HybridSearchIndex` + SQLite `EmbeddingStore`) combining FalkorDB filters (`world_id`, `archetype`, `society_type`, `labels`), cosine vector similarity when Ollama/OpenAI embeddings are available, and automatic `rapidfuzz` lexical fallback.

### 4. Multi-Stage Storyteller Agent (`src/comprehender/story/`)
- [models.py](../src/comprehender/story/models.py): `StoryBrief`, `StoryBible`, `StoryOutline`, `SceneBeat`, `SceneBehaviorBrief`, `StoryState`, `SceneStateDelta`, `CriticReport`, `MidStoryInjectionResult`.
- [retriever.py](../src/comprehender/story/retriever.py): Pulls context-budgeted FalkorDB subgraphs & pairwise character relationships for picked elements.
- [harmonizer.py](../src/comprehender/story/harmonizer.py): **Stage 1** Cast & World Harmonizer supporting `harmonized_adaptation`, `portal_crossover`, and `faithful` remix modes, plus mid-story DB entity injection.
- [architect.py](../src/comprehender/story/architect.py): **Stage 2** Interactive Plot & Scene Architect supporting `short_story`, `novel`, `light_novel`, and `narration_script` templates (EN/JA/auto) and feedback-driven outline revision.
- [behavior.py](../src/comprehender/story/behavior.py): **Stage 3a** Pre-scene Character Behavior & Reaction Predictor grounded in traits, flaws, goals, behavioral tendencies, voice style, and live `StoryState`.
- [writer.py](../src/comprehender/story/writer.py): **Stage 3b/4** Scene Writer (sync + streaming), Continuity State Updater, automated Critic, and Scene Reviser.
- [project.py](../src/comprehender/story/project.py): Local Story Project store (`data/stories/<slug>/`), Markdown & EPUB export (`ebooklib`), and opt-in `publish_to_graph` saving finished stories into FalkorDB as isolated `origin="generated"` Worlds for sequels.

### 5. CLI & Local Web Studio (`comprehender studio`)
- Added FastAPI backend in [server.py](../src/comprehender/studio/server.py) and bundled zero-build browser UI in [index.html](../src/comprehender/studio/static/index.html), [styles.css](../src/comprehender/studio/static/styles.css), and [app.js](../src/comprehender/studio/static/app.js) with 4 tabs: **Library & Story Basket**, **Story Brief & Bible**, **Outline Architect**, and **Writing Desk** (with live SSE streaming, behavior forecasts, critic checks, continuity sidebar, mid-story injection, MD/EPUB export, and Publish to Graph).
- Updated [cli.py](../src/comprehender/cli.py) with `--world` on `ingest`/`watch`, playlist support on `watch`, `batch`, `search`, `reindex`, `studio`, `list worlds`, `summarize world --world`, and the full `story` command group (`new`, `list`, `harmonize`, `outline`, `draft`, `revise`, `inject`, `export`, `publish`).

---

## Quickstart Commands

```bash
# 1. Collect books & YouTube videos into named Worlds
uv run comprehender ingest ./book.epub --world "Eldoria"
uv run comprehender watch "https://www.youtube.com/playlist?list=..." --world "Eldoria" --max-videos 5
uv run comprehender batch ./my_manifest.yaml

# 2. Search across your Stories Database
uv run comprehender list worlds
uv run comprehender search "cynical mentor" --kind character
uv run comprehender reindex

# 3. Launch the local Web Studio to pick & choose visually and co-write
uv run comprehender studio

# 4. Or drive the Storyteller Agent directly from CLI
uv run comprehender story new "Ashes of Eldoria" --world "Eldoria" -c "Elena:protagonist" -e "The Red Toast:climax" --storyline "..."
uv run comprehender story harmonize ashes-of-eldoria
uv run comprehender story outline ashes-of-eldoria
uv run comprehender story draft ashes-of-eldoria --next --critic
uv run comprehender story export ashes-of-eldoria --format epub
uv run comprehender story publish ashes-of-eldoria
```

---

## Verification Results

| Check | Command | Result |
| :--- | :--- | :--- |
| FalkorDB Cleanup | Deleted existing `comprehender` graph | **Passed** (`Remaining graphs: []`) |
| Automated Test Suite | `uv run pytest -v` | **46 passed** in 0.76s (including [test_worlds_and_search.py](../tests/test_worlds_and_search.py), [test_batch_and_playlist.py](../tests/test_batch_and_playlist.py), [test_story_engine.py](../tests/test_story_engine.py), [test_studio_api.py](../tests/test_studio_api.py)) |
| Linter | `uv run ruff check src tests` | **All checks passed** |
| Live FalkorDB Cypher Smoke Test | Created 2 Worlds, World-scoped Characters, Causal Events (`LEADS_TO`), ran subgraph & search queries, deleted temp graph | **Passed** (`Remaining graphs: []`) |
