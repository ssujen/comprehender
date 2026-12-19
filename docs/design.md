# Comprehender — Design Specification

## 1. Overview & Goals

**Comprehender** is an end-to-end **Stories Database & Co-Writing Studio** backed by **FalkorDB** and local **Gemma 4** (with an independent, configurable **Storyteller LLM** for creative prose).

It reads local books, documents, journals, web articles, and watches YouTube videos, playlists, and local video files (combining transcripts with `ffmpeg` keyframes and Gemma 4 vision), extracts **World-scoped** Characters, Organizations, Locations, Events, causal links, emergent `SocietyType → Archetype` taxonomies, and story-making relationships into **FalkorDB**, indexes them for **hybrid graph + semantic vector search**, and provides both a **Local Web Studio** and **CLI** to browse, pick-and-choose narrative elements, and co-write new stories with a **multi-stage Storyteller Agent**.

```mermaid
flowchart TB
    subgraph Collection["1. Multi-Source Collection (Ingestion LLM — default local Gemma 4 E4B)"]
        Books["Books / Folders / URLs<br/>(comprehender ingest --world)"]
        Video["YouTube Videos, Playlists & Local Videos<br/>(comprehender watch --world)"]
        Batch["Declarative YAML Batch<br/>(comprehender batch manifest.yaml)"]
        Batch --> Books
        Batch --> Video
        Books --> Pipe["4-Stage Story-Craft Extractor<br/>+ World-Scoped Entity Resolver"]
        Video --> Pipe
    end

    subgraph Storage["2. Stories Database"]
        Graph["FalkorDB Knowledge Graph<br/>World → Source → Character / Org / Location / Event / WorldElement<br/>Global SocietyType → Archetype Taxonomy"]
        Vec["Hybrid Search Index (SQLite)<br/>Ollama / OpenAI Embeddings + rapidfuzz Fallback"]
        Pipe --> Graph
        Pipe --> Vec
    end

    subgraph Interface["3. Pick & Choose Interface"]
        Studio["Local Web Studio<br/>FastAPI + Zero-Build SPA<br/>(comprehender studio)"]
        CLI["Typer + Rich CLI<br/>(comprehender search / list / story)"]
        Graph --> Studio
        Vec --> Studio
        Graph --> CLI
        Vec --> CLI
    end

    subgraph Agent["4. Staged Storyteller Agent (Independent Storyteller LLM)"]
        Brief["StoryBrief (brief.yaml)<br/>Picked Cast, Events, World + User Storyline"]
        S1["Stage 1: Cast & World Harmonizer → StoryBible"]
        S2["Stage 2: Plot & Scene Architect → StoryOutline"]
        S3["Stage 3: Behavior Predictor → Scene Writer → Continuity Tracker → Critic"]
        S4["Stage 4: Revise / Mid-Story DB Inject / Export MD & EPUB"]
        Brief --> S1 --> S2 --> S3 --> S4
    end

    Studio --> Brief
    CLI --> Brief
    S4 -->|"Local Workspace<br/>data/stories/<slug>/"| Proj["Story Project Files"]
    Proj -.->|"Opt-in Publish<br/>(isolated origin='generated' World)"| Graph
```

---

## 2. Tech Stack & Runtime

- **Language & Packaging**: Python (`>=3.12,<3.14`), managed with `uv` (`hatchling` build backend).
- **Dual LLM Profiles** (`src/comprehender/config.py`, `src/comprehender/llm.py`):
  - **Ingestion & Vision LLM (`COMPREHENDER_LLM_*`)**: Defaults to local **Gemma 4 E4B** (`gemma4:e4b`) via **Ollama** (auto-detecting Ollama's native `/api/chat` for `num_ctx`, `num_predict`, and `think` control, with automatic fallback to OpenAI-compatible `/v1/chat/completions` via the `openai` SDK). Tuned for small/edge models with ~1,600-word overlapping chunks, focused single-responsibility passes, strict Pydantic JSON schema validation, and automatic repair/retry loops via `tenacity`.
  - **Storyteller Agent LLM (`COMPREHENDER_STORY_LLM_*`)**: Independent profile inheriting main LLM settings when unset, with higher creative defaults (`temperature=0.75`, `max_tokens=8192`, `num_ctx=32768`) and full free-form prose generation + token streaming (`complete_text`, `stream_text`). Can point to a larger local model (Ollama / vLLM / Unsloth) or any OpenAI-compatible cloud endpoint, including **Google Cloud Vertex AI (Gemini Helium)** (`https://aiplatform.googleapis.com/v1/projects/<PROJECT_ID>/locations/global/endpoints/openapi`, model `google/gemini-helium`) or **Google AI Studio** (`https://generativelanguage.googleapis.com/v1beta/openai/`, model `gemini-helium`). See [.env.example](.env.example).
- **Graph Database**: **FalkorDB** run locally via `docker-compose.yml` (persistent volume + FalkorDB Browser UI on port `3000`), accessed via the official `falkordb` Python client.
- **Embeddings & Hybrid Search**: Optional dense embeddings via Ollama `/api/embed` (default `nomic-embed-text`) or OpenAI `/v1/embeddings`, cached in a local SQLite store (`data/embeddings.db`) with automatic `rapidfuzz` lexical/graph fallback when embeddings are blank or unavailable.
- **Document & Video Loaders**:
  - Plain text & Markdown (`.txt`, `.md`, `.markdown`)
  - PDF (`pymupdf` / `fitz`)
  - EPUB (`ebooklib` + `beautifulsoup4`)
  - Web URLs — articles, blogs, Project Gutenberg (`httpx` + `trafilatura`, with plain-text passthrough for `.txt` URLs)
  - YouTube videos, playlists/channels, and local video files/folders (`yt-dlp` metadata/subtitles/playlist expansion, optional `faster-whisper` local transcription fallback, and `ffmpeg`/`ffprobe` keyframe extraction for multimodal vision analysis)
  - Declarative multi-world YAML batch manifests (`pyyaml`)
- **Entity Matching**: World-scoped exact/alias matching + `rapidfuzz` candidate lookup + LLM disambiguation.
- **Checkpointing**: Local SQLite database (`data/checkpoints.db`) keyed by document content hash for resumable long-running book/video ingestions.
- **Interfaces**:
  - **CLI**: `typer` + `rich`
  - **Local Web Studio**: `fastapi` + `uvicorn` serving a zero-build single-page app (`src/comprehender/studio/static/`) with Server-Sent Events (SSE) prose streaming.

---

## 3. FalkorDB Graph Schema

All ingested and opt-in published narratives live in a **World-scoped FalkorDB knowledge graph** (default graph name: `comprehender`). First-class `World` nodes isolate entity resolution per World—so multi-volume books and multi-episode video series in the same World merge cleanly, while unrelated Worlds never collide on shared character names. Meanwhile, the `SocietyType → Archetype` taxonomy stays global across Worlds to enable cross-world discovery and remixing.

Legacy nodes ingested without a `World` link are automatically attached to `"Default World"` via `ensure_default_world_migration()` (triggered on startup/reindex).

### 3.1 Node Labels

| Label | Key Properties | Description |
| :--- | :--- | :--- |
| `World` | `id`, `name`, `normalized_name`, `origin` (`ingested` \| `generated`), `genre`, `tone`, `summary`, `magic_or_tech_rules`, `core_conflicts`, `world_summary`, `created_at`, `updated_at` | First-class narrative universe scoping sources and entities. Generated stories published back to the graph live in isolated `origin="generated"` Worlds. |
| `Character` | `id`, `name`, `normalized_name`, `aliases`, `summary`, `traits`, `flaws`, `goals`, `behavioral_tendencies`, `voice_style`, `arc_notes`, `status`, `created_at`, `updated_at` | People and fictional/real characters with story-craft attributes used by the Behavior Predictor and Scene Writer. |
| `Organization` | `id`, `name`, `normalized_name`, `aliases`, `org_type`, `summary`, `goals`, `structure`, `created_at`, `updated_at` | Factions, companies, governments, families, guilds, institutions. |
| `Location` | `id`, `name`, `normalized_name`, `aliases`, `location_type`, `summary`, `atmosphere`, `created_at`, `updated_at` | Places, cities, regions, buildings, realms. |
| `Event` | `id`, `name`, `normalized_name`, `aliases`, `summary`, `timeframe`, `significance`, `conflict_type`, `stakes`, `causes`, `consequences`, `created_at`, `updated_at` | Plot beats, historical milestones, incidents, with dramatic stakes and causal metadata. |
| `WorldElement` | `id`, `name`, `normalized_name`, `category`, `summary`, `created_at`, `updated_at` | Cultural norms, social rules, institutions, beliefs, magic/technology systems, eras, recurring themes. |
| `SocietyType` | `name`, `normalized_name`, `description`, `created_at`, `updated_at` | **Fully emergent** global prototypical society role (e.g., `Monarch`, `Whistleblower`, `Merchant`, `Scholar`). |
| `Archetype` | `name`, `normalized_name`, `description`, `created_at`, `updated_at` | **Fully emergent** global higher-level grouping of society types (e.g., `Ruler`, `Rebel`, `Mentor`, `Trickster`). |
| `Source` | `id`, `title`, `source_type`, `location`, `content_hash`, `world_summary`, `chunk_count`, `ingested_at` | Provenance node for each ingested file, URL, video, or published story. |

Indexes are created automatically via `ensure_indexes()` on `(id)` and `(normalized_name)` for `World`, `Character`, `Organization`, `Location`, `Event`, `WorldElement`, on `(normalized_name)` for `SocietyType` and `Archetype`, and on `(id)` for `Source`.

### 3.2 Relationship Types

- **Emergent Story-Making Edges** between `Character` and/or `Organization`:
  - Edge label is **fully emergent**, proposed by the extraction LLM (conditioned on existing graph edge labels to encourage reuse) and sanitized to valid `UPPER_SNAKE_CASE` Cypher identifiers (e.g., `MENTORS`, `RIVALS_WITH`, `ALLIES_WITH`, `BETRAYS`, `LEADS`, `MEMBER_OF`, `FAMILY_OF`, `LOVES`, `MANIPULATES`).
  - Edge properties: `description`, `strength` (1–5), `sentiment` (`positive` / `negative` / `ambivalent` / `neutral`), `status` (`active` / `past` / `shifting` / `secret`), `evidence_quote`, `source_id`, `updated_at`.
- **Structural Edges**:
  - `(:Source)-[:BELONGS_TO_WORLD]->(:World)`
  - `(:Character|Organization|Location|Event|WorldElement)-[:BELONGS_TO_WORLD]->(:World)`
  - `(:Event)-[:LEADS_TO {explanation, source_id}]->(:Event)` *(extracted `TRIGGERED_BY` links are normalized into cause `-[:LEADS_TO]->` effect)*
  - `(:Character)-[:HAS_SOCIETY_TYPE {is_primary, rationale, source_id}]->(:SocietyType)`
  - `(:SocietyType)-[:GROUPED_AS]->(:Archetype)`
  - `(:Character|Organization|Location|Event|WorldElement)-[:MENTIONED_IN {mentions, first_chunk}]->(:Source)`
  - `(:Character|Organization)-[:PARTICIPATED_IN {role, source_id}]->(:Event)`
  - `(:Event)-[:OCCURRED_AT {source_id}]->(:Location)`
  - `(:Character|Organization)-[:LOCATED_IN {source_id}]->(:Location)`

---

## 4. Multi-Source Ingestion, Video Watching & Batch Pipeline

### 4.1 4-Stage Document Extraction & World-Scoped Resolution (`extractor.py`, `resolver.py`)

Each document (or prepared video transcript) is processed in focused, small-schema passes:

1. **Load & Normalize**: Detect input type (`.txt`, `.md`, `.pdf`, `.epub`, folder, `http(s)://` URL, or video), extract clean text + metadata, compute SHA-256 content hash, and resolve/create the target `World` node (`--world` or document title).
2. **Chunking**: Split text along paragraph/chapter boundaries into ~1,600-word chunks with ~150-word overlap (`chunker.py`).
3. **Checkpoint Lookup**: Skip already-completed chunks in `data/checkpoints.db` when `--resume` is active.
4. **Per-Chunk Multi-Stage Extraction** (strict Pydantic validation + JSON repair/retry):
   - **Stage A — Cast & Organizations**: Extract `Character` (`aliases`, `traits`, `flaws`, `goals`, `behavioral_tendencies`, `voice_style`, `arc_notes`, `status`) and `Organization` mentions, conditioned on a rolling document cast summary.
   - **Stage B — Emergent Story Relationships**: Given active cast/organizations and existing relationship types in FalkorDB, extract prototypical story relationships with `strength`, `sentiment`, `status`, and `evidence_quote`.
   - **Stage C — World, Locations, Events & Causality**: Extract `Location` (`atmosphere`), `Event` (`conflict_type`, `stakes`, `causes`, `consequences`, participants, location), causal `EventCausalLink` pairs (`LEADS_TO` / `TRIGGERED_BY`), and `WorldElement` nodes.
   - **Stage D — Emergent Society Type & Archetype Classification**: Classify observed characters into global emergent `SocietyType → Archetype` pairs, passing existing graph taxonomy names to encourage reuse.
5. **World-Scoped Entity Resolution & Graph Upsert**:
   - **Within-document resolution**: Rolling cast/entity registry maps aliases (`"Lizzy"` → `"Elizabeth Bennet"`) across chunks.
   - **Cross-document resolution (scoped to `world_id`)**: Queries existing nodes belonging to the same `World` via exact normalized name/alias match plus `rapidfuzz` top-K candidates, running a compact LLM disambiguation check (`same_entity` vs. `distinct`) before merging.
   - Upserts nodes, `BELONGS_TO_WORLD` links, causal `LEADS_TO` edges, and provenance into FalkorDB chunk-by-chunk (unless `--dry-run`) and records completion in `data/checkpoints.db`.
6. **Post-Ingestion Synthesis & Indexing**:
   - Refreshes narrative summaries for touched `Character` nodes and synthesizes structured `World` attributes (`genre`, `tone`, `magic_or_tech_rules`, `core_conflicts`, Markdown `world_summary`) unless `--no-summarize` is set.
   - Updates the `HybridSearchIndex` for touched entities.

### 4.2 Multimodal Video Watching (`watcher.py`)

`comprehender watch` supports single YouTube URLs, **YouTube playlists/channels** (expanded via `yt-dlp --flat-playlist --dump-single-json` with optional `--max-videos`), and local video files or folders:

- Extracts timestamped captions via `yt-dlp` (with optional local `faster-whisper` transcription fallback when captions are absent).
- Splits videos into time windows (default `240s`), samples keyframes with `ffmpeg` (`COMPREHENDER_WATCH_FRAMES_PER_WINDOW=2`, max height `720p`), and runs multimodal **Gemma 4 vision** analysis (`complete_vision_structured`) to capture visual scene context, character appearances, and on-screen text (including CJK/Japanese support).
- Feeds enriched window documents into the same 4-stage World-scoped extraction pipeline, caching downloaded artifacts under `data/watch_cache`.

### 4.3 Declarative Batch Collection (`batch.py`)

`comprehender batch <manifest.yaml>` reads a `BatchManifest` grouping `book` (file/folder/URL), `youtube`, `youtube_playlist`, and `video` sources under named Worlds (with per-world language and per-source visual options). Sources run sequentially with checkpoint resume, per-source fault isolation, post-world summary synthesis, and automatic search indexing.

---

## 5. Hybrid Graph + Semantic Search (`search.py`)

- **`EmbeddingStore`**: Local SQLite database (`data/embeddings.db`) caching `(entity_id, label, world_id, text_hash, model, vector_blob)`—avoiding external vector DB infrastructure and skipping unchanged entities via `text_hash`.
- **`HybridSearchIndex`**:
  - Builds compact searchable text cards for `World`, `Character`, `Organization`, `Event`, `Location`, and `WorldElement` nodes (combining names, aliases, summaries, traits, flaws, archetypes, society types, stakes, and world rules).
  - Queries apply structured FalkorDB filters (`labels`, `world_id`, `archetype`, `society_type`) first, then rank candidates by combining cosine similarity on cached embeddings (when configured and reachable) with `rapidfuzz` lexical scoring.
  - Falls back transparently to pure lexical + graph filtering if `COMPREHENDER_EMBEDDING_MODEL` is blank or the embedding server is unavailable.

---

## 6. Multi-Stage Storyteller Agent (`src/comprehender/story/`)

The Storyteller Agent is decoupled from CLI and Web layers so both interfaces drive the exact same staged workflow and artifacts.

### 6.1 Pipeline Stages

1. **Context Retrieval (`retriever.py`)**: `StoryContextRetriever` pulls a context-budgeted `PickedContextBundle` from FalkorDB (`get_subgraph_for_selection`) covering selected primary/secondary Worlds, full Character dossiers, pairwise relationships between picked characters, Event dossiers (with causal chains and stakes), Locations, and Organizations.
2. **Stage 1 — Cast & World Harmonizer (`harmonizer.py`)**: Synthesizes `StoryBrief` + `PickedContextBundle` into an editable **`StoryBible`** according to `remix_mode`:
   - `harmonized_adaptation` (default): adapts imported characters/events from other Worlds into the primary World's setting and rules while preserving core traits, flaws, tendencies, archetype, and voice.
   - `portal_crossover`: preserves original-world backgrounds as an explicit crossover/isekai collision.
   - `faithful`: stays strictly within the primary World's canon rules and relationships.
3. **Stage 2 — Interactive Plot & Scene Architect (`architect.py`)**: Translates the user's `storyline`, picked events (honoring placement hints like `inciting_incident`, `midpoint`, `climax`), and `format` template (`short_story`, `novel`, `light_novel`, `narration_script`; language `auto` / `en` / `ja`) into an editable chapter/scene **`StoryOutline`**, supporting iterative natural-language `revise_outline(..., feedback=...)`.
4. **Stage 3a — Character Behavior Predictor (`behavior.py`)**: Before drafting a scene, simulates each present character's `current_emotional_state`, `immediate_objective`, `hidden_tension`, `predicted_actions_and_reactions`, and `voice_cues` (`SceneBehaviorBrief`) from their Story Bible profile and live `StoryState`.
5. **Stage 3b — Scene Writer, Continuity Engine, Critic & Reviser (`writer.py`)**:
   - **Scene Writer**: Drafts format- and language-aware prose (sync or token-streamed) conditioned on the active cast subset, `SceneBeat`, `SceneBehaviorBrief`, live `StoryState`, and trailing context from recent scenes.
   - **Continuity Tracker**: Runs a structured post-scene extraction (`SceneStateDelta`) to update `StoryState` (character locations, emotional/physical status, knowledge gained, relationship deltas, open/resolved plot threads, and rolling scene summaries).
   - **Automated Critic**: Evaluates `in_character_score`, `world_consistency_score`, and `pacing_score` (1–5) with actionable issues and suggested fixes (`CriticReport`).
   - **Scene Reviser**: Rewrites any drafted scene from user or Critic feedback (backing up prior revisions) and refreshes `StoryState`.
6. **Stage 4 — Mid-Story DB Injection, Export & Opt-In Publish (`harmonizer.py`, `project.py`)**:
   - **Mid-Story Injection**: Pulls a newly picked Character, Event, or Location from FalkorDB and harmonizes it into the active `StoryBible` and `StoryState` without invalidating earlier chapters.
   - **Export**: Compiles drafted chapters/scenes into **Markdown (`.md`)** or **EPUB (`.epub`)** via `ebooklib`.
   - **Opt-In Publish (`publish_to_graph`)**: Writes the finished story back into FalkorDB under a dedicated `World` node with `origin="generated"` and a `Source` node, indexing its characters, organizations, locations, events, and final relationships so sequels can build on it without mutating ingested canon Worlds.

### 6.2 Local Story Project Workspace (`StoryProjectStore`)

```text
data/stories/<slug>/
├── brief.yaml          # Human-editable StoryBrief
├── bible.json          # Stage 1 StoryBible
├── outline.json        # Stage 2 StoryOutline
├── state.json          # Live StoryState continuity ledger
├── behavior/           # Per-scene SceneBehaviorBrief JSONs
├── scenes/             # Drafted scene prose (ch01_sc01.md) + revision backups
└── exports/            # Compiled full story (.md and .epub)
```

---

## 7. Local Web Studio (`src/comprehender/studio/`)

Launched via `comprehender studio` (default `http://127.0.0.1:8765`), served by **FastAPI + Uvicorn** with bundled static assets (`index.html`, `styles.css`, `app.js` — no Node.js build step required).

### 7.1 UI Workflow (4 Tabs)

1. **Library & Story Basket**: Hybrid search bar, filter chips (`World`, `Archetype`, `SocietyType`, entity kind), full dossier inspection drawer, and one-click **Add to Story Basket**.
2. **Story Brief & Story Bible**: Storyline editor, format/remix/tone/POV/language selectors, per-character role & per-event placement overrides, **Harmonize Story Bible** trigger, and in-browser Story Bible editor.
3. **Outline Architect**: Generate/edit chapter & scene beats and iterate via natural-language feedback.
4. **Writing Desk**: Preview **Character Behavior Forecasts**, stream drafted scenes live over SSE, inspect the live **Continuity State** sidebar, run **Critic** checks & streaming **Scene Revisions**, inject DB entities mid-story, download **Markdown / EPUB** exports, or **Publish to Graph**.

### 7.2 REST & SSE API Endpoints (`studio/server.py`)

- **Database & Health**:
  - `GET /api/health`, `POST /api/reindex`
  - `GET /api/worlds`, `GET /api/worlds/{world_id}`, `GET /api/taxonomy`
  - `GET /api/search`, `GET /api/entities/{label}/{entity_id}`
- **Story Projects & Agent**:
  - `GET /api/stories`, `POST /api/stories`, `GET /api/stories/{slug}`, `PUT /api/stories/{slug}/brief`
  - `POST /api/stories/{slug}/harmonize`, `PUT /api/stories/{slug}/bible`
  - `POST /api/stories/{slug}/outline`, `POST /api/stories/{slug}/outline/revise`, `PUT /api/stories/{slug}/outline`
  - `POST /api/stories/{slug}/scenes/{scene_id}/behavior`
  - `POST /api/stories/{slug}/scenes/{scene_id}/draft` *(SSE stream + continuity update)*
  - `POST /api/stories/{slug}/scenes/{scene_id}/critique`
  - `POST /api/stories/{slug}/scenes/{scene_id}/revise` *(SSE stream + continuity update)*
  - `POST /api/stories/{slug}/inject`
  - `GET /api/stories/{slug}/export?format=md|epub`
  - `POST /api/stories/{slug}/publish`

---

## 8. CLI Interface (`src/comprehender/cli.py`)

```text
# Health & Maintenance
comprehender status
comprehender reindex
comprehender consolidate [--dry-run]
comprehender merge <entity_label> <source_name> <target_name>

# Multi-Source Collection
comprehender ingest <path_or_url> [--world NAME] [--dry-run] [--resume/--no-resume] [--no-summarize] [--model NAME] [--chunk-words N] [--lang CODE] [--output-json PATH]
comprehender watch <video_url_or_playlist_or_path> [--world NAME] [--visual/--no-visual] [--frames-per-window N] [--max-videos N] [--lang CODE] [--dry-run] [--resume/--no-resume] [--no-summarize]
comprehender batch <manifest.yaml> [--dry-run] [--no-summarize]

# Browse, Search & Summarize
comprehender search <query> [--kind world|character|organization|location|event|world-element] [--world NAME] [--archetype NAME] [--society-type NAME] [--limit N]
comprehender list <worlds|characters|organizations|locations|events|world-elements|archetypes|society-types|sources> [--world NAME] [--limit N]
comprehender summarize character <name> [--refresh] [--export PATH]
comprehender summarize world [--world NAME] [--source TITLE_OR_ID] [--refresh] [--export PATH]

# Local Web Studio
comprehender studio [--host 127.0.0.1] [--port 8765] [--model NAME] [--no-browser]

# Multi-Stage Storyteller Agent
comprehender story list
comprehender story new <title_or_slug> [--world NAME] [-c NAME[:ROLE]] [-e NAME[:PLACEMENT]] [--format short_story|novel|light_novel|narration_script] [--remix harmonized_adaptation|portal_crossover|faithful] [--storyline TEXT]
comprehender story harmonize <slug> [--model NAME]
comprehender story outline <slug> [--feedback TEXT] [--model NAME]
comprehender story draft <slug> [--scene SCENE_ID | --next | --all] [--critic] [--model NAME]
comprehender story revise <slug> <scene_id> --feedback TEXT [--model NAME]
comprehender story inject <slug> <Character|Event|Location> <name_or_id> [--note TEXT] [--model NAME]
comprehender story export <slug> [--format md|epub] [--output PATH]
comprehender story publish <slug> [--world-name NAME]
```

---

## 9. Project Layout

```text
comprehender/
├── README.md
├── design.md
├── docker-compose.yml
├── pyproject.toml
├── .env.example
├── .gitignore
├── docs/
│   ├── implementation_plan.md
│   └── walkthrough.md
├── src/
│   └── comprehender/
│       ├── __init__.py
│       ├── config.py              # Pydantic settings (.env + dual LLM + embeddings + studio)
│       ├── models.py              # Extraction, graph entity & summary Pydantic schemas
│       ├── llm.py                 # Ollama native + OpenAI-compatible client (structured, vision, text, streaming, embeddings)
│       ├── loaders.py             # TXT, MD, PDF, EPUB, folder & Web URL loaders
│       ├── chunker.py             # Paragraph-aware overlapping text chunker
│       ├── checkpoints.py         # SQLite checkpoint store for resumable ingestion
│       ├── graph.py               # World-scoped FalkorDB client, Cypher upserts, causality, subgraphs & merges
│       ├── resolver.py            # World-scoped rolling cast memory + rapidfuzz + LLM disambiguation
│       ├── extractor.py           # 4-stage story-craft extraction pipeline
│       ├── watcher.py             # YouTube videos/playlists & local video watcher (yt-dlp, whisper, ffmpeg + vision)
│       ├── batch.py               # Declarative YAML multi-world batch ingestor
│       ├── search.py              # SQLite EmbeddingStore + HybridSearchIndex (vector + rapidfuzz + graph)
│       ├── summarizer.py          # Character & World synthesis + Markdown export
│       ├── consolidator.py        # Emergent taxonomy & entity consolidation
│       ├── cli.py                 # Typer + Rich CLI entrypoints
│       ├── story/
│       │   ├── __init__.py
│       │   ├── models.py          # StoryBrief, StoryBible, StoryOutline, SceneBehaviorBrief, StoryState, CriticReport
│       │   ├── retriever.py       # Context-budgeted FalkorDB subgraph retriever
│       │   ├── harmonizer.py      # Stage 1 Harmonizer + mid-story DB entity injection
│       │   ├── architect.py       # Stage 2 Interactive Outline & Scene Beat Architect
│       │   ├── behavior.py        # Stage 3a Character Behavior & Reaction Predictor
│       │   ├── writer.py          # Stage 3b Scene Writer (sync/stream), Continuity Updater, Critic & Reviser
│       │   └── project.py         # StoryProjectStore, Markdown/EPUB export & opt-in publish_to_graph
│       └── studio/
│           ├── __init__.py
│           ├── server.py          # FastAPI REST + SSE backend for Local Web Studio
│           └── static/
│               ├── index.html     # 4-tab Local Web Studio UI
│               ├── styles.css
│               └── app.js
└── tests/
    ├── test_batch_and_playlist.py
    ├── test_checkpoints.py
    ├── test_chunker.py
    ├── test_cli.py
    ├── test_llm.py
    ├── test_loaders.py
    ├── test_models.py
    ├── test_pipeline.py
    ├── test_resolver.py
    ├── test_story_engine.py
    ├── test_studio_api.py
    ├── test_watcher.py
    └── test_worlds_and_search.py
```
