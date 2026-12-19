# Stories Database & Storyteller Agent — Implementation Plan

## Goal Description

Extend **`comprehender`** from a single-graph document/video ingester into an end-to-end **Stories Database & Co-Writing Studio** that:

1. **Collects narrative knowledge at scale** from many books (`.epub`, `.pdf`, `.txt`, `.md`, folders, URLs) and YouTube videos/playlists into a **World-aware FalkorDB knowledge graph** with hybrid graph + semantic vector search.
2. **Lets you browse, search, and pick-and-choose** Characters, Organizations, Events, Locations, and Worlds across your entire database — via both **CLI** and a lightweight **local Web Studio (`comprehender studio`)** — and combine them with **your own storyline**.
3. **Runs a staged, human-in-the-loop Storyteller Agent** that harmonizes cross-world remixes into a **Story Bible**, builds an editable **Chapter/Scene Outline**, simulates **Character Behavior** before each scene, drafts prose scene-by-scene while maintaining **live Continuity State**, supports **revisions & mid-story DB injection**, exports to **Markdown / EPUB**, and supports **opt-in publishing** of finished stories back into FalkorDB as their own `origin="generated"` World for sequels.

```mermaid
flowchart TB
    subgraph Collection["1. Multi-Source Collection (Local Gemma 4)"]
        Books["Books / Folders / URLs<br/>(comprehender ingest --world)"]
        YT["YouTube Videos & Playlists<br/>(comprehender watch --world)"]
        Batch["Batch Manifest<br/>(comprehender batch manifest.yaml)"]
        Batch --> Books
        Batch --> YT
        Books --> Pipe["4-Stage Story-Craft Extractor<br/>+ World-Scoped Entity Resolver"]
        YT --> Pipe
    end

    subgraph Storage["2. Stories Database"]
        Graph["FalkorDB Knowledge Graph<br/>World -> Source -> Character / Event / Location / Org / WorldElement<br/>Global Archetype / SocietyType Taxonomy"]
        Vec["Embedding Index (SQLite)<br/>Ollama Embeddings + Fuzzy Fallback"]
        Pipe --> Graph
        Pipe --> Vec
    end

    subgraph Interface["3. Pick & Choose Interface"]
        Studio["Local Web Studio<br/>FastAPI + Single-Page UI<br/>(comprehender studio)"]
        CLI["CLI Commands<br/>(comprehender search / story)"]
        Graph --> Studio
        Vec --> Studio
        Graph --> CLI
        Vec --> CLI
    end

    subgraph Agent["4. Staged Storyteller Agent (Configurable Story LLM)"]
        Brief["StoryBrief (brief.yaml)<br/>Picked Cast, Events, World + User Storyline"]
        S1["Stage 1: Cast & World Harmonizer<br/>-> StoryBible (editable)"]
        S2["Stage 2: Plot & Scene Architect<br/>-> StoryOutline (editable)"]
        S3["Stage 3: Scene Loop<br/>Behavior Predictor -> Scene Writer -> Continuity Tracker -> Critic"]
        S4["Stage 4: Revise / Inject DB Entity / Export MD & EPUB"]
        Brief --> S1 --> S2 --> S3 --> S4
    end

    Studio --> Brief
    CLI --> Brief
    S4 -->|"Local Project Files<br/>data/stories/<slug>/"| Proj["Story Project Workspace"]
    Proj -.->|"Opt-in Publish<br/>(origin='generated' World)"| Graph
```

---

## User Review Required

> [!IMPORTANT]
> **Backward Compatibility for Existing Graph Data**: Existing nodes in FalkorDB ingested prior to this upgrade do not have a `World` node attached. On startup/migration (and via a helper command), existing `Source` nodes without a `World` will automatically be associated with a default `"Default World"` (or per-source World if requested) so all previously ingested books/videos immediately appear in search and the Web Studio without re-ingestion.

> [!IMPORTANT]
> **Dual LLM & Embedding Configuration**:
> - **Ingestion LLM** stays on `COMPREHENDER_LLM_*` (default: local `gemma4:e4b` via Ollama).
> - **Storyteller LLM** adds independent `COMPREHENDER_STORY_LLM_*` settings (defaulting to the main LLM settings if unset, with higher default creative temperature `0.75` and `max_tokens=8192`). You can keep it 100% local (e.g., `gemma4:e4b` or a larger local model via Ollama/vLLM/unsloth) or point it at any OpenAI-compatible cloud endpoint without changing ingestion.
> - **Embeddings** add optional `COMPREHENDER_EMBEDDING_MODEL` (e.g., `nomic-embed-text` or `bge-m3` via Ollama `/api/embed`). If no embedding model is pulled/available, hybrid search automatically falls back to `rapidfuzz` + graph property matching with zero errors.

> [!NOTE]
> **Web Studio Tech Choice**: To keep dependencies lightweight and avoid a separate Node.js/npm build pipeline, the local Web Studio (`comprehender studio`) will be served directly by **FastAPI + Uvicorn** with clean, modern static HTML/CSS/vanilla JS assets bundled inside `src/comprehender/studio/static/`. New Python dependencies are minimal: `fastapi`, `uvicorn[standard]`, and `pyyaml`.

---

## Proposed Changes

Changes are grouped into 5 logical components in dependency order.

---

### Component 1: Configuration, Dual LLM & Embedding Support

#### [MODIFY] [pyproject.toml](../pyproject.toml)
Add runtime dependencies for the Story Brief YAML format and the local Web Studio:
- `fastapi>=0.115.0`
- `uvicorn[standard]>=0.32.0`
- `pyyaml>=6.0.2`

#### [MODIFY] [config.py](../src/comprehender/config.py)
Extend `Settings` with:
- **Storyteller LLM profile** (falls back to ingestion LLM settings when unset):
  - `story_llm_base_url: str | None = None`
  - `story_llm_api_key: str | None = None`
  - `story_llm_model: str | None = None`
  - `story_llm_temperature: float = 0.75`
  - `story_llm_max_tokens: int = 8192`
  - `story_llm_num_ctx: int = 32768`
  - `story_llm_think: bool = False`
  - Helper `settings.for_story_llm() -> Settings` returning a resolved `Settings` copy for the Storyteller Agent.
- **Embeddings & Storage paths**:
  - `embedding_model: str = "nomic-embed-text"` (or blank to disable vector embeddings)
  - `embedding_db: Path = Path("data/embeddings.db")`
  - `stories_dir: Path = Path("data/stories")`
  - `studio_host: str = "127.0.0.1"`
  - `studio_port: int = 8765`

#### [MODIFY] [llm.py](../src/comprehender/llm.py)
Extend `OllamaOpenAIClient` (and protocols) while keeping `complete_structured` and `complete_vision_structured` untouched:
- `complete_text(system_prompt, user_prompt, *, temperature=None, max_tokens=None) -> str`: Free-form creative prose generation (no JSON schema grammar lock) for scene drafting and revisions.
- `stream_text(system_prompt, user_prompt, *, temperature=None, max_tokens=None) -> Iterator[str]`: Token streaming for live SSE output in the Web Studio and streaming terminal output in CLI.
- `embed_texts(texts: list[str], model: str | None = None) -> list[list[float]] | None`: Calls Ollama `/api/embed` (or OpenAI `/v1/embeddings`); returns `None` cleanly if the embedding model is unavailable so search falls back seamlessly.

#### [MODIFY] [.env.example](../.env.example)
Document the new `COMPREHENDER_STORY_LLM_*`, `COMPREHENDER_EMBEDDING_*`, `COMPREHENDER_STORIES_DIR`, and `COMPREHENDER_STUDIO_*` variables.

---

### Component 2: World-Scoped Stories Database & Hybrid Search

#### [MODIFY] [models.py](../src/comprehender/models.py)
1. Add `"BELONGS_TO_WORLD"`, `"LEADS_TO"`, `"TRIGGERED_BY"` to `STRUCTURAL_EDGE_TYPES`.
2. Add optional `world_name: str | None = None` to `LoadedDocument`.
3. Enrich story-craft extraction fields (all optional with safe defaults so existing tests/data remain 100% compatible):
   - `ExtractedCharacter`: add `flaws: list[str]`, `voice_style: str`, `arc_notes: str`.
   - `ExtractedEvent`: add `conflict_type: str`, `stakes: str`, `causes: list[str]`, `consequences: list[str]`.
   - `EventCausalLink(BaseModel)`: `source_event: str`, `target_event: str`, `relation: Literal["LEADS_TO", "TRIGGERED_BY"]`, `explanation: str`.
   - `WorldExtractionResult`: add `event_links: list[EventCausalLink] = Field(default_factory=list)`.
   - `WorldSummaryOutput`: add structured story-ready world attributes: `genre: str`, `tone: str`, `magic_or_tech_rules: list[str]`, `core_conflicts: list[str]`.

#### [MODIFY] [graph.py](../src/comprehender/graph.py)
Upgrade FalkorDB graph model to first-class **Worlds**:
- **New `World` Node**:
  - Properties: `id`, `name`, `normalized_name`, `origin` (`"ingested"` | `"generated"`), `genre`, `tone`, `summary`, `magic_or_tech_rules`, `core_conflicts`, `world_summary_markdown`, `created_at`, `updated_at`.
  - Indexes on `World(id)` and `World(normalized_name)`.
  - Structural links:
    - `(:Source)-[:BELONGS_TO_WORLD]->(:World)`
    - `(:Character|Organization|Location|Event|WorldElement)-[:BELONGS_TO_WORLD]->(:World)`
    - `(:Event)-[:LEADS_TO {explanation, source_id}]->(:Event)`
- **World-scoped queries & methods**:
  - `upsert_world(name, *, origin="ingested", ...) -> str`
  - `link_source_to_world(source_id, world_id)` and `link_entity_to_world(label, entity_id, world_id)`
  - `ensure_default_world_migration()`: migrates any legacy `Source`/entity nodes lacking `BELONGS_TO_WORLD` into `"Default World"`.
  - Update `list_entities_for_resolution(label, world_id: str | None = None)` so entity resolution scopes to the target `World` (preventing cross-book collisions while merging multi-volume/multi-episode series within the same World!).
  - Update `upsert_character` & `upsert_event` to merge the new story-craft fields (`flaws`, `voice_style`, `arc_notes`, `conflict_type`, `stakes`, `causes`, `consequences`) and `link_event_causality(...)`.
  - Add `get_world_bundle(world_id)`, `get_event_dossier(event_id)`, `get_subgraph_for_selection(world_ids, character_ids, event_ids, location_ids, org_ids)` — returns rich structured dossiers + pairwise relationships among selected actors + 1-hop context for the Storyteller Agent.
  - Extend `list_nodes(kind, ..., world_id=None, archetype=None)` to support `"worlds"` and filtering by world/archetype.

#### [MODIFY] [resolver.py](../src/comprehender/resolver.py)
- Add `world_id: str | None = None` parameter to `EntityResolver.__init__`.
- Pass `world_id` into `graph.list_entities_for_resolution(label, world_id=self.world_id)` so cross-document merging occurs **within the same World** (e.g., Book 1 + Book 2 + Episode 1–12 of a series), while unrelated Worlds stay cleanly separated.

#### [NEW] [search.py](../src/comprehender/search.py)
**Hybrid Graph + Semantic Vector Search Engine**:
- `EmbeddingStore` backed by local SQLite (`data/embeddings.db`) storing `(entity_id, label, world_id, text_hash, model, vector_blob)` — zero external vector DB dependency, works regardless of FalkorDB version.
- `HybridSearchIndex`:
  - `index_entities(graph, llm, *, world_id=None)`: builds compact searchable text cards for `World`, `Character`, `Organization`, `Event`, `Location`, `WorldElement` (including traits, flaws, archetypes, society types, summary) and computes/caches embeddings when an embedding model is configured.
  - `search(query, *, labels=None, world_id=None, archetype=None, society_type=None, limit=20) -> list[SearchHit]`:
    - Combines structured Cypher filters (`world_id`, `archetype`, `society_type`) + cosine similarity on cached vectors (when available) + `rapidfuzz` lexical/token matching as fallback/hybrid reranker.
    - Returns rich card dicts ready for both CLI tables and the Web Studio UI.

---

### Component 3: Multi-Book & YouTube Batch Ingestion Pipeline

#### [MODIFY] [extractor.py](../src/comprehender/extractor.py)
- Update Stage A prompt (`extract_cast`) to also capture `flaws`, `voice_style`, and `arc_notes`.
- Update Stage C prompt (`extract_world`) to also capture `conflict_type`, `stakes`, `causes`, `consequences`, and `event_links` (`LEADS_TO` / `TRIGGERED_BY`).
- Accept `world_name: str | None = None` on `ingest_document(...)`:
  - Resolves/creates the `World` node (defaulting to the document title or explicit `--world` name).
  - Instantiates `EntityResolver(..., world_id=world_id)`.
  - Links `Source` and all touched entities to the `World` node via `BELONGS_TO_WORLD` and upserts `event_links`.

#### [MODIFY] [watcher.py](../src/comprehender/watcher.py)
- Add `expand_video_targets(target: str, *, max_videos: int | None = None) -> list[str]`:
  - Detects YouTube playlist / channel URLs (e.g., `list=`, `/playlist`, `/@channel`, `/videos`) and uses `yt-dlp --flat-playlist --dump-single-json` to enumerate individual video URLs in order.
  - Passes single video URLs or local video files/folders through cleanly.

#### [NEW] [batch.py](../src/comprehender/batch.py)
**Batch Collection Orchestrator (`comprehender batch <manifest.yaml>`)**:
- Pydantic schema `BatchManifest` supporting declarative multi-world ingestion from books, folders, URLs, YouTube videos, and YouTube playlists:
  ```yaml
  worlds:
    - name: "Eldoria Chronicles"
      lang: en
      sources:
        - type: book
          path: ./books/eldoria_vol1.epub
        - type: book
          path: ./books/eldoria_vol2.pdf
        - type: youtube_playlist
          url: https://www.youtube.com/playlist?list=...
          visual: true
          frames_per_window: 2
    - name: "Neo-Tokyo Noir"
      lang: ja
      sources:
        - type: youtube
          url: https://www.youtube.com/watch?v=...
          visual: false
  ```
- Runs each item sequentially with existing SQLite checkpoint resume, catches/logs per-source failures without aborting the batch, updates World summaries, and refreshes the `HybridSearchIndex` after each World completes.

#### [MODIFY] [summarizer.py](../src/comprehender/summarizer.py)
- Extend `summarize_world` to support `world_query: str | None = None` (first-class `World` node synthesis in addition to `--source` and global), persisting structured `genre`, `tone`, `magic_or_tech_rules`, `core_conflicts`, and Markdown summary onto the `World` node.
- Include `flaws`, `voice_style`, and `arc_notes` in `render_character_markdown` and `summarize_character`.

---

### Component 4: Multi-Stage Storyteller Agent (`src/comprehender/story/`)

A clean, modular package independent of CLI/Web layers so both CLI and Web Studio share the exact same engine:

```text
src/comprehender/story/
├── __init__.py
├── models.py        # StoryBrief, StoryBible, StoryOutline, SceneBeat, BehaviorPlan, StoryState, CriticReport
├── project.py       # Local StoryProjectStore (data/stories/<slug>/), MD/EPUB export, opt-in publish_to_graph
├── retriever.py     # Pulls full FalkorDB subgraphs & dossiers for selected worlds/characters/events/locations
├── harmonizer.py    # Stage 1: Cast & World Harmonizer -> editable StoryBible
├── architect.py     # Stage 2: Interactive Plot & Scene Beat Architect -> editable StoryOutline
├── behavior.py      # Stage 3a: Character Behavior & Reaction Predictor (pre-scene simulation)
└── writer.py        # Stage 3b/4: Scene Writer (sync + streaming), Continuity State Updater, Critic & Revision, Mid-story DB Injection
```

#### [NEW] [src/comprehender/story/models.py](../src/comprehender/story/models.py)
Core Pydantic models for every checkpoint artifact:
- `StoryFormat = Literal["short_story", "novel", "light_novel", "narration_script"]`
- `RemixMode = Literal["faithful", "harmonized_adaptation", "portal_crossover"]`
- `PickedCharacter`: `entity_id: str | None` (None for user-created original character), `name`, `source_world`, `role_in_story` (e.g., protagonist, antagonist, mentor, wildcard), `custom_notes`.
- `PickedEvent`: `entity_id: str`, `name`, `source_world`, `placement_hint` (e.g., `"inciting_incident"`, `"midpoint"`, `"climax"`, `"any"`), `adaptation_notes`.
- `StoryBrief`: `slug`, `title`, `format`, `remix_mode`, `language` (`auto`|`en`|`ja`), `tone`, `pov` (`third_limited`|`first_person`|`omniscient`), `target_chapters`, `scenes_per_chapter`, `words_per_scene`, `primary_world_id`, `secondary_world_ids`, `characters: list[PickedCharacter]`, `events: list[PickedEvent]`, `location_ids: list[str]`, `organization_ids: list[str]`, `storyline: str`, `constraints: list[str]`.
- `HarmonizedCharacter`: `id`, `name`, `origin_world`, `adapted_background`, `role_in_story`, `traits`, `flaws`, `goals`, `behavioral_tendencies`, `voice_style`, `starting_location`, `starting_relationships: list[str]`.
- `StoryBible`: `premise`, `world_name`, `world_rules`, `setting_overview`, `locations`, `organizations`, `cast: list[HarmonizedCharacter]`, `adapted_events`, `initial_relationships`, `themes`, `style_guide`.
- `SceneBeat`: `scene_id`, `chapter_number`, `scene_number`, `title`, `pov_character`, `location`, `present_characters`, `incorporated_events`, `dramatic_goal`, `conflict`, `outcome`, `emotional_shift`, `status` (`"planned"` | `"drafted"` | `"revised"`).
- `ChapterPlan`: `chapter_number`, `title`, `summary`, `scenes: list[SceneBeat]`.
- `StoryOutline`: `logline`, `chapters: list[ChapterPlan]`.
- `CharacterBehaviorPlan`: per-character pre-scene behavioral forecast (`character_name`, `current_emotional_state`, `immediate_objective`, `hidden_tension`, `predicted_actions_and_reactions`, `voice_cues`).
- `SceneBehaviorBrief`: `scene_id`, `character_plans: list[CharacterBehaviorPlan]`, `expected_friction_points: list[str]`.
- `StoryState`: live continuity ledger (`completed_scenes`, `current_timeline_marker`, `character_states: dict[str, CharacterLiveState]`, `relationship_deltas: list[str]`, `open_plot_threads: list[str]`, `resolved_plot_threads: list[str]`, `recent_scene_summaries: list[str]`).
- `SceneStateDelta`: structured diff extracted after drafting each scene to update `StoryState`.
- `CriticReport`: `in_character_score` (1–5), `world_consistency_score` (1–5), `pacing_score` (1–5), `issues: list[str]`, `suggested_fixes: list[str]`.

#### [NEW] [src/comprehender/story/retriever.py](../src/comprehender/story/retriever.py)
- `StoryContextRetriever(graph: FalkorGraphStore)`:
  - Builds a compact, rich `PickedContextBundle` from a `StoryBrief`:
    - Primary & secondary World summaries, rules, locations, organizations, world elements.
    - Full Character dossiers (traits, flaws, goals, behavioral tendencies, voice style, archetypes/society types, existing relationships—highlighting any relationships between *two* picked characters!).
    - Full Event dossiers (summary, stakes, conflict type, original participants, causal chains).
    - Keeps context cleanly budgeted so it works reliably on both 16K–32K local models and larger endpoints.

#### [NEW] [src/comprehender/story/harmonizer.py](../src/comprehender/story/harmonizer.py)
- **Stage 1 — Cast & World Harmonizer**:
  - Takes `StoryBrief` + `PickedContextBundle`.
  - Respects `remix_mode`:
    - `harmonized_adaptation` (default): seamlessly adapts imported characters/events from other books/videos into the primary World's setting and rules while preserving their personality, flaws, behavioral tendencies, archetype, and voice.
    - `portal_crossover`: preserves characters' original-world backgrounds as an explicit crossover/isekai collision.
    - `faithful`: stays strictly within the primary World's canon rules and relationships.
  - Emits a structured `StoryBible` saved to `data/stories/<slug>/bible.json` (editable by user in Studio or YAML/JSON before Stage 2).

#### [NEW] [src/comprehender/story/architect.py](../src/comprehender/story/architect.py)
- **Stage 2 — Interactive Outline & Scene Beat Architect**:
  - `generate_outline(brief, bible) -> StoryOutline`: Translates user's `storyline`, `format` template (short story / novel / light novel / narration script), and picked `events` (honoring placement hints) into a chapter-by-chapter, scene-by-scene beat sheet.
  - `revise_outline(brief, bible, current_outline, feedback: str) -> StoryOutline`: Lets the user give natural-language feedback ("make Chapter 2 darker", "swap the betrayal to Chapter 4", "add a quiet bonding scene between A and B") and updates the outline cleanly.

#### [NEW] [src/comprehender/story/behavior.py](../src/comprehender/story/behavior.py)
- **Stage 3a — Character Behavior Predictor**:
  - `predict_scene_behavior(bible, scene_beat, state) -> SceneBehaviorBrief`:
  - Uses each present character's `traits`, `flaws`, `goals`, `behavioral_tendencies`, `voice_style`, and live `StoryState` (what they currently know, recent injuries/betrayals, shifting alliances) to forecast how they will react to the scene's conflict and to each other.
  - Directly grounds dialogue and decisions so characters stay recognizably themselves instead of collapsing into generic LLM voices.

#### [NEW] [src/comprehender/story/writer.py](../src/comprehender/story/writer.py)
- **Stage 3b — Scene Writer, Continuity Engine & Critic**:
  - `draft_scene(brief, bible, outline, scene_beat, state, behavior_brief, *, stream=False)`:
    - Format-aware prompting (`short_story`, `novel`, `light_novel`, `narration_script`) + language directive (`en`/`ja`/`auto`).
    - Conditions on: Story Bible subset for present cast/location, live `StoryState`, last 2 scene summaries + trailing prose snippet for smooth continuity, `SceneBeat`, and `SceneBehaviorBrief`.
  - `update_story_state(state, scene_beat, drafted_prose) -> tuple[StoryState, SceneStateDelta]`:
    - Structured extraction pass updating character locations, knowledge, emotional/physical status, relationship shifts, and plot threads.
  - `critique_scene(bible, scene_beat, state, drafted_prose) -> CriticReport`:
    - Optional automated continuity & character-consistency check.
  - `revise_scene(brief, bible, scene_beat, state, current_prose, feedback: str, *, stream=False)`:
    - Targeted scene rewrite incorporating user feedback or Critic fixes, then refreshes `StoryState`.
  - `inject_entity_mid_story(brief, bible, state, entity_label, entity_dossier, integration_note: str)`:
    - Harmonizes a newly picked DB Character, Event, or Location into the *active* `StoryBible` and `StoryState` mid-story without breaking prior chapters.

#### [NEW] [src/comprehender/story/project.py](../src/comprehender/story/project.py)
- `StoryProjectStore(base_dir: Path)`:
  - Layout per story under `data/stories/<slug>/`:
    ```text
    data/stories/<slug>/
    ├── brief.yaml          # Human-editable StoryBrief
    ├── bible.json          # Stage 1 StoryBible
    ├── outline.json        # Stage 2 StoryOutline
    ├── state.json          # Live StoryState continuity ledger
    ├── behavior/           # Saved per-scene SceneBehaviorBrief JSONs
    ├── scenes/             # Individual scene prose (ch01_sc01.md) + revision backups
    └── exports/            # Compiled full story (.md and .epub)
    ```
  - `export_markdown(slug) -> Path` and `export_epub(slug) -> Path` (reusing `ebooklib`, already installed!).
  - `publish_to_graph(slug, graph, llm, *, world_name=None)`:
    - Opt-in publish: creates a dedicated `World` node with `origin="generated"` and a `Source` node for the finished story, then writes the story's characters, organizations, locations, events, and final relationships into FalkorDB scoped strictly to that generated World (never mutating ingested canon Worlds), and indexes them for search so sequels can pick them!

---

### Component 5: CLI Extensions & Lightweight Local Web Studio (`comprehender studio`)

#### [MODIFY] [cli.py](../src/comprehender/cli.py)
Add clean CLI commands (preserving 100% of existing commands and flags):
- Update `ingest` and `watch`:
  - Add `--world TEXT` option to assign sources to a named `World` (auto-defaults to source title if omitted).
  - `watch` automatically handles YouTube playlists/channels (with `--max-videos N`).
  - Auto-indexes touched entities into `HybridSearchIndex` after ingestion.
- New top-level commands:
  - `comprehender batch <manifest.yaml> [--dry-run] [--no-summarize]`
  - `comprehender search <query> [--kind character|event|world|location|org] [--world NAME] [--archetype NAME] [--limit N]`
  - `comprehender reindex` (rebuilds embedding index & runs legacy World migration)
  - `comprehender studio [--host 127.0.0.1] [--port 8765] [--no-browser]` (launches the local Web Studio)
- Update `list`: add `worlds` kind + optional `--world` filter.
- Update `summarize world`: add `--world NAME` option alongside `--source`.
- New `story` subcommand group (`comprehender story ...`):
  - `story new <slug>` (interactive brief creation or from flags/YAML)
  - `story list`
  - `story harmonize <slug>` (Stage 1 -> `bible.json`)
  - `story outline <slug> [--feedback "..."]` (Stage 2 -> `outline.json`)
  - `story draft <slug> [--scene ch01_sc01 | --next | --all] [--critic]` (Stage 3)
  - `story revise <slug> <scene_id> --feedback "..."`
  - `story inject <slug> <character|event|location> <name_or_id> --note "..."`
  - `story export <slug> [--format md|epub]`
  - `story publish <slug> [--world-name "..."]`

#### [NEW] [src/comprehender/studio/server.py](../src/comprehender/studio/server.py)
Lightweight **FastAPI** backend exposing clean JSON + SSE endpoints:
- **Database Browse & Search API**:
  - `GET /api/stats`, `GET /api/worlds`, `GET /api/worlds/{world_id}`
  - `GET /api/search?q=...&kind=...&world_id=...&archetype=...`
  - `GET /api/entities/{label}/{entity_id}` (full dossier card)
  - `GET /api/taxonomy` (Archetypes & SocietyTypes for filter pills)
- **Story Project & Agent API**:
  - `GET /api/stories`, `POST /api/stories`, `GET /api/stories/{slug}`, `PUT /api/stories/{slug}/brief`
  - `POST /api/stories/{slug}/harmonize` & `PUT /api/stories/{slug}/bible`
  - `POST /api/stories/{slug}/outline` & `POST /api/stories/{slug}/outline/revise` & `PUT /api/stories/{slug}/outline`
  - `POST /api/stories/{slug}/scenes/{scene_id}/behavior` (preview behavior plan)
  - `POST /api/stories/{slug}/scenes/{scene_id}/draft` (SSE streaming prose + auto continuity update!)
  - `POST /api/stories/{slug}/scenes/{scene_id}/critique`
  - `POST /api/stories/{slug}/scenes/{scene_id}/revise` (SSE streaming revision)
  - `POST /api/stories/{slug}/inject` (mid-story DB entity injection)
  - `POST /api/stories/{slug}/export?format=md|epub` (download file)
  - `POST /api/stories/{slug}/publish` (opt-in write to FalkorDB as `origin="generated"` World)

#### [NEW] [src/comprehender/studio/static/](../src/comprehender/studio/static/)
Zero-build-step local web app (`index.html`, `styles.css`, `app.js`):
- **Tab 1 — Library & Story Basket**: Search bar (hybrid semantic + keyword), filter chips (World, Archetype, SocietyType, Kind: Worlds / Characters / Events / Locations / Organizations), inspectable detail drawer showing full traits/flaws/relationships/events, and one-click **"Add to Story Basket"** with persistent right-hand basket summary.
- **Tab 2 — Story Brief & Story Bible**: Paste/write your storyline, pick format template (`Short Story`, `Novel`, `Light Novel`, `Narration Script`), remix mode, tone, POV, language, per-character role overrides, per-event placement hints → click **Harmonize Story Bible** → review & edit the generated Story Bible directly in-browser.
- **Tab 3 — Outline Architect**: Click **Generate Outline**, inspect Chapter & Scene Beat cards, edit beat fields directly or type revision feedback ("add more tension between X and Y in Chapter 2") to iterate with the agent.
- **Tab 4 — Writing Desk**: Select any scene → preview **Character Behavior Forecast** → click **Draft Scene** (streams prose live!) → view updated **Continuity State Sidebar** (character states, open plot threads, relationship shifts) → run **Critic Check**, **Revise Scene with Feedback**, **Inject Entity from DB**, **Export MD / EPUB**, or **Publish to Graph**.

---

## Verification Plan

### Automated Tests
All new components will be covered with fast, deterministic unit & integration tests (using mocked LLMs and in-memory/fake FalkorDB stores matching the existing test patterns in `tests/`):

- `tests/test_worlds_and_search.py`: World node creation, World-scoped entity resolution (verifying two identically named characters in *different* Worlds do **not** merge, while volumes in the *same* World **do** merge), legacy default-world migration, `EmbeddingStore` cosine ranking, and graceful fuzzy fallback when embeddings are disabled/unavailable.
- `tests/test_batch_and_playlist.py`: `BatchManifest` YAML parsing, `expand_video_targets` playlist expansion (mocked `yt-dlp`), and per-source fault isolation in `BatchIngestor`.
- `tests/test_story_engine.py`: End-to-end staged Storyteller Agent test (`StoryBrief` -> `Harmonizer` -> `Architect` -> `BehaviorPredictor` -> `SceneWriter` -> `StoryState` continuity updates -> `Critic` -> `Revise` -> `Mid-story DB injection` -> Markdown & EPUB export -> `publish_to_graph` verifying `origin="generated"` World isolation).
- `tests/test_studio_api.py`: FastAPI `TestClient` tests covering database browsing/search, story CRUD, harmonize/outline/draft SSE streaming, mid-story inject, export, and publish endpoints.
- Regression check on all existing `tests/test_*.py` + linter.

Exact commands to run after implementation:
```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src tests
```

### Manual Verification
1. Start FalkorDB (`docker compose up -d`) and Ollama (`gemma4:e4b`, plus optional `nomic-embed-text`).
2. Run `uv run comprehender status` and `uv run comprehender reindex` to verify service health and World migration.
3. Ingest 2 distinct sample sources under different `--world` names (e.g., a book + a YouTube video or local text) and verify via `uv run comprehender list worlds` and `uv run comprehender search "<trait or theme>"`.
4. Launch `uv run comprehender studio`, open `http://127.0.0.1:8765`, pick characters/events/world from the Library into a Story Basket, enter a custom storyline, walk through **Harmonize → Outline → Behavior Preview → Draft Scene → Revise → Export Markdown/EPUB**, and test **Publish to Graph** to confirm the generated story appears as an isolated `origin="generated"` World.
