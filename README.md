# Comprehender

A **Stories Database & Co-Writing Studio** backed by **FalkorDB** and local **Gemma 4** (plus optional larger local or OpenAI-compatible LLMs for creative writing).

Comprehender reads local books, documents, journals, web articles, and watches YouTube videos & playlists (captions + `ffmpeg` keyframes + Gemma 4 vision), extracts World-scoped Characters, Organizations, Locations, Events, causal links, emergent `SocietyType → Archetype` taxonomies, and story-making relationships into **FalkorDB**, lets you **search and pick-and-choose** elements from across your library in a **local Web Studio** or **CLI**, and runs a **multi-stage Storyteller Agent** to harmonize, outline, simulate character behavior, draft, revise, export (Markdown / EPUB), and optionally publish finished stories back into the graph for sequels.

- Architecture Specification: [design.md](design.md)
- Stories Database & Storyteller Implementation Plan: [docs/implementation_plan.md](docs/implementation_plan.md)
- Walkthrough & Verification Summary: [docs/walkthrough.md](docs/walkthrough.md)

---

## Features

- **Multi-Format Ingestion, Playlists & Batch Collection**:
  - Reads `.txt`, `.md`/`.markdown`, `.pdf` (PyMuPDF), `.epub` (ebooklib), folders, and HTTP(S) URLs (`comprehender ingest --world "<World>"`).
  - Watches YouTube videos, **playlists/channels**, and local light-novel/manga videos (`comprehender watch --world "<World>"`) combining timestamped transcripts (`yt-dlp` captions or optional `faster-whisper`) with `ffmpeg` keyframe sampling + **Gemma 4 vision** analysis (full English and Japanese/CJK support).
  - Declarative **YAML batch manifests** (`comprehender batch manifest.yaml`) for ingesting many books & YouTube playlists across multiple Worlds with per-source fault isolation and checkpoint resume.
- **World-Scoped Stories Database (FalkorDB)**:
  - First-class `World` nodes (`origin`: `ingested` or `generated`) isolate cross-book entity resolution per World so multi-volume series merge cleanly while unrelated books/videos never collide on shared character names.
  - Rich story-craft extraction: Characters (`traits`, `flaws`, `goals`, `behavioral_tendencies`, `voice_style`, `arc_notes`), Organizations, Locations (`atmosphere`), Events (`conflict_type`, `stakes`, `causes`, `consequences`, causal `LEADS_TO` edges), `WorldElement` nodes, emergent story relationships, and global `SocietyType → Archetype` classifications.
- **Hybrid Graph + Semantic Vector Search**:
  - Local SQLite embedding index (`data/embeddings.db`) powered by Ollama `/api/embed` (e.g., `nomic-embed-text`) with automatic `rapidfuzz` lexical/graph fallback (`comprehender search`, `comprehender reindex`).
- **Staged Storyteller Agent (`comprehender story ...`)**:
  - **Stage 1 — Cast & World Harmonizer**: pulls full FalkorDB subgraphs & pairwise character relationships for your picked Worlds, Characters, and Events, harmonizing cross-world remixes (`harmonized_adaptation`, `portal_crossover`, or `faithful`) into an editable **Story Bible**.
  - **Stage 2 — Plot & Scene Architect**: builds and iteratively revises a chapter/scene beat sheet supporting `short_story`, `novel`, `light_novel`, and `narration_script` templates (EN / JA / auto).
  - **Stage 3 — Behavior Predictor, Scene Writer & Continuity Tracker**: simulates each present character's emotional state, hidden tension, likely reactions, and voice cues before drafting prose, automatically tracks live continuity state (`state.json`) across scenes, and provides an automated **Critic** + scene **Reviser**.
  - **Stage 4 — Mid-Story DB Injection, Export & Sequel Publishing**: inject new DB Characters/Events/Locations mid-story, export compiled **Markdown (`.md`)** or **EPUB (`.epub`)**, and opt-in **Publish to FalkorDB** as an isolated `origin="generated"` World so sequels can build on your finished stories.
- **Local Web Studio (`comprehender studio`)**:
  - Lightweight FastAPI + single-page browser studio (`http://127.0.0.1:8765`) for searching/filtering cards across your Stories Database, assembling a **Story Basket**, editing your Story Brief / Bible / Outline, streaming drafted scenes live, reviewing live continuity state, and exporting or publishing.
- **Dual LLM Profiles**:
  - Run local **Gemma 4 E4B** (`COMPREHENDER_LLM_*`) for fast structured ingestion, and configure an independent **Storyteller LLM** (`COMPREHENDER_STORY_LLM_*`) pointing to a larger local model (Ollama / vLLM / Unsloth) or any OpenAI-compatible API for creative prose.

---

## Prerequisites

- **Python** `3.12` or `3.13` and [`uv`](https://docs.astral.sh/uv/)
- **Docker** (for running local FalkorDB + FalkorDB Browser UI)
- **Ollama** with **Gemma 4 E4B** (and optional local embedding model):
  ```bash
  ollama pull gemma4:e4b
  ollama pull nomic-embed-text   # optional, for semantic vector search
  ```
- **For `comprehender watch` (YouTube / local videos)**:
  - **`ffmpeg`** (and `ffprobe`) on `PATH` for keyframe extraction in `--visual` mode
  - **Node.js**, **Deno**, or **Bun** on `PATH` (auto-detected by `yt-dlp`)
  - Optional: `uv sync --extra whisper` (`faster-whisper`) for local CPU transcription fallback when a video has no captions

---

## Quickstart

### 1. Install dependencies

```bash
uv sync --extra dev
```

### 2. Configure environment (optional)

```bash
cp .env.example .env
```

Edit `.env` to customize your ingestion LLM, Storyteller LLM, embedding model, or FalkorDB settings.

### 3. Start FalkorDB

```bash
docker compose up -d
```

- FalkorDB server: `localhost:6379`
- FalkorDB Browser UI: `http://localhost:3000`

### 4. Verify connectivity

```bash
uv run comprehender status
```

---

## Usage

### 1. Collect books, URLs & YouTube videos into Worlds

```bash
# Ingest a book, folder, or URL into a named World
uv run comprehender ingest path/to/book.epub --world "Eldoria Chronicles"
uv run comprehender ingest ./journals/ --world "Eldoria Chronicles"
uv run comprehender ingest https://www.gutenberg.org/files/1342/1342-0.txt --world "Regency England"

# Dry-run preview without writing to FalkorDB
uv run comprehender ingest path/to/article.md --dry-run --output-json preview.json

# Watch a YouTube video, playlist/channel, or local video folder
uv run comprehender watch "https://www.youtube.com/watch?v=7hGz8MVVVfo" --world "Isekai Saga" --lang ja
uv run comprehender watch "https://www.youtube.com/playlist?list=..." --world "Isekai Saga" --max-videos 5
uv run comprehender watch ./episodes/ --world "Isekai Saga" --no-visual --lang ja

# Batch-ingest many books & YouTube playlists from a YAML manifest
uv run comprehender batch ./manifest.yaml
```

Example `manifest.yaml`:

```yaml
worlds:
  - name: "Eldoria Chronicles"
    lang: en
    sources:
      - type: book
        path: ./books/eldoria_vol1.epub
      - type: youtube_playlist
        url: https://www.youtube.com/playlist?list=...
        visual: true
        frames_per_window: 2
        max_videos: 10
```

### 2. Browse, search & summarize your Stories Database

```bash
# Hybrid semantic + graph search across Worlds, Characters, Events, Locations & Organizations
uv run comprehender search "cynical mentor" --kind character
uv run comprehender search "palace coup" --kind event --world "Eldoria Chronicles"
uv run comprehender search "" --archetype Rebel

# Migrate legacy untagged nodes and refresh embedding vectors
uv run comprehender reindex

# List nodes
uv run comprehender list worlds
uv run comprehender list characters --world "Eldoria Chronicles"
uv run comprehender list events
uv run comprehender list archetypes
uv run comprehender list society-types
uv run comprehender list sources

# Generate / export Character & World dossiers
uv run comprehender summarize character "Elizabeth Bennet" --refresh --export dossiers/elizabeth.md
uv run comprehender summarize world --world "Eldoria Chronicles" --refresh --export dossiers/eldoria.md

# Consolidate near-duplicate taxonomy labels or manually merge entities
uv run comprehender consolidate --dry-run
uv run comprehender merge Character "Lizzy" "Elizabeth Bennet"
```

### 3. Pick & choose and co-write in the Local Web Studio

```bash
uv run comprehender studio
# Opens http://127.0.0.1:8765
# Options: --host 127.0.0.1 --port 8765 --model gemma4:27b --no-browser
```

The Studio walks through 4 tabs:
1. **Library & Story Basket** — search/filter Worlds, Characters, Events, Locations, and Organizations; inspect full dossiers; click to assemble your cast, events, and primary World.
2. **Story Brief & Story Bible** — write your storyline, pick format/remix mode/tone/language, and harmonize cross-world elements into an editable Story Bible.
3. **Outline Architect** — generate chapter/scene beats and iteratively revise them with natural-language feedback.
4. **Writing Desk** — preview Character Behavior Forecasts, stream drafted scenes live, view the live Continuity State sidebar, run Critic checks & scene revisions, inject new DB entities mid-story, export `.md` / `.epub`, or publish finished stories back to FalkorDB.

### 4. Drive the Storyteller Agent from CLI

```bash
# Create a Story Brief (saved to data/stories/<slug>/brief.yaml)
uv run comprehender story new "Ashes of Eldoria" \
  --world "Eldoria Chronicles" \
  -c "Elena:protagonist" -c "Vespera:mentor" \
  -e "The Red Toast:climax" \
  --format light_novel --remix harmonized_adaptation \
  --storyline "Elena uncovers a conspiracy before the coronation banquet."

# Stage 1 -> Stage 2 -> Stage 3 -> Export & Opt-in Publish
uv run comprehender story harmonize ashes-of-eldoria
uv run comprehender story outline ashes-of-eldoria
uv run comprehender story outline ashes-of-eldoria --feedback "Move the betrayal to Chapter 2"
uv run comprehender story draft ashes-of-eldoria --next --critic
uv run comprehender story revise ashes-of-eldoria ch01_sc01 --feedback "Sharpen dialogue tension"
uv run comprehender story inject ashes-of-eldoria Character "Inspector Kai" --note "Arrives hunting a cipher"
uv run comprehender story export ashes-of-eldoria --format epub
uv run comprehender story publish ashes-of-eldoria
```

---

## Configuration

All settings can be set via environment variables or `.env` (see [.env.example](.env.example)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COMPREHENDER_LLM_BASE_URL` | `http://localhost:11434/v1` | Ingestion LLM endpoint (Ollama native `/api/chat` or OpenAI-compatible) |
| `COMPREHENDER_LLM_MODEL` | `gemma4:e4b` | Model used for structured extraction & vision |
| `COMPREHENDER_LLM_NUM_CTX` | `16384` | Context window size for extraction |
| `COMPREHENDER_STORY_LLM_BASE_URL` | *(inherits main)* | Optional separate endpoint for the Storyteller Agent |
| `COMPREHENDER_STORY_LLM_API_KEY` | *(inherits main)* | Optional API key for the Storyteller LLM |
| `COMPREHENDER_STORY_LLM_MODEL` | *(inherits main)* | Optional larger local or cloud model for creative writing |
| `COMPREHENDER_STORY_LLM_TEMPERATURE` | `0.75` | Creative prose temperature |
| `COMPREHENDER_STORY_LLM_MAX_TOKENS` | `8192` | Max tokens per drafted scene / Story Bible |
| `COMPREHENDER_EMBEDDING_MODEL` | `nomic-embed-text` | Ollama/OpenAI embedding model for hybrid search (blank = fuzzy only) |
| `COMPREHENDER_EMBEDDING_DB` | `data/embeddings.db` | Local SQLite cache for entity vectors |
| `COMPREHENDER_FALKORDB_HOST` | `localhost` | FalkorDB hostname |
| `COMPREHENDER_FALKORDB_PORT` | `6379` | FalkorDB port |
| `COMPREHENDER_FALKORDB_GRAPH` | `comprehender` | Target FalkorDB graph name |
| `COMPREHENDER_STORIES_DIR` | `data/stories` | Directory for local Story Project workspaces |
| `COMPREHENDER_STUDIO_HOST` | `127.0.0.1` | Bind host for `comprehender studio` |
| `COMPREHENDER_STUDIO_PORT` | `8765` | Bind port for `comprehender studio` |
| `COMPREHENDER_OUTPUT_LANGUAGE` | `auto` | Output language (`auto`, `ja`, `en`) |

---

## Development

```bash
# Run tests
uv run pytest -v

# Run linter
uv run ruff check src tests
```
