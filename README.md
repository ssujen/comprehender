# Comprehender

A **Stories Database, Local Web Studio & Autonomous Storyteller Agent** backed by **FalkorDB**, local **Gemma 4** (Ollama / Unsloth), and optional cloud creative models such as **Google Cloud Vertex AI (Gemini Helium)**.

Comprehender reads local books, documents, journals, web articles, and watches YouTube videos & playlists (captions + `ffmpeg` keyframes + Gemma 4 vision), extracts World-scoped Characters, Organizations, Locations, Events, causal links, emergent `SocietyType → Archetype` taxonomies, and story-making relationships into **FalkorDB**, lets you **search and pick-and-choose** elements from across your library in a **local Web Studio** or **CLI**, and runs either a **step-by-step Storyteller workflow** or an **autonomous multi-agent Showrunner** (with tool calling, Critic-threshold self-revision, approval gates, and live SSE streaming) to produce, export (Markdown / EPUB), and optionally publish finished stories back into the graph for sequels.

### Documentation
- **User Instruction Manual**: [docs/user_manual.md](docs/user_manual.md)
- **Story Writing Primer (Database-Grounded Craft & Studio Guide)**: [docs/story_writing_primer.md](docs/story_writing_primer.md)
- **Architecture Specification**: [design.md](design.md)
- **Autonomous Agent Roadmap & Implementation Plan**: [docs/autonomous_agent_roadmap.md](docs/autonomous_agent_roadmap.md)
- **Original Stories Database Implementation Plan**: [docs/implementation_plan.md](docs/implementation_plan.md)
- **Walkthrough & Verification Summary**: [docs/walkthrough.md](docs/walkthrough.md)

---

## Features

- **Multi-Format Ingestion, Playlists & Batch Collection**:
  - Reads `.txt`, `.md`/`.markdown`, `.pdf` (PyMuPDF), `.epub` (ebooklib), folders, and HTTP(S) URLs (`comprehender ingest --world "<World>"`).
  - Watches YouTube videos, **playlists/channels**, and local light-novel/manga videos (`comprehender watch --world "<World>"`) combining timestamped transcripts (`yt-dlp` captions or optional `faster-whisper`) with `ffmpeg` keyframe sampling + **Gemma 4 vision** analysis (full English and Japanese/CJK support).
  - Declarative **YAML batch manifests** (`comprehender batch manifest.yaml`; see [manifest.example.yaml](manifest.example.yaml)) for ingesting many books & YouTube playlists across multiple Worlds with per-source fault isolation and checkpoint resume.
- **World-Scoped Stories Database (FalkorDB)**:
  - First-class `World` nodes (`origin`: `ingested` or `generated`) isolate cross-book entity resolution per World so multi-volume series merge cleanly while unrelated books/videos never collide on shared character names.
  - Rich story-craft extraction: Characters (`traits`, `flaws`, `goals`, `behavioral_tendencies`, `voice_style`, `arc_notes`), Organizations, Locations (`atmosphere`), Events (`conflict_type`, `stakes`, `causes`, `consequences`, causal `LEADS_TO` edges), `WorldElement` nodes, emergent story relationships, and global `SocietyType → Archetype` classifications.
- **Hybrid Graph + Semantic Vector Search**:
  - Local SQLite embedding index (`data/embeddings.db`) powered by Ollama `/api/embed` (e.g., `nomic-embed-text`) with automatic `rapidfuzz` lexical/graph fallback (`comprehender search`, `comprehender reindex`).
- **Staged Storyteller Workflow (`comprehender story ...`)**:
  - **Stage 1 — Cast & World Harmonizer**: pulls full FalkorDB subgraphs & pairwise character relationships for your picked Worlds, Characters, and Events, harmonizing cross-world remixes (`harmonized_adaptation`, `portal_crossover`, or `faithful`) into an editable **Story Bible**.
  - **Stage 2 — Plot & Scene Architect**: builds and iteratively revises a chapter/scene beat sheet supporting `short_story`, `novel`, `light_novel`, and `narration_script` templates (EN / JA / auto).
  - **Stage 3 — Behavior Predictor, Scene Writer & Continuity Tracker**: simulates each present character's emotional state, hidden tension, likely reactions, and voice cues before drafting prose, automatically tracks live continuity state (`state.json`) across scenes, and provides an automated **Critic** + scene **Reviser**.
  - **Stage 4 — Mid-Story DB Injection, Export & Sequel Publishing**: inject new DB Characters/Events/Locations mid-story, export compiled **Markdown (`.md`)** or **EPUB (`.epub`)**, and opt-in **Publish to FalkorDB** as an isolated `origin="generated"` World so sequels can build on your finished stories.
- **Autonomous Storyteller Agent (`comprehender agent ...` & Studio Tab 5)**:
  - Native Python, **local-first** multi-agent Showrunner coordinating phase-scoped specialists (`LoreResearcher`, `StoryPlanner`, `SceneCrafter` + `SceneLoreInvestigator`, `OutputPublisher`), each scoped to 3–6 focused tools for high reliability on Gemma 4 E4B/27B as well as Vertex AI Gemini Helium.
  - **Hybrid Tool-Calling Protocol**: uses native OpenAI `tools` when supported and automatically falls back to strict Pydantic JSON Action envelopes (`JsonAgentStep`) on local backends that don't support native tool calling.
  - **Supervised & Full-Auto Modes**: pauses at configurable approval gates (`bible`, `outline`, `inject`, `publish`) with **Approve / Steer / Abort**, runs an autonomous **Critic-threshold self-revision loop** (`≥ 4/5` or budget cap), and persists pause/resume state in SQLite (`data/agent_runs.db`) + per-run JSONL traces (`data/stories/<slug>/runs/<run_id>.jsonl`).
- **Local Web Studio (`comprehender studio`)**:
  - Lightweight FastAPI + zero-build 5-tab browser studio (`http://127.0.0.1:8765`) covering Library & Story Basket, Story Brief & Bible, Outline Architect, Writing Desk, and the live SSE **Agent Mission Console**.
- **Dual LLM Profiles + Automatic Vertex AI Auth**:
  - Run local **Gemma 4 E4B** (`COMPREHENDER_LLM_*`) via Ollama or Unsloth Studio for fast structured ingestion, and configure an independent **Storyteller LLM** (`COMPREHENDER_STORY_LLM_*`) pointing to a larger local model, **Google Cloud Vertex AI (Gemini Helium)** with automatic Application Default Credentials / `gcloud` OAuth2 token refresh (`COMPREHENDER_STORY_LLM_API_KEY=adc`), Google AI Studio, or any OpenAI-compatible API.
- **One-Command Storage & VM Bootstrap (`comprehender init`)**:
  - Idempotently initializes (or selectively resets) FalkorDB schema indexes, all 3 SQLite DBs (`checkpoints.db`, `embeddings.db`, `agent_runs.db`), and local buffers (`data/watch_cache`, `data/stories`), with optional `--reindex` and LLM health checks (`comprehender init` or `scripts/init_storage.py`).

---

## Prerequisites

- **Python** `3.12` or `3.13` and [`uv`](https://docs.astral.sh/uv/)
- **Docker** (for running local FalkorDB + FalkorDB Browser UI)
- **Ollama** (or Unsloth Studio / OpenAI-compatible local server) with **Gemma 4 E4B** (and optional local embedding model):
  ```bash
  ollama pull gemma4:e4b
  ollama pull nomic-embed-text   # optional, for semantic vector search
  ```
- **Optional — Google Cloud Vertex AI (Gemini Helium)** for Storyteller LLM:
  - Authenticate once via `gcloud auth application-default login` (or `gcloud auth login`) and set `COMPREHENDER_STORY_LLM_API_KEY=adc` in `.env`.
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

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` to customize your ingestion LLM, Storyteller LLM (local or Vertex AI Gemini Helium), embedding model, or FalkorDB host.

### 3. Start FalkorDB

```bash
docker compose up -d
```

- FalkorDB server: `localhost:6379`
- FalkorDB Browser UI: `http://localhost:3000`

### 4. Initialize storage & verify connectivity

```bash
# Initializes FalkorDB indexes, SQLite DBs (checkpoints, embeddings, agent_runs),
# local buffers (watch_cache, stories), and verifies LLM + FalkorDB health
uv run comprehender init

# Or when bootstrapping a new host/VM against an existing FalkorDB:
uv run comprehender init --reindex
# Standalone script equivalent:
uv run python scripts/init_storage.py --reindex

# Quick health & graph stats check anytime:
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
cp manifest.example.yaml manifest.yaml
uv run comprehender batch ./manifest.yaml
```

See [manifest.example.yaml](manifest.example.yaml) for a full commented batch manifest covering `book`, `document`, `url`, `youtube`, `youtube_playlist`, and `video` entries.

### 2. Browse, search & maintain your Stories Database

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

# Clear temporary video/frame buffer or reset storage cleanly
uv run comprehender init --clear-cache
uv run comprehender init --reset-all --yes   # resets FalkorDB + SQLite DBs + watch_cache (keeps data/stories)
```

### 3. Pick & choose and co-write in the Local Web Studio

```bash
uv run comprehender studio
# Opens http://127.0.0.1:8765
# Options: --host 127.0.0.1 --port 8765 --model google/gemini-helium --no-browser
```

The Studio walks through 5 tabs:
1. **Library & Story Basket** — search/filter Worlds, Characters, Events, Locations, and Organizations; inspect full dossiers; assemble your cast, events, and primary World.
2. **Story Brief & Story Bible** — write your storyline, pick format/remix mode/tone/language, and harmonize cross-world elements into an editable Story Bible.
3. **Outline Architect** — generate chapter/scene beats and iteratively revise them with natural-language feedback.
4. **Writing Desk** — preview Character Behavior Forecasts, stream drafted scenes live, view the live Continuity State sidebar, run Critic checks & scene revisions, inject new DB entities mid-story, export `.md` / `.epub`, or publish finished stories back to FalkorDB.
5. **Agent Mission Console** — launch the autonomous Showrunner in **Supervised** or **Full Auto** mode, pick tool protocol (`auto` / `json` / `native`), toggle approval gates, watch live specialist thoughts, tool calls, prose streams, and Critic scorecards over SSE, and click **Approve**, **Steer**, **Pause**, **Resume**, or **Abort**.

### 4. Drive the Storyteller & Autonomous Agent from CLI

```bash
# Create a Story Brief (saved to data/stories/<slug>/brief.yaml)
uv run comprehender story new "Ashes of Eldoria" \
  --world "Eldoria Chronicles" \
  -c "Elena:protagonist" -c "Vespera:mentor" \
  -e "The Red Toast:climax" \
  --format light_novel --remix harmonized_adaptation \
  --storyline "Elena uncovers a conspiracy before the coronation banquet."

# Option A: Manual stage-by-stage workflow
uv run comprehender story harmonize ashes-of-eldoria
uv run comprehender story outline ashes-of-eldoria
uv run comprehender story outline ashes-of-eldoria --feedback "Move the betrayal to Chapter 2"
uv run comprehender story draft ashes-of-eldoria --next --critic
uv run comprehender story revise ashes-of-eldoria ch01_sc01 --feedback "Sharpen dialogue tension"
uv run comprehender story inject ashes-of-eldoria Character "Inspector Kai" --note "Arrives hunting a cipher"
uv run comprehender story export ashes-of-eldoria --format epub
uv run comprehender story publish ashes-of-eldoria

# Option B: Autonomous Storyteller Agent missions
uv run comprehender agent run ashes-of-eldoria --mode supervised --critic-min 4 --max-revisions 2
uv run comprehender agent run ashes-of-eldoria --mode full_auto --export md --export epub
uv run comprehender agent status
uv run comprehender agent trace <run_id>
uv run comprehender agent resume <run_id> --action approve
uv run comprehender agent abort <run_id>
```

---

## Configuration

All settings can be set via environment variables or `.env` (see [.env.example](.env.example)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COMPREHENDER_LLM_BASE_URL` | `http://localhost:11434/v1` | Ingestion LLM endpoint (Ollama native `/api/chat` or OpenAI-compatible) |
| `COMPREHENDER_LLM_MODEL` | `gemma4:e4b` | Model used for structured extraction & vision |
| `COMPREHENDER_LLM_NUM_CTX` | `16384` | Context window size for extraction |
| `COMPREHENDER_STORY_LLM_BASE_URL` | *(inherits main)* | Optional separate endpoint for Storyteller (e.g. Vertex AI `.../endpoints/openapi`) |
| `COMPREHENDER_STORY_LLM_API_KEY` | *(inherits main / `adc` for Vertex AI)* | API key, or `adc` for auto-refreshing GCP Vertex AI OAuth2 tokens |
| `COMPREHENDER_STORY_LLM_MODEL` | *(inherits main)* | Optional larger local or cloud model (e.g. `google/gemini-helium`) |
| `COMPREHENDER_STORY_LLM_TEMPERATURE` | `0.75` | Creative prose temperature |
| `COMPREHENDER_STORY_LLM_MAX_TOKENS` | `8192` | Max tokens per drafted scene / Story Bible |
| `COMPREHENDER_STORY_LLM_THINK` | `false` | Enable reasoning/thinking (set `true` for Gemini Helium) |
| `COMPREHENDER_AGENT_TOOL_MODE` | `auto` | Autonomous tool protocol: `auto` (native → JSON fallback), `native`, or `json` |
| `COMPREHENDER_AGENT_CRITIC_MIN_SCORE` | `4` | Minimum Critic score (1–5) before auto-revision stops |
| `COMPREHENDER_AGENT_MAX_REVISIONS_PER_SCENE` | `2` | Maximum automatic Critic revision rounds per scene |
| `COMPREHENDER_AGENT_MAX_STEPS_PER_RUN` | `80` | Hard step budget per autonomous mission |
| `COMPREHENDER_AGENT_DB` | `data/agent_runs.db` | SQLite ledger for autonomous run state & pause/resume checkpoints |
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
uv run ruff check src tests scripts
```
