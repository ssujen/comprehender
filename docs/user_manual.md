# Comprehender — User Instruction Manual

Welcome to **Comprehender**, a **Stories Database & Co-Writing Studio** powered by **FalkorDB**, local **Gemma 4** (for fast, private ingestion and video analysis), and a configurable **Storyteller LLM** (local or cloud, such as Google Cloud Vertex AI **Gemini Helium**) for creative writing.

This manual walks you through installation, configuration, collecting books and YouTube videos into your Stories Database, searching and maintaining your graph, and co-writing stories using both the **Local Web Studio** and the **CLI**.

---

## Table of Contents

1. [Core Concepts](#1-core-concepts)
2. [Prerequisites & Installation](#2-prerequisites--installation)
3. [Configuration (`.env`) & Dual LLM Setup](#3-configuration-env--dual-llm-setup)
4. [Collecting Knowledge: Books, URLs, Videos & Batch Manifests](#4-collecting-knowledge-books-urls-videos--batch-manifests)
5. [Browsing, Searching & Maintaining Your Stories Database](#5-browsing-searching--maintaining-your-stories-database)
6. [Co-Writing in the Local Web Studio (`comprehender studio`)](#6-co-writing-in-the-local-web-studio-comprehender-studio)
7. [Co-Writing from the CLI (`comprehender story`)](#7-co-writing-from-the-cli-comprehender-story)
8. [Exports, Workspaces & Publishing Sequels](#8-exports-workspaces--publishing-sequels)
9. [Troubleshooting & FAQ](#9-troubleshooting--faq)

---

## 1. Core Concepts

Before diving in, it helps to understand five key ideas in Comprehender:

- **Worlds (`World` nodes)**: Every book, article, or video you ingest belongs to a named **World** (set with `--world "World Name"`). Entities extracted from multiple volumes or episodes inside the *same* World automatically resolve and merge together, while entities in *different* Worlds stay isolated so unrelated characters with identical names never collide.
- **Global Emergent Taxonomy (`SocietyType → Archetype`)**: Unlike characters and locations, society roles (e.g., `Whistleblower`, `Monarch`, `Scholar`) and archetypes (e.g., `Rebel`, `Ruler`, `Mentor`) are shared globally across all Worlds so you can search for a character archetype across your entire library.
- **Dual LLM Profiles**:
  - **Ingestion LLM (`COMPREHENDER_LLM_*`)** runs structured extraction and video frame analysis—defaulting to local **Gemma 4 E4B** via Ollama for zero-cost, private batch processing.
  - **Storyteller LLM (`COMPREHENDER_STORY_LLM_*`)** powers the creative writing stages (harmonizing, outlining, behavior prediction, prose drafting, revision). Leave it blank to reuse your local model, or point it at a larger local model or an OpenAI-compatible cloud model (such as **Google Cloud Vertex AI Gemini Helium**).
- **Hybrid Search Index**: Combines FalkorDB graph filters (`world`, `archetype`, `society-type`, `kind`) with local SQLite vector embeddings (`data/embeddings.db`) and automatic `rapidfuzz` lexical fallback if embeddings are disabled.
- **Story Projects (`data/stories/<slug>/`)**: Every story you co-write lives as human-readable YAML/JSON/Markdown files on disk so you can edit your Brief, Story Bible, Outline, and scenes at any stage, export `.md` or `.epub`, and optionally publish finished stories back into FalkorDB as isolated `origin="generated"` Worlds for sequels.

---

## 2. Prerequisites & Installation

### 2.1 System Requirements

| Component | Required For | Notes |
| :--- | :--- | :--- |
| **Python 3.12 or 3.13** + [`uv`](https://docs.astral.sh/uv/) | Core application | Managed automatically via `uv sync` |
| **Docker** (with Docker Compose) | FalkorDB graph database | Hosts FalkorDB (`:6379`) + Browser UI (`:3000`) |
| **Ollama** | Default local LLM & embeddings | Pull `gemma4:e4b` (and optionally `nomic-embed-text`) |
| **`ffmpeg` & `ffprobe`** on `PATH` | `comprehender watch --visual` | Keyframe extraction for video vision analysis |
| **Node.js**, **Deno**, or **Bun** on `PATH` | `comprehender watch` (YouTube) | Auto-detected by `yt-dlp` for YouTube extraction |
| **`faster-whisper`** *(optional)* | Videos without subtitles | Install via `uv sync --extra whisper` |

### 2.2 Step-by-Step Setup

1. **Install Python dependencies:**
   ```bash
   uv sync --extra dev
   # Optional: add local CPU transcription fallback for captionless videos
   uv sync --extra dev --extra whisper
   ```

2. **Create your `.env` configuration file:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` if you want to customize models, Storyteller LLM endpoints, or FalkorDB ports (see [Section 3](#3-configuration-env--dual-llm-setup)).

3. **Pull local Ollama models:**
   ```bash
   ollama pull gemma4:e4b
   ollama pull nomic-embed-text   # optional, enables semantic vector search
   ```

4. **Start FalkorDB:**
   ```bash
   docker compose up -d
   ```
   - FalkorDB database: `localhost:6379`
   - FalkorDB Browser UI: `http://localhost:3000` (inspect your graph visually anytime)

5. **Verify everything is healthy:**
   ```bash
   uv run comprehender status
   ```
   You should see green connectivity checks for both Ollama/LLM and FalkorDB, along with current graph node counts and checkpoint progress.

---

## 3. Configuration (`.env`) & Dual LLM Setup

All settings live in `.env` (see [.env.example](../.env.example)) and can also be overridden per command via CLI flags.

### 3.1 Ingestion LLM (Default: Local Ollama Gemma 4 E4B)

```dotenv
COMPREHENDER_LLM_BASE_URL=http://localhost:11434/v1
COMPREHENDER_LLM_API_KEY=ollama
COMPREHENDER_LLM_MODEL=gemma4:e4b
COMPREHENDER_LLM_TEMPERATURE=0.2
COMPREHENDER_LLM_TIMEOUT=180
COMPREHENDER_LLM_NUM_CTX=16384
COMPREHENDER_LLM_MAX_TOKENS=4096
COMPREHENDER_LLM_THINK=false
```

### 3.2 Storyteller Agent LLM Options

Leave `COMPREHENDER_STORY_LLM_BASE_URL`, `API_KEY`, and `MODEL` blank to reuse your local ingestion model. To use a dedicated creative writing model, uncomment/set one of the options below in `.env`:

#### Option A — Larger Local Model (Ollama / vLLM / Unsloth)
```dotenv
COMPREHENDER_STORY_LLM_BASE_URL=http://localhost:11434/v1
COMPREHENDER_STORY_LLM_API_KEY=ollama
COMPREHENDER_STORY_LLM_MODEL=gemma4:27b
COMPREHENDER_STORY_LLM_TEMPERATURE=0.75
COMPREHENDER_STORY_LLM_MAX_TOKENS=8192
COMPREHENDER_STORY_LLM_NUM_CTX=32768
COMPREHENDER_STORY_LLM_THINK=false
```

#### Option B — Google Cloud Vertex AI (Gemini Helium)
Vertex AI exposes an OpenAI-compatible endpoint authenticated via a Google Cloud OAuth2 access token:

1. Generate a fresh access token:
   ```bash
   gcloud auth print-access-token
   ```
2. Set in `.env`:
   ```dotenv
   COMPREHENDER_STORY_LLM_BASE_URL=https://aiplatform.googleapis.com/v1/projects/YOUR_GCP_PROJECT_ID/locations/global/endpoints/openapi
   COMPREHENDER_STORY_LLM_API_KEY=YOUR_GCP_ACCESS_TOKEN
   COMPREHENDER_STORY_LLM_MODEL=google/gemini-helium
   COMPREHENDER_STORY_LLM_TEMPERATURE=0.75
   COMPREHENDER_STORY_LLM_MAX_TOKENS=8192
   COMPREHENDER_STORY_LLM_THINK=true
   ```
   *(For a specific region instead of `global`, use `https://<REGION>-aiplatform.googleapis.com/v1/projects/YOUR_GCP_PROJECT_ID/locations/<REGION>/endpoints/openapi`.)*

> **Note:** Google Cloud OAuth2 access tokens expire after ~1 hour. Refresh `COMPREHENDER_STORY_LLM_API_KEY` when starting a new writing session, or use Google AI Studio below for a static API key.

#### Option C — Google AI Studio (Static Gemini API Key)
```dotenv
COMPREHENDER_STORY_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
COMPREHENDER_STORY_LLM_API_KEY=YOUR_GEMINI_API_KEY
COMPREHENDER_STORY_LLM_MODEL=gemini-helium
COMPREHENDER_STORY_LLM_TEMPERATURE=0.75
COMPREHENDER_STORY_LLM_MAX_TOKENS=8192
COMPREHENDER_STORY_LLM_THINK=true
```

### 3.3 Other Key Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `COMPREHENDER_FALKORDB_HOST` / `PORT` / `GRAPH` | `localhost` / `6379` / `comprehender` | FalkorDB target server and graph name |
| `COMPREHENDER_CHUNK_WORDS` / `OVERLAP_WORDS` | `1600` / `150` | Text chunking size & overlap for ingestion |
| `COMPREHENDER_OUTPUT_LANGUAGE` | `auto` | Default extraction/summary language (`auto`, `en`, `ja`) |
| `COMPREHENDER_WATCH_WINDOW_SECONDS` | `240` | Narrative window size (seconds) for video watching |
| `COMPREHENDER_WATCH_FRAMES_PER_WINDOW` | `2` | Keyframes sampled per window in `--visual` mode (1–8) |
| `COMPREHENDER_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model for hybrid search (leave blank for fuzzy-only) |
| `COMPREHENDER_EMBEDDING_DB` | `data/embeddings.db` | Local SQLite embedding vector cache |
| `COMPREHENDER_STORIES_DIR` | `data/stories` | Directory storing Story Project workspaces |
| `COMPREHENDER_STUDIO_HOST` / `PORT` | `127.0.0.1` / `8765` | Local Web Studio bind address and port |

---

## 4. Collecting Knowledge: Books, URLs, Videos & Batch Manifests

### 4.1 Ingesting Books, Folders & Web URLs (`comprehender ingest`)

Supported formats: `.txt`, `.md`/`.markdown`, `.pdf`, `.epub`, folders containing supported files, and `http(s)://` URLs (web articles, blogs, Project Gutenberg `.txt` URLs).

```bash
# Ingest a book into a named World
uv run comprehender ingest ./books/eldoria_vol1.epub --world "Eldoria Chronicles"

# Ingest a sequel into the SAME World (entities merge automatically!)
uv run comprehender ingest ./books/eldoria_vol2.pdf --world "Eldoria Chronicles"

# Ingest an entire folder of lore notes or journals
uv run comprehender ingest ./notes/eldoria_lore/ --world "Eldoria Chronicles"

# Ingest from a URL (e.g., Project Gutenberg)
uv run comprehender ingest https://www.gutenberg.org/files/1342/1342-0.txt --world "Regency England"

# Preview extraction without writing to FalkorDB, saving JSON output
uv run comprehender ingest ./article.md --dry-run --output-json preview.json
```

**Useful flags:**
- `--world NAME`: Assigns the source and extracted entities to a World (defaults to the document title if omitted).
- `--resume / --no-resume`: Enabled by default. Uses `data/checkpoints.db` so interrupted multi-hour book runs pick up right where they stopped.
- `--no-summarize`: Skips post-ingestion Character & World summary refreshes (useful when ingesting many chapters rapidly before a final summary pass).
- `--lang CODE`: Override output language (`auto`, `en`, `ja`).
- `--model NAME`: Temporarily override the ingestion model.
- `--chunk-words N`: Override chunk length.

### 4.2 Watching YouTube Videos, Playlists & Local Videos (`comprehender watch`)

Comprehender extracts timestamped transcripts (via `yt-dlp` subtitles or `faster-whisper` fallback), divides the video into narrative time windows, samples keyframes with `ffmpeg`, and runs **Gemma 4 vision** analysis to capture character appearances, visual storytelling, and on-screen text (including Japanese/CJK light-novel & manga videos).

```bash
# Watch a single YouTube video with visual keyframe analysis
uv run comprehender watch "https://www.youtube.com/watch?v=VIDEO_ID" \
  --world "Isekai Saga" --lang ja

# Watch a YouTube playlist or channel (cap to first 5 videos)
uv run comprehender watch "https://www.youtube.com/playlist?list=PLAYLIST_ID" \
  --world "Isekai Saga" --max-videos 5

# Watch a local folder of video episodes in fast transcript-only mode (--no-visual)
uv run comprehender watch ./episodes/isekai_saga/ \
  --world "Isekai Saga" --no-visual --lang ja

# Analyze only a specific time range of a long video (in seconds)
uv run comprehender watch "https://www.youtube.com/watch?v=VIDEO_ID" \
  --world "Isekai Saga" --start-sec 60 --end-sec 1200
```

**Useful flags:**
- `--visual / --no-visual`: Toggle `ffmpeg` keyframe extraction + Gemma 4 vision (default: `--visual`).
- `--frames-per-window N`: Keyframes analyzed per window (`1`–`8`, default `2`).
- `--window-seconds N`: Window size in seconds (`30`–`1800`, default `240`).
- `--sub-lang CODE`: Preferred subtitle track language (e.g., `en`, `ja`).
- `--max-videos N`: Maximum videos to process when given a playlist, channel, or folder.

### 4.3 Batch Ingestion with YAML Manifests (`comprehender batch`)

To ingest dozens of books, folders, URLs, and YouTube playlists unattended:

1. Copy the included sample manifest:
   ```bash
   cp manifest.example.yaml manifest.yaml
   ```
2. Edit `manifest.yaml` (see [manifest.example.yaml](../manifest.example.yaml) for every supported option):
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
           url: https://www.youtube.com/playlist?list=PLxxxxxxxxxxxxxxxx
           visual: true
           frames_per_window: 2
           max_videos: 10
     - name: "Regency England"
       lang: en
       sources:
         - type: url
           url: https://www.gutenberg.org/files/1342/1342-0.txt
   ```
3. Run the batch job:
   ```bash
   # Preview first (optional)
   uv run comprehender batch ./manifest.yaml --dry-run

   # Full run with checkpoint resume, per-source fault isolation, summarization & search indexing
   uv run comprehender batch ./manifest.yaml
   ```
   If one source fails (e.g., a broken link or missing file), `BatchIngestor` logs the error and continues processing the rest of the manifest cleanly.

---

## 5. Browsing, Searching & Maintaining Your Stories Database

### 5.1 Hybrid Semantic + Graph Search (`comprehender search`)

Search across Worlds, Characters, Events, Locations, Organizations, and World Elements by concept, trait, conflict, or name:

```bash
# Semantic + lexical search for characters matching a vibe/trait
uv run comprehender search "cynical mentor with a secret past" --kind character

# Filter events inside a specific World
uv run comprehender search "palace coup" --kind event --world "Eldoria Chronicles"

# Browse all characters matching a global Archetype across all Worlds
uv run comprehender search "" --archetype Rebel

# Search multiple entity kinds at once
uv run comprehender search "forbidden magic" --kind character,event,world-element --limit 15
```

### 5.2 Reindexing & Legacy World Migration (`comprehender reindex`)

Run `reindex` anytime you change your embedding model, pull `nomic-embed-text` after earlier ingestions, or upgrade older graph nodes lacking a `World` link:

```bash
uv run comprehender reindex
```

### 5.3 Listing Entities & Exporting Dossiers

```bash
# List stored entities
uv run comprehender list worlds
uv run comprehender list characters --world "Eldoria Chronicles"
uv run comprehender list events --world "Eldoria Chronicles"
uv run comprehender list organizations
uv run comprehender list locations
uv run comprehender list world-elements
uv run comprehender list archetypes
uv run comprehender list society-types
uv run comprehender list sources

# Generate / refresh and export Markdown dossiers
uv run comprehender summarize character "Elizabeth Bennet" --refresh --export dossiers/elizabeth.md
uv run comprehender summarize world --world "Eldoria Chronicles" --refresh --export dossiers/eldoria.md
```

### 5.4 Cleaning Up Duplicates (`consolidate` & `merge`)

Over large libraries, emergent taxonomy labels or entity aliases can occasionally split. Clean them up anytime:

```bash
# Preview near-duplicate Archetypes & SocietyTypes to merge
uv run comprehender consolidate --dry-run
uv run comprehender consolidate

# Manually merge one entity into another (moves all relationships & aliases)
uv run comprehender merge Character "Lizzy" "Elizabeth Bennet"
```

### 5.5 Visual Graph Inspection

Open **FalkorDB Browser** at `http://localhost:3000`, select graph `comprehender`, and run Cypher queries directly—for example:

```cypher
MATCH (c:Character)-[:BELONGS_TO_WORLD]->(w:World)
RETURN c, w LIMIT 50
```

---

## 6. Co-Writing in the Local Web Studio (`comprehender studio`)

The **Local Web Studio** is the fastest way to visually browse your Stories Database, assemble a cross-world cast, and co-write scene by scene with live prose streaming.

### 6.1 Launching the Studio

```bash
uv run comprehender studio
```
Your browser opens automatically at `http://127.0.0.1:8765`.

**Optional flags:**
- `--host 127.0.0.1` / `--port 8765`: Change bind host or port.
- `--model NAME`: Override the Storyteller LLM model for this session.
- `--no-browser`: Start the server without auto-opening a browser tab.

Use the top bar to switch between existing Story Projects, click **New Story**, or click **Reindex DB** to refresh search embeddings.

---

### 6.2 Tab 1 — `1. Library & Story Basket`

1. Use the search bar and dropdown filters (**All Kinds**, **All Worlds**, **All Archetypes**) to explore your Stories Database.
2. Click any card to open the **Entity Detail** modal showing full traits, flaws, voice style, goals, relationships, and events.
3. Assemble your **Story Basket** on the right:
   - Click **+ Primary World** on a World card to choose your story's primary setting.
   - Add **Picked Characters** from one or *multiple* Worlds (or click **+ Original** to add a brand-new original character).
   - Add **Picked Events** (plot beats or historical catalysts to weave into your story).
   - Optionally add extra **Locations & Organizations**.
4. Click **Configure Storyline & Brief →** to move to Tab 2.

---

### 6.3 Tab 2 — `2. Story Brief & Bible`

1. Fill out your **Story Brief**:
   - **Title**, **Format Template** (`Short Story`, `Multi-Chapter Novel`, `Light Novel`, `Episodic Narration Script`), **Language** (`Auto`, `English`, `Japanese`), **Tone**, and **POV** (`Third Person Limited`, `First Person`, `Third Person Omniscient`).
   - **Remix Mode** (controls how cross-world elements blend):
     - *Harmonized Adaptation*: Seamlessly adapts imported characters/events from other books/videos into the primary World's setting and rules while preserving their personality, flaws, behavioral tendencies, and voice.
     - *Portal Crossover*: Preserves characters' original-world backgrounds as an explicit crossover/isekai collision.
     - *Faithful to Primary World Canon*: Sticks strictly to the primary World's canon rules and relationships.
   - **Chapters**, **Scenes / Chapter**, and **Target Words / Scene**.
   - **Your Storyline**: Describe your plot, key twists, character arcs, and desired ending.
   - **Constraints** *(optional)*: One rule per line (e.g., `"Keep the mentor alive until Chapter 3"`).
2. Click **Save Brief**, then click **Stage 1: Harmonize Story Bible**.
3. Review the generated **Story Bible** on the right. To tweak character backgrounds, starting locations, or world rules, expand **Edit Raw Story Bible JSON**, edit directly, and click **Save Bible Edits**.
4. Click **Outline →** to proceed to Tab 3.

---

### 6.4 Tab 3 — `3. Outline Architect`

1. Click **Generate Outline** to produce a chapter-by-chapter, scene-by-scene beat sheet incorporating your storyline and picked events.
2. To adjust pacing, scene order, or plot turns, type natural-language instructions in the feedback bar (e.g., *"Move the betrayal to Chapter 2 and add a quiet tense dialogue between Elena and Vespera"*) and click **Revise Outline**.
3. You can also hand-edit beats via **Edit Raw StoryOutline JSON** → **Save JSON Edits**.
4. Click **Open Writing Desk →** when you're happy with the outline.

---

### 6.5 Tab 4 — `4. Writing Desk`

Work through your scenes from the left-hand **Scenes** list:

1. **Select a Scene** (e.g., `ch01_sc01`).
2. Click **1. Behavior Forecast** *(optional but recommended)*: Previews each present character's emotional state, immediate objective, hidden tension, likely actions/reactions, and voice cues grounded in their Story Bible + current continuity state.
3. Click **2. Draft Scene (Stream)**: Streams prose live into the editor and automatically updates the **Live Continuity State** sidebar on the right (tracking character locations, physical/emotional status, knowledge gained, relationship shifts, and open/resolved plot threads).
4. Click **3. Critique**: Runs an automated consistency check scoring **In-Character**, **World Consistency**, and **Pacing** (1–5) with specific issues and suggested fixes. Click **Revise Using Critic Fixes** to apply them automatically.
5. **Manual Feedback Revisions**: Type any custom direction in the bottom feedback bar (e.g., *"Sharpen dialogue tension and add sensory detail about the rain"*) and click **Revise Scene**.
6. **Mid-Story DB Injection**: Need to bring in a surprise character, event, or location from FalkorDB halfway through your story? Click **+ Inject DB Entity Mid-Story**, pick `Character`, `Event`, or `Location`, enter its name or ID plus how it should enter, and click **Harmonize & Inject**. It updates your active Story Bible and Continuity State without breaking earlier scenes.
7. **Export or Publish**:
   - Click **Export .md** or **Export .epub** to download your compiled story.
   - Click **Publish Story to FalkorDB** when finished to save your story as an isolated `origin="generated"` World (see [Section 8](#8-exports-workspaces--publishing-sequels)).

---

## 7. Co-Writing from the CLI (`comprehender story`)

Everything available in the Web Studio can also be scripted or driven directly from the terminal.

### 7.1 End-to-End CLI Walkthrough

```bash
# 1. Create a Story Brief (saved to data/stories/ashes-of-eldoria/brief.yaml)
uv run comprehender story new "Ashes of Eldoria" \
  --world "Eldoria Chronicles" \
  -c "Elena:protagonist" \
  -c "Vespera:mentor" \
  -e "The Red Toast:climax" \
  --format light_novel \
  --remix harmonized_adaptation \
  --pov third_limited \
  --tone "tense political intrigue" \
  --chapters 3 --scenes-per-chapter 2 --words-per-scene 900 \
  --storyline "Elena uncovers a conspiracy among the guild elders before the coronation banquet."

# 2. Stage 1 — Harmonize picked DB entities into bible.json
uv run comprehender story harmonize ashes-of-eldoria

# 3. Stage 2 — Generate & refine outline.json
uv run comprehender story outline ashes-of-eldoria
uv run comprehender story outline ashes-of-eldoria \
  --feedback "Move the mentor's betrayal to Chapter 2 and raise the stakes in the finale"

# 4. Stage 3 — Draft scenes (behavior forecast -> prose -> continuity state update)
uv run comprehender story draft ashes-of-eldoria --next --critic
# Or draft a specific scene or all remaining scenes:
uv run comprehender story draft ashes-of-eldoria --scene ch01_sc02
uv run comprehender story draft ashes-of-eldoria --all

# 5. Revise a scene with targeted feedback
uv run comprehender story revise ashes-of-eldoria ch01_sc01 \
  --feedback "Make Vespera's dialogue colder and hint at her hidden ledger"

# 6. Inject a new Character, Event, or Location from FalkorDB mid-story
uv run comprehender story inject ashes-of-eldoria Character "Inspector Kai" \
  --note "Arrives unexpectedly at the banquet investigating forged guild seals"

# 7. Export to Markdown or EPUB
uv run comprehender story export ashes-of-eldoria --format md
uv run comprehender story export ashes-of-eldoria --format epub

# 8. Opt-in: Publish finished story to FalkorDB as an isolated generated World
uv run comprehender story publish ashes-of-eldoria
```

### 7.2 Quick CLI Command Summary

| Command | Purpose |
| :--- | :--- |
| `comprehender story list` | List all local Story Projects under `data/stories/` |
| `comprehender story new <title>` | Create a new Story Brief (`brief.yaml`) |
| `comprehender story harmonize <slug>` | Run Stage 1 Cast & World Harmonizer (`bible.json`) |
| `comprehender story outline <slug> [--feedback ...]` | Generate or revise Stage 2 Outline (`outline.json`) |
| `comprehender story draft <slug> [--scene ID \| --next \| --all] [--critic]` | Run Stage 3 Behavior Predictor + Scene Writer + Continuity Tracker |
| `comprehender story revise <slug> <scene_id> --feedback "..."` | Revise a drafted scene and update `state.json` |
| `comprehender story inject <slug> <Character\|Event\|Location> <ref> --note "..."` | Harmonize a DB entity into an active story mid-way |
| `comprehender story export <slug> [--format md\|epub] [--output PATH]` | Export compiled story to Markdown or EPUB |
| `comprehender story publish <slug> [--world-name "..."]` | Publish finished story into FalkorDB as `origin="generated"` World |

*(Add `--model NAME` to `harmonize`, `outline`, `draft`, `revise`, or `inject` to override the Storyteller LLM for a single step.)*

---

## 8. Exports, Workspaces & Publishing Sequels

### 8.1 Story Project Workspace Layout

Every project is stored cleanly on disk under `data/stories/<slug>/`:

```text
data/stories/<slug>/
├── brief.yaml          # Human-editable StoryBrief
├── bible.json          # Stage 1 StoryBible
├── outline.json        # Stage 2 StoryOutline
├── state.json          # Live StoryState continuity ledger
├── behavior/           # Saved per-scene Character Behavior Forecasts (JSON)
├── scenes/             # Drafted scene prose (ch01_sc01.md) + revision backups
└── exports/            # Compiled full story (.md and .epub)
```

Because every artifact is plain text (YAML/JSON/Markdown), you can hand-edit `brief.yaml`, `bible.json`, `outline.json`, or any scene file in your editor at any time and continue using the Studio or CLI seamlessly.

### 8.2 Publishing Stories for Sequels (`origin="generated"`)

When you publish a completed story (`comprehender story publish <slug>` or **Publish Story to FalkorDB** in the Studio):

- Comprehender creates a brand-new `World` node marked `origin="generated"` (default name: `<Story Title> (Story)`, customizable via `--world-name`).
- Your original ingested canon Worlds are **never mutated**.
- The story's harmonized cast, locations, organizations, drafted events, and final relationships are written into that generated World and indexed for search—so you can immediately pick those characters and events into a **Book 2 / Sequel** Story Basket!

---

## 9. Troubleshooting & FAQ

### `Cannot reach Ollama` or `model 'gemma4:e4b' not found`
- Make sure Ollama is running (`ollama serve`) and pull the configured model:
  ```bash
  ollama pull gemma4:e4b
  ```
- Verify with `uv run comprehender status`.

### `Cannot connect to FalkorDB`
- Start the Docker container and confirm it is healthy:
  ```bash
  docker compose up -d
  docker compose ps
  ```
- Check `COMPREHENDER_FALKORDB_HOST` and `COMPREHENDER_FALKORDB_PORT` in `.env`.

### Google Cloud Vertex AI (Gemini Helium) returns `401 Unauthorized`
- Vertex AI's OpenAI-compatible endpoint requires a short-lived GCP OAuth2 access token (~1 hour lifetime). Regenerate it with:
  ```bash
  gcloud auth print-access-token
  ```
  and update `COMPREHENDER_STORY_LLM_API_KEY` in `.env` (or switch to Google AI Studio's static API key endpoint if you prefer a non-expiring key).
- Also ensure the Vertex AI API (`aiplatform.googleapis.com`) is enabled in your GCP project and `COMPREHENDER_STORY_LLM_THINK=true` is set in `.env`.

### `comprehender watch` fails on keyframes or YouTube downloads
- Confirm `ffmpeg` and `ffprobe` are installed and on `PATH` (`ffmpeg -version`), or pass `--no-visual` to run transcript-only mode.
- For YouTube videos, ensure **Node.js**, **Deno**, or **Bun** is available on `PATH` for `yt-dlp`.
- For videos without subtitles, install the optional Whisper extra: `uv sync --extra whisper`.

### Hybrid Search isn't using vector embeddings
- Pull the embedding model in Ollama (`ollama pull nomic-embed-text`) and run `uv run comprehender reindex`.
- If you prefer not to run an embedding model, set `COMPREHENDER_EMBEDDING_MODEL=` (blank) in `.env`—Comprehender automatically uses `rapidfuzz` lexical + graph search with no errors.

### Ingestion stopped halfway through a large book
- Simply re-run the exact same `comprehender ingest` (or `batch`) command. By default (`--resume`), completed chunks recorded in `data/checkpoints.db` are skipped automatically. Pass `--no-resume` only if you want to re-extract a file from scratch.

### Previously ingested data doesn't show up under a World
- Run `uv run comprehender reindex` (or click **Reindex DB** in the Studio). Legacy untagged nodes are automatically attached to `"Default World"` and indexed for search.
