# Comprehender — Design Specification

## 1. Overview & Goals

**Comprehender** is a CLI-first document ingestion and world/character comprehension agent. It reads local documents, journals, books, and web articles, extracts rich character, organization, relationship, and world-building knowledge using a local **Gemma 4 E4B** model via **Ollama**, stores everything in a unified **FalkorDB** knowledge graph, and synthesizes structured **Character** and **World** summaries viewable in the terminal and exportable to Markdown.

It is designed to automate structured narrative knowledge acquisition while laying a clean graph foundation for future storytelling, character-vault, world-vault, and behavior-prediction agents.

---

## 2. Tech Stack & Runtime

- **Language & Packaging**: Python (`>=3.12,<3.14`), managed with `uv`.
- **LLM Runtime**: Local **Ollama** accessed through the OpenAI-compatible HTTP API (`openai` Python SDK), configurable via `.env` or CLI flags (`COMPREHENDER_LLM_BASE_URL`, `COMPREHENDER_LLM_MODEL`, `COMPREHENDER_LLM_API_KEY`).
- **Target Model**: **Gemma 4 E4B** (`gemma4:e4b` default, configurable).
  - Optimized for small/edge models: moderate overlapping chunks (~1,500–2,000 words), focused single-responsibility extraction passes, strict Pydantic JSON schema validation, and automatic retry/repair loops via `tenacity`.
- **Graph Database**: **FalkorDB** run locally via `docker-compose.yml` (persistent volume + FalkorDB Browser UI), accessed via the official `falkordb` Python client.
- **Document Parsing**:
  - Plain text & Markdown (`.txt`, `.md`)
  - PDF (`pymupdf` / `fitz`)
  - EPUB (`ebooklib` + `beautifulsoup4`)
  - Web URLs — news articles, blog posts, Project Gutenberg URLs (`httpx` + `trafilatura`, with plain-text URL passthrough for `.txt` URLs)
- **Entity Matching**: `rapidfuzz` for candidate lookup + Gemma 4 E4B disambiguation.
- **Checkpointing**: Local SQLite database (`data/checkpoints.db`) to resume interrupted long-running book ingestions.
- **CLI & Output**: `typer` + `rich` (no Web or Android UI in v1).

---

## 3. FalkorDB Graph Schema

All ingested sources live in a **single flat FalkorDB graph** (default graph name: `comprehender`). Entities merge globally across ingested documents while every extracted node and relationship tracks `Source` provenance.

### 3.1 Node Labels

| Label | Key Properties | Description |
| :--- | :--- | :--- |
| `Character` | `id`, `name`, `normalized_name`, `aliases`, `summary`, `traits`, `goals`, `behavioral_tendencies`, `status`, `created_at`, `updated_at` | People and fictional/real characters. |
| `Organization` | `id`, `name`, `normalized_name`, `aliases`, `org_type`, `summary`, `goals`, `structure`, `created_at`, `updated_at` | Factions, companies, governments, families, guilds, institutions. |
| `Location` | `id`, `name`, `normalized_name`, `aliases`, `location_type`, `summary`, `atmosphere`, `created_at`, `updated_at` | Places, cities, regions, buildings, realms. |
| `Event` | `id`, `name`, `normalized_name`, `summary`, `timeframe`, `significance`, `created_at`, `updated_at` | Plot beats, historical milestones, incidents. |
| `WorldElement` | `id`, `name`, `normalized_name`, `category`, `summary`, `created_at`, `updated_at` | Cultural norms, social rules, institutions, beliefs, technologies/magic, eras, recurring themes. |
| `SocietyType` | `name`, `normalized_name`, `description`, `created_at`, `updated_at` | **Fully emergent** prototypical human society role (e.g., `Monarch`, `Whistleblower`, `Merchant`, `Scholar`). |
| `Archetype` | `name`, `normalized_name`, `description`, `created_at`, `updated_at` | **Fully emergent** higher-level grouping of society types (e.g., `Ruler`, `Rebel`, `Mentor`, `Trickster`). |
| `Source` | `id`, `title`, `source_type`, `location`, `content_hash`, `world_summary`, `chunk_count`, `ingested_at` | Provenance node for each ingested file or URL. |

### 3.2 Relationship Types

- **Emergent Story-Making Edges** between `Character` and/or `Organization`:
  - Edge label is **fully emergent**, invented by Gemma 4 E4B (guided to pick prototypical narrative/social relationships and reuse existing edge labels from the graph when appropriate) and sanitized to valid `UPPER_SNAKE_CASE` Cypher identifiers (e.g., `MENTORS`, `RIVALS_WITH`, `ALLIES_WITH`, `BETRAYS`, `LEADS`, `MEMBER_OF`, `FAMILY_OF`, `LOVES`, `MANIPULATES`).
  - Edge properties: `description`, `strength` (1–5), `sentiment` (`positive` / `negative` / `ambivalent` / `neutral`), `status` (`active` / `past` / `shifting` / `secret`), `evidence_quote`, `source_id`, `updated_at`.
- **Structural Edges**:
  - `(:Character)-[:HAS_SOCIETY_TYPE {is_primary, rationale, source_id}]->(:SocietyType)`
  - `(:SocietyType)-[:GROUPED_AS]->(:Archetype)`
  - `(:Character|Organization|Location|Event|WorldElement)-[:MENTIONED_IN {mentions, first_chunk}]->(:Source)`
  - `(:Character|Organization)-[:PARTICIPATED_IN {role, source_id}]->(:Event)`
  - `(:Event)-[:OCCURRED_AT {source_id}]->(:Location)`
  - `(:Character|Organization)-[:LOCATED_IN {source_id}]->(:Location)`

---

## 4. Multi-Stage Extraction & Resolution Pipeline

To achieve high accuracy on **Gemma 4 E4B**, each document is processed in focused, small-schema stages rather than one giant prompt:

1. **Load & Normalize**: Detect input type (`.txt`, `.md`, `.pdf`, `.epub`, folder, or `http(s)://` URL), extract clean text + metadata, compute SHA-256 content hash.
2. **Chunking**: Split text along paragraph/chapter boundaries into ~1,600-word chunks with ~150-word overlap.
3. **Checkpoint Lookup**: Skip already-completed chunks when `--resume` is enabled (or default resume for interrupted runs on the same content hash).
4. **Per-Chunk Multi-Stage Extraction** (each step uses strict Pydantic validation + JSON repair/retry):
   - **Stage A — Cast & Organizations**: Extract `Character` and `Organization` mentions, aliases, traits, goals, behavioral tendencies, and short context notes, conditioned on a rolling document cast summary.
   - **Stage B — Emergent Story Relationships**: Given the characters/organizations in the chunk and the list of existing relationship types in FalkorDB, extract prototypical story relationships with strength, sentiment, status, and short evidence quotes.
   - **Stage C — World, Locations & Events**: Extract `Location`, `Event` (with participants & location), and `WorldElement` (norms, rules, beliefs, technology, era, themes).
   - **Stage D — Emergent Society Type & Archetype Classification**: For characters observed in the chunk, classify them into emergent `SocietyType -> Archetype` pairs, passing existing graph `SocietyType` and `Archetype` names into the prompt to encourage reuse and avoid duplicates.
5. **Entity Resolution & Graph Upsert**:
   - **Within-document resolution**: Rolling cast/entity registry maps aliases (`"Lizzy"` → `"Elizabeth Bennet"`) across chunks.
   - **Cross-document resolution (flat graph)**: Query existing nodes in FalkorDB using exact normalized name/alias match plus `rapidfuzz` top-K fuzzy candidates; when a non-exact or ambiguous candidate exists, ask Gemma 4 E4B a compact disambiguation prompt (`same_entity` vs. `distinct`) before merging.
   - Unless `--dry-run` is set, upsert resolved nodes/edges into FalkorDB chunk-by-chunk and record chunk completion in `data/checkpoints.db`.
6. **Post-Ingestion Synthesis**:
   - Refresh concise narrative summaries for touched `Character` nodes and synthesize/update the `Source` and global **World Summary** (skippable via `--no-summarize`).

---

## 5. CLI Interface

```text
comprehender status
comprehender ingest <path_or_url> [--dry-run] [--resume/--no-resume] [--no-summarize] [--model NAME] [--chunk-words N]
comprehender summarize character <name> [--refresh] [--export PATH]
comprehender summarize world [--source TITLE_OR_ID] [--refresh] [--export PATH]
comprehender list <characters|organizations|locations|events|world-elements|archetypes|society-types|sources> [--limit N]
comprehender consolidate [--dry-run]
comprehender merge <entity_label> <source_name> <target_name>
```

---

## 6. Project Layout

```text
comprehender/
├── design.md
├── docker-compose.yml
├── pyproject.toml
├── .env.example
├── .gitignore
├── src/
│   └── comprehender/
│       ├── __init__.py
│       ├── config.py          # Pydantic settings (.env + CLI overrides)
│       ├── models.py          # Pydantic schemas for extraction, graph entities & summaries
│       ├── llm.py             # OpenAI-compatible Ollama client with JSON repair & retries
│       ├── loaders.py         # TXT, MD, PDF, EPUB, folder & Web URL loaders
│       ├── chunker.py         # Paragraph-aware overlapping text chunker
│       ├── checkpoints.py     # SQLite checkpoint store for resumable ingestion
│       ├── graph.py           # FalkorDB client, Cypher upserts, queries & merges
│       ├── resolver.py        # Rolling cast memory + rapidfuzz + Gemma-4 disambiguation
│       ├── extractor.py       # 4-stage Gemma-4-E4B extraction pipeline
│       ├── summarizer.py      # Character & World dossier synthesis + Markdown export
│       ├── consolidator.py    # Emergent taxonomy & entity consolidation
│       └── cli.py             # Typer + Rich CLI entrypoints
└── tests/
    ├── test_chunker.py
    ├── test_loaders.py
    ├── test_models.py
    ├── test_checkpoints.py
    ├── test_resolver.py
    ├── test_pipeline.py
    └── test_cli.py
```
