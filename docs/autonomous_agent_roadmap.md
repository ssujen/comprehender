# Comprehender — Autonomous Agent Roadmap & Implementation Plan

## 1. Executive Summary

Comprehender currently operates as a **multi-stage agentic workflow**: Python orchestrates a fixed sequence of specialized LLM prompts (`Retriever → Harmonizer → Architect → Behavior → Writer → Continuity → Critic`) over FalkorDB and local workspace files.

This document specifies the **multi-phase roadmap and engineering implementation plan** to evolve Comprehender into a **true autonomous, tool-using multi-agent system** while preserving two core strengths of the current app:

1. **Local-First Reliability**: Autonomous tool-calling loops must run reliably on small local models (**Gemma 4 E4B / 27B** via Ollama or Unsloth Studio) as well as cloud frontier models (**Google Cloud Vertex AI Gemini Helium**).
2. **Author Control**: Full backward compatibility with manual Web Studio Tabs 1–4 and deterministic ingestion, paired with configurable **Supervised Autonomy** (human approval & steering gates) and **Unattended Full-Auto** execution bounded by strict budgets.

```mermaid
flowchart TB
    User["Author Goal / StoryBrief<br/>(Web Studio Tab 5 or CLI `comprehender agent`)"]
    Show["Showrunner Orchestrator<br/>(State Machine · Budgets · Approval Gates · Event Bus)"]
    Ledger[("SQLite Run Ledger<br/>data/agent_runs.db<br/>+ JSONL Trace")]

    subgraph Specialists["Phase-Scoped Specialist Sub-Agents (3–6 tools each)"]
        R["Lore Researcher<br/>(FalkorDB Search, Dossiers,<br/>Relationships, Causal Chains)"]
        H["Harmonizer & Planner<br/>(StoryBible, Outline,<br/>Mid-Story Injection)"]
        W["Scene Crafter & Critic<br/>(Behavior, Draft, Continuity,<br/>Critique → Research → Revise Loop)"]
        O["Publisher & Exporter<br/>(MD/EPUB Export,<br/>Gated Graph Publish)"]
    end

    subgraph Protocol["Hybrid Tool-Calling Layer (llm.py + agent/protocol.py)"]
        Native["Native OpenAI `tools`<br/>(Vertex AI / Tool-Capable Local)"]
        Fallback["Pydantic JSON Action Envelope<br/>(Automatic Fallback for Local GGUF/Ollama)"]
    end

    subgraph Future["Phase 2 & 3 Autonomous Expansion"]
        Mem["Phase 2: Cross-Story Author Memory<br/>(data/author_memory.yaml)"]
        Cur["Phase 3: Graph Curator & Lore Harvester<br/>(Duplicate Hygiene · Thin-Dossier Refresh · Self-Healing Batch)"]
    end

    User --> Show
    Show <--> Ledger
    Show --> R & H & W & O
    R & H & W & O --> Protocol
    Protocol --> DB[("FalkorDB + Embeddings + Story Workspace")]
    Mem -.-> Show
    Cur -.-> DB
```

---

## 2. Settled Design Principles

| Dimension | Settled Choice | Rationale |
| :--- | :--- | :--- |
| **Phased Scope** | **Phase 1**: Autonomous Storyteller → **Phase 2**: Cross-Story Author Memory → **Phase 3**: Autonomous Collector & Graph Curator | Delivers immediate creative value without destabilizing deterministic book/video ingestion. |
| **Autonomy Model** | **Configurable Modes**: Supervised (pauses at configurable gates: `bible`, `outline`, `inject`, `publish`) + Unattended Full-Auto | Keeps the author in the director's chair while enabling hands-off multi-chapter runs. |
| **Runtime Architecture** | **Native Python Agent Runtime** on existing `openai` SDK + Pydantic + SQLite | Zero framework lock-in (no LangGraph/ADK bloat), clean SSE streaming, deterministic mocking in `pytest`. |
| **Local-First Strategy** | **Phase-Scoped Specialist Sub-Agents** (3–6 tools per specialist) + **Hybrid Tool Protocol** (Native `tools` with automatic Pydantic JSON Action fallback) | Small local models (`gemma4:e4b`/`27b`) fail when given 15+ tools or strict native tool grammars; scoping + JSON fallback guarantees high reliability locally and fast native tool use on Vertex AI Gemini Helium. |
| **Quality & Safety** | **Critic-Threshold Self-Revision** (scores ≥ `4/5`) + hard caps (`max_revisions_per_scene`, `max_steps`, `max_wall_seconds`) | Prevents infinite loops, runaway API spend, and degraded prose. |
| **Persistence & UX** | **SQLite Run Ledger** (`data/agent_runs.db`) + per-run JSONL trace (`data/stories/<slug>/runs/<run_id>.jsonl`) + **Web Studio Tab 5 (`Agent Mission Console`)** + `comprehender agent` CLI | Enables pause/resume across server restarts, full observability, and post-mortem replay. |

---

## 3. Multi-Phase Roadmap Overview

| Phase | Milestone | Key Deliverables | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 1A** | **Agent Core Runtime & Hybrid Tool Protocol** | `agent/protocol.py`, `agent/store.py`, `llm.py` tool-calling method with native + JSON fallback, SQLite run ledger + JSONL trace | Unit tests pass for both native `tool_calls` and JSON envelope fallback, pause/resume persistence, and budget enforcement. |
| **Phase 1B** | **Storyteller Tool Registry, Showrunner & Specialists** | `agent/tools.py`, `agent/specialists.py`, `agent/showrunner.py` (Lore Researcher, Harmonizer, Architect, Writer/Critic with Critic-threshold revision loop & approval gates) | End-to-end autonomous story run completes in tests and on live `gemma4:e4b` + Vertex AI Gemini Helium, hitting Critic ≥ 4/5 or budget stop cleanly. |
| **Phase 1C** | **Web Studio Tab 5 & CLI Integration** | `5. Agent Mission Console` in `studio/static/`, SSE mission endpoints in `studio/server.py`, `comprehender agent run\|resume\|status\|trace\|approve\|abort` in `cli.py` | Author can launch a mission from Studio or CLI, watch live specialist tool calls, pause/approve/steer at gates, and resume after restart. |
| **Phase 2** | **Cross-Story Author Memory** | `data/author_memory.yaml`, automatic distillation of recurring author revision feedback & Critic patterns, Studio Memory editor | Style rules and recurring preferences automatically shape Harmonizer, Writer, and Critic across new story projects. |
| **Phase 3** | **Autonomous Collector & Graph Curator** | Graph Curator Agent (duplicates, split taxonomies, causal gaps, thin dossiers with dry-run approval), Gap-Driven Lore Harvester, Self-Healing Batch Collector | Curator flags & safely merges graph issues behind an approval gate; Storyteller can trigger targeted re-summarization on sparse lore; Batch Collector auto-recovers failed video sources. |

---

## 4. Phase 1 Detailed Implementation Plan

### 4.1 Proposed Module Layout

```text
src/comprehender/
├── config.py                  # [MODIFY] Add COMPREHENDER_AGENT_* settings
├── llm.py                     # [MODIFY] Add `complete_with_tools(...)` (native tools + JSON action fallback)
├── cli.py                     # [MODIFY] Add `comprehender agent` subcommand group
├── studio/
│   ├── server.py              # [MODIFY] Add `/api/agent/runs*` REST + SSE endpoints
│   └── static/
│       ├── index.html         # [MODIFY] Add Tab 5: Agent Mission Console
│       ├── styles.css         # [MODIFY] Timeline, tool-card, and gate banner styles
│       └── app.js             # [MODIFY] Mission launcher, SSE trace renderer, Approve/Steer controls
└── agent/                     # [NEW] Native autonomous agent runtime
    ├── __init__.py
    ├── models.py              # ToolSpec, ToolCall, ToolResult, RunConfig, RunBudget, RunState, TraceEvent
    ├── protocol.py            # Hybrid Tool-Calling executor (Native OpenAI tools -> Pydantic JSON fallback)
    ├── store.py               # SQLite RunLedger (`data/agent_runs.db`) + JSONL trace writer/reader
    ├── tools.py               # Phase-scoped Storyteller tool registry wrapping Graph, Search & Orchestrator
    ├── specialists.py         # LoreResearcher, StoryPlanner, SceneCrafter, OutputPublisher sub-agents
    └── showrunner.py          # Top-level Showrunner state machine, approval gates, event streaming, pause/resume

tests/
├── test_agent_runtime.py      # [NEW] Hybrid protocol, fallback, budgets, SQLite ledger & pause/resume tests
├── test_agent_storyteller.py  # [NEW] Showrunner + specialists + Critic loop + mid-story research tests
└── test_agent_studio_api.py   # [NEW] FastAPI SSE stream, approval gate, steer & abort endpoint tests
```

---

### 4.2 Component 1: Hybrid Tool-Calling Protocol (`llm.py` + `agent/protocol.py`)

Small local models (`gemma4:e4b` / `gemma4:27b` via Ollama or Unsloth Studio) vary widely in how reliably they emit OpenAI `tool_calls`. Meanwhile, **Vertex AI Gemini Helium** handles native `tools` cleanly.

#### Strategy
Add `complete_with_tools(...)` to `OllamaOpenAIClient` in `src/comprehender/llm.py` backed by a lightweight adapter in `src/comprehender/agent/protocol.py`:

1. **Tool Definition (`ToolSpec`)**:
   - Each tool is declared with `name: str`, `description: str`, `args_model: type[BaseModel]`, `handler: Callable[[BaseModel], dict[str, Any]]`, `requires_approval: bool = False`, and `category: Literal["research", "planning", "craft", "output"]`.
   - Tool parameter schemas are kept **flat and compact** (≤ 5 primitive/list fields per tool, no deeply nested `$defs`) so small local models generate valid arguments on the first attempt.
2. **Execution Modes (`COMPREHENDER_AGENT_TOOL_MODE = "auto" | "native" | "json"`)**:
   - **Native path** (tried first in `"auto"` mode): Sends standard OpenAI `tools=[...]` and `tool_choice="auto"` to `client.chat.completions.create(...)`.
   - **Automatic Fallback Trigger**: If the backend raises `BadRequestError` / `NotImplementedError` mentioning tools/functions, returns malformed JSON arguments twice consecutively, OR if Ollama native mode is active without tool support, set `self._supports_native_tools = False` on the client instance and seamlessly switch to the **JSON Action Envelope**.
   - **JSON Action Envelope Fallback**: Uses `complete_structured(...)` with a compact union Pydantic schema:
     ```python
     class JsonAgentStep(BaseModel):
         thought: str
         action: str  # tool name, or "finish"
         arguments: dict[str, Any] = Field(default_factory=dict)
         final_summary: str = ""
     ```
     The system prompt lists only the active specialist's 3–6 tools with 1-line signatures and compact example payloads.
3. **Argument Validation & Repair**:
   - Every tool invocation (native or JSON) validates `arguments` against `tool.args_model.model_validate(...)`.
   - On `ValidationError`, the error is returned to the model as a `ToolResult(ok=False, error=...)` so the model self-corrects on the next step instead of crashing the run.
4. **Loop Guardrails (Local-First Hardening)**:
   - **Duplicate-call detector**: If a specialist invokes the exact same `(tool_name, canonical_args)` twice in a row, inject a nudge in the tool result (`"Already queried with identical arguments; synthesize or call a different tool"`).
   - **Result truncation**: Cap every serialized tool result to a configurable character budget (default `3,500` chars on local models, `8,000` on cloud) so a single dossier never overflows a 16K context window.

---

### 4.3 Component 2: Run Ledger, Checkpoints & Trace Storage (`agent/store.py`)

To support pausing at human approval gates, resuming after restarting `comprehender studio`, and inspecting every autonomous decision:

#### SQLite Run Ledger (`data/agent_runs.db`)
- **`agent_runs` table**:
  - `run_id` (PK, e.g. `run_20261222_113000_a1b2`), `slug`, `goal`, `mode` (`supervised` | `full_auto`), `status` (`running` | `waiting_approval` | `paused` | `completed` | `failed` | `aborted`)
  - `current_phase` (`research` | `harmonize` | `outline` | `drafting` | `export` | `publish`)
  - `current_scene_id`, `pending_gate_json` (gate kind, artifact summary, proposed action)
  - `config_json` (`RunConfig`: enabled approval gates, Critic threshold, budgets, model override)
  - `usage_json` (`steps_used`, `tool_calls_used`, `revisions_used`, `estimated_tokens`, `elapsed_seconds`)
  - `error_message`, `created_at`, `updated_at`
- **`agent_checkpoints` table**:
  - `(run_id, phase, checkpoint_json, created_at)` — stores the active specialist scratchpad (e.g., discovered lore notes from `LoreResearcher`, pending Critic feedback) so `resume()` picks up exact context without losing research findings.

#### Per-Run Human-Readable Trace (`data/stories/<slug>/runs/<run_id>.jsonl`)
Append-only newline-delimited JSON events matching the exact SSE event payloads streamed to the Studio UI:
- `run_started`, `phase_changed`, `specialist_started`, `thought`, `tool_call`, `tool_result`, `prose_token`, `critic_report`, `gate_waiting`, `gate_resolved`, `budget_warning`, `run_completed`, `run_failed`.

---

### 4.4 Component 3: Phase-Scoped Tool Registry (`agent/tools.py`)

Tools wrap existing verified methods on `FalkorGraphStore`, `HybridSearchIndex`, and `StoryOrchestrator`—avoiding duplicated business logic:

| Category | Tool Name | Underlying Implementation | Specialist Access |
| :--- | :--- | :--- | :--- |
| **Lore Research** | `search_stories_db(query, kind?, world?, archetype?, limit?)` | `HybridSearchIndex.search(...)` | Lore Researcher, Scene Crafter |
| **Lore Research** | `get_world_snapshot(world_name_or_id)` | `FalkorGraphStore.get_world_snapshot(...)` | Lore Researcher, Story Planner |
| **Lore Research** | `get_entity_dossier(label, name_or_id)` | `FalkorGraphStore.get_entity_detail(...)` / `get_character_dossier(...)` / `get_event_dossier(...)` | Lore Researcher, Scene Crafter |
| **Lore Research** | `get_selection_subgraph(world_ids, char_ids, event_ids)` | `FalkorGraphStore.get_subgraph_for_selection(...)` | Lore Researcher |
| **Lore Research** | `list_world_entities(kind, world_name_or_id, limit?)` | `FalkorGraphStore.list_nodes(...)` | Lore Researcher |
| **Planning** | `harmonize_story_bible(notes?)` | `StoryOrchestrator.harmonize(...)` | Story Planner |
| **Planning** | `update_bible_section(field, value)` | Edits targeted field on `bible.json` (e.g. `world_rules`, `style_guide`, character `voice_style`) | Story Planner |
| **Planning** | `generate_or_revise_outline(feedback?)` | `StoryOrchestrator.generate_outline(...)` / `revise_outline(...)` | Story Planner |
| **Planning** | `inject_db_entity(entity_label, entity_ref, integration_note)` | `StoryOrchestrator.inject_entity(...)` | Story Planner, Scene Crafter *(gateable)* |
| **Scene Craft** | `predict_scene_behavior(scene_id)` | `StoryOrchestrator.predict_behavior(...)` | Scene Crafter |
| **Scene Craft** | `draft_scene(scene_id)` | `StoryOrchestrator.stream_draft_scene(...)` | Scene Crafter |
| **Scene Craft** | `critique_scene(scene_id)` | `StoryOrchestrator.critique_scene(...)` | Scene Crafter |
| **Scene Craft** | `revise_scene(scene_id, feedback)` | `StoryOrchestrator.stream_revise_scene(...)` | Scene Crafter |
| **Scene Craft** | `inspect_continuity_state()` | Reads current `StoryState` (`character_states`, `open_plot_threads`, `relationship_updates`) | Scene Crafter, Story Planner |
| **Output** | `export_story(format)` | `StoryProjectStore.export_markdown` / `export_epub` | Output Publisher |
| **Output** | `publish_story_to_graph(world_name?)` | `StoryOrchestrator.publish_to_graph(...)` | Output Publisher *(always gated unless `full_auto` + `allow_publish=True`)* |

> **Local-First Benefit**: No specialist ever sees more than **5–6 tools** at once, keeping prompt overhead small and tool accuracy high even on `gemma4:e4b`.

---

### 4.5 Component 4: Showrunner & Specialist Sub-Agents (`agent/specialists.py`, `agent/showrunner.py`)

The **Showrunner** is a clean Python state machine coordinating four focused tool-using specialists:

1. **Specialist 1 — `LoreResearcher` (Phase: `research`)**:
   - **Goal**: Inspect the user's `StoryBrief` + high-level mission prompt, then autonomously explore FalkorDB to uncover missed lore—extra rivals connected to picked characters, causal `LEADS_TO` events upstream/downstream of picked events, faction rules, or fitting locations.
   - **Tools**: `search_stories_db`, `get_world_snapshot`, `get_entity_dossier`, `get_selection_subgraph`, `list_world_entities`.
   - **Output**: A concise `ResearchDossier` (recommended extra entities, key relationship tensions, lore warnings) persisted in the run checkpoint.
   - **Budget**: `max_steps=6` (prevents aimless graph wandering).

2. **Specialist 2 — `StoryPlanner` (Phases: `harmonize` → `outline`)**:
   - **Goal**: Combine `StoryBrief` + `ResearchDossier` to build `StoryBible`, verify every character has concrete `flaws` and `voice_style`, then build `StoryOutline` and verify every picked event and constraint is covered.
   - **Tools**: `harmonize_story_bible`, `update_bible_section`, `generate_or_revise_outline`, `inject_db_entity`, `get_entity_dossier`.
   - **Approval Gates (in `supervised` mode)**:
     - **Gate 1 (`bible`)**: Pauses with a Story Bible summary; author clicks **Approve**, **Steer with Feedback** (feeds note back into `StoryPlanner` to patch `bible.json`), or **Abort**.
     - **Gate 2 (`outline`)**: Pauses with chapter/scene beat overview; author clicks **Approve**, **Steer with Feedback** (invokes `revise_outline`), or **Abort**.

3. **Specialist 3 — `SceneCrafter` (Phase: `drafting`, per planned scene)**:
   - **Goal**: Produce high-quality, continuity-accurate prose for each scene in sequence using a **Critic-Threshold Self-Revision Loop**:
     1. Calls `predict_scene_behavior(scene_id)` (and optionally `get_entity_dossier` / `search_stories_db` if a character or location mentioned in the beat lacks detail).
     2. Calls `draft_scene(scene_id)` (streaming prose tokens live over SSE and automatically updating `state.json`).
     3. Calls `critique_scene(scene_id)`.
     4. **Autonomous Self-Correction Decision**:
        - If `min(in_character_score, world_consistency_score, pacing_score) >= budget.critic_min_score` (default `4`): mark scene complete and advance to next scene.
        - Else if `scene_revisions < budget.max_revisions_per_scene` (default `2`):
          - If the Critic flagged a **lore/continuity/character gap**, `SceneCrafter` may first call `get_entity_dossier` or `inspect_continuity_state` to verify canon facts.
          - Calls `revise_scene(scene_id, targeted_feedback)` synthesizing Critic `issues` + `suggested_fixes` + any newly retrieved canon facts.
          - Re-runs `critique_scene(scene_id)`.
        - Else: logs a `budget_warning` event with the final Critic scores and proceeds (or pauses for author input if `pause_on_low_score=True`).
     5. **Optional Mid-Story Injection**: If the storyline or Critic signals a missing character/location from FalkorDB, `SceneCrafter` can propose `inject_db_entity(...)` (paused behind the `inject` gate in supervised mode).

4. **Specialist 4 — `OutputPublisher` (Phases: `export` → `publish`)**:
   - Automatically runs `export_story("md")` and/or `export_story("epub")`.
   - If `publish_to_graph` is requested: pauses at **Gate 4 (`publish`)** in `supervised` mode so FalkorDB is never mutated without explicit approval (unless `full_auto` + `allow_publish=True`).

---

### 4.6 Component 5: Configuration, Studio Tab 5 & CLI

#### Configuration (`src/comprehender/config.py` + `.env.example`)
Add `COMPREHENDER_AGENT_*` settings:
- `agent_tool_mode: Literal["auto", "native", "json"] = "auto"`
- `agent_critic_min_score: int = 4` (1–5)
- `agent_max_revisions_per_scene: int = 2` (0–5)
- `agent_max_steps_per_run: int = 80`
- `agent_tool_result_max_chars: int = 4000`
- `agent_db: Path = Path("data/agent_runs.db")`

#### FastAPI Endpoints (`src/comprehender/studio/server.py`)
- `GET /api/agent/runs?slug=...` — list runs and current statuses from SQLite ledger.
- `POST /api/agent/runs` — create & start a new autonomous run (`slug`, `goal`, `mode`, `gates`, `budget`, `export_formats`, `allow_publish`).
- `GET /api/agent/runs/{run_id}` — full run status, budget meters, pending approval gate, and trace events.
- `GET /api/agent/runs/{run_id}/stream` — SSE stream of live `TraceEvent`s (specialist handoffs, thoughts, tool calls/results, live prose tokens, Critic scorecards, gate prompts).
- `POST /api/agent/runs/{run_id}/decision` — resolve a `waiting_approval` gate (`action: "approve" | "steer" | "abort"`, `feedback?: str`) and resume execution.
- `POST /api/agent/runs/{run_id}/pause` & `POST /api/agent/runs/{run_id}/resume` — clean pause/resume across sessions.

#### Local Web Studio — New `5. Agent Mission Console` Tab (`studio/static/`)
Keeps Tabs 1–4 completely unchanged for manual control, while adding Tab 5:
- **Mission Setup Panel**: Select active Story Project (from Basket/Brief), choose **Autonomy Mode** (`Supervised` vs. `Full Auto`), toggle Approval Gates (`Story Bible`, `Outline`, `Mid-Story Injection`, `Publish to FalkorDB`), set Critic threshold (`4/5`) & max revisions/scene (`2`), and click **Launch Mission**.
- **Live Activity Timeline (SSE)**: Collapsible cards for each specialist phase showing thoughts, tool calls (`search_stories_db("corrupt guild")`), compact tool result previews, live prose streaming preview, and Critic score badges (`IC: 5 · World: 4 · Pacing: 4`).
- **Inline Approval Gate Banner**: Appears when paused at a gate with artifact preview, **Approve & Continue**, a **Steer with Feedback** input, and **Abort**.
- **Budget & Progress Bar**: Displays `Phase`, `Scene X/Y`, `Steps Used / Max`, and `Revisions Used`.

#### CLI Commands (`src/comprehender/cli.py`)
```bash
# Start a supervised autonomous run (interactive terminal approval at gates)
uv run comprehender agent run ashes-of-eldoria --mode supervised --critic-min 4 --max-revisions 2

# Start an unattended full-auto run with strict step cap and EPUB export
uv run comprehender agent run ashes-of-eldoria --mode full-auto --max-steps 60 --export epub

# Inspect runs, replay a run's tool-call trace, or resume after pause/crash
uv run comprehender agent status [run_id]
uv run comprehender agent trace <run_id>
uv run comprehender agent resume <run_id> [--feedback "Make Chapter 2 darker"]
uv run comprehender agent abort <run_id>
```

---

## 5. Phase 2 Roadmap: Cross-Story Author Memory

Once the Phase 1 Storyteller Agent is stable, add persistent learning across story projects:

1. **Human-Readable Memory Store (`data/author_memory.yaml`)**:
   - `style_preferences`: prose voice preferences (e.g., *"Prefer crisp sensory action over exposition"*, *"Avoid melodramatic internal monologues"*).
   - `structural_preferences`: pacing habits, chapter cliffhanger norms, POV quirks.
   - `recurring_pitfalls`: patterns distilled from past author **Steer** feedback and repeated Critic issues (e.g., *"Keep secondary antagonists active in Chapter 2"*).
   - `favorite_tropes_and_motifs`: optional creative motifs per genre/language (`en`, `ja`).
2. **Post-Run Memory Distiller**:
   - At the end of a completed story run, an optional lightweight distiller reviews the run's author steering notes and revision deltas, proposing 1–3 candidate rules to add to `author_memory.yaml` (always opt-in / user-approved so bad one-off notes never pollute future books).
3. **Prompt & Studio Integration**:
   - `StoryPlanner` and `SceneCrafter` inject the top relevant rules from `author_memory.yaml` into `StoryBible.style_guide`, Writer prompts, and Critic rubrics.
   - Add a **Memory** drawer in Web Studio Tab 5 and `comprehender memory list|add|prune` in CLI.

---

## 6. Phase 3 Roadmap: Autonomous Collector & Graph Curator

Extend the same native `agent/` runtime (hybrid tool protocol + SQLite ledger + approval gates) to build and maintain the FalkorDB Stories Database autonomously.

### 6.1 Autonomous Graph Curator Agent (`comprehender agent curate`)
Periodically (or on demand) audits FalkorDB using read-only inspection tools and proposes a structured **Hygiene Plan** before mutating anything:
- **Tools**: `scan_duplicate_entities(world_id)`, `scan_taxonomy_duplicates()`, `find_orphan_events(world_id)`, `find_thin_dossiers(world_id)`, `propose_merge(...)`, `propose_causal_link(...)`, `refresh_dossier(...)`.
- **Capabilities**:
  - Detects subtle duplicate characters/locations across multi-volume ingestions that escaped single-chunk resolution.
  - Consolidates fragmented `SocietyType → Archetype` labels (building on `consolidator.py`).
  - Identifies disconnected events in the same World and proposes `LEADS_TO` causal edges backed by source evidence.
  - Flags thin Character/World nodes missing `flaws`, `voice_style`, `magic_or_tech_rules`, or `behavioral_profile`.
- **Safety**: Runs in **dry-run proposal mode by default**—every destructive graph merge requires explicit approval via Studio or CLI.

### 6.2 Gap-Driven Lore Harvester
Bridges the Storyteller Agent and the Collection Pipeline:
- During Stage 0 (`LoreResearcher`) or Stage 3 (`SceneCrafter`), if a picked Character has an empty `behavioral_profile`/`voice_style` or the Primary World has no `magic_or_tech_rules`, the agent calls `refresh_dossier(label, entity_id)` (running `Summarizer` on existing graph/source evidence) automatically.
- If a source hasn't been ingested yet (e.g., a referenced sequel file sitting in a watched folder), it queues a draft ingestion task for user approval rather than silently ingesting unvetted files.

### 6.3 Self-Healing Autonomous Batch Collector (`comprehender agent collect`)
Upgrades `BatchIngestor` (`batch.py`) into a fault-recovering collector agent:
- Given a folder, playlist URL, or manifest, plans optimal ingestion order (oldest volume/episode first for clean alias resolution).
- **Auto-Recovery Playbook**:
  - YouTube video lacks captions → automatically retries with `faster-whisper` transcription if installed.
  - Visual keyframe extraction times out or OOMs on local GPU → retries with `frames_per_window=1` or falls back to `--no-visual` and flags the item in the report.
  - Transient network/rate-limit failure → schedules exponential retry while advancing other sources.
- Automatically runs post-world synthesis, `consolidate --dry-run` report, and `HybridSearchIndex.index_graph`.

---

## 7. Verification, Evaluation & Risk Mitigation Plan

### 7.1 Automated Test Suite
All agent components will be tested deterministically using scripted fake LLMs (no live network/GPU required in CI):
- **`tests/test_agent_runtime.py`**:
  - Native OpenAI `tool_calls` execution + automatic downgrade to Pydantic JSON Action envelope on `BadRequestError` or malformed tool JSON.
  - Duplicate tool-call nudge, tool-result truncation, argument `ValidationError` self-repair.
  - SQLite `RunLedger` creation, JSONL trace persistence, pause at approval gate, and exact resume in a fresh `Showrunner` instance.
- **`tests/test_agent_storyteller.py`**:
  - Full `Showrunner` lifecycle: `LoreResearcher` discovers a hidden rival in FalkorDB → `StoryPlanner` harmonizes & outlines → `gate_waiting` pause → author approves/steers → `SceneCrafter` drafts scene → Critic scores `3/5` on attempt 1 → `SceneCrafter` queries DB dossier & revises → Critic scores `5/5` → exports `.md` and `.epub` → pauses at `publish` gate.
  - Hard budget termination test (`max_revisions_per_scene=2`, `max_steps=10`).
- **`tests/test_agent_studio_api.py`**:
  - FastAPI `TestClient` covering `POST /api/agent/runs`, SSE `/stream` event delivery, `POST /decision` (`approve`, `steer`, `abort`), and `GET /api/agent/runs`.

### 7.2 Local vs. Cloud Model Benchmark Harness
Before calling Phase 1 complete, run a standardized 3-scene benchmark story across three model profiles and compare tool accuracy, loop count, latency, and Critic pass rate:
1. **Local Small**: `unsloth/gemma-4-E4B-it-GGUF` / `gemma4:e4b` (validates JSON fallback & 16K context budgeting).
2. **Local Medium**: `gemma4:27b` (validates multi-step local tool calling).
3. **Cloud Frontier**: Vertex AI `google/gemini-helium` (validates native `tools` + thinking mode).

### 7.3 Key Failure Modes & Mitigations

| Risk | Mitigation |
| :--- | :--- |
| **Local model fails native OpenAI `tools` grammar** | Automatic runtime fallback to strict Pydantic `JsonAgentStep` envelope + 3–6 flat tools per specialist. |
| **Context overflow on 16K local models** | Specialist isolation (each specialist starts with fresh concise messages), bounded tool output truncation (`agent_tool_result_max_chars`), and rolling summary handoffs between phases. |
| **Infinite tool or revision loops** | Duplicate-call detector + hard caps (`max_steps` per specialist, `max_revisions_per_scene`, global `max_steps_per_run`, wall-clock cap). |
| **Unintended FalkorDB mutations** | All Storyteller DB tools are read-only except `publish_story_to_graph` (isolated `origin="generated"` World, gated by approval); Phase 3 Graph Curator always requires explicit approval before merges. |
| **Long run interrupted by crash or browser close** | Every phase transition, tool call, and approval gate is persisted immediately to `data/agent_runs.db` + JSONL trace; reopening Tab 5 or running `comprehender agent resume <run_id>` picks up cleanly. |
